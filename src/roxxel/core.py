import functools
import os
import glob
import struct
import bisect
import queue
import threading
import numpy as np
import jax


def _weighted_choice(names, weights, rem_bytes, bytes_per_step, rng):
    active = [n for n in names if rem_bytes[n] >= bytes_per_step[n]]
    if not active:
        return None
    if len(active) == 1:
        return active[0]
    active_w = np.array([weights[n] for n in active], dtype=np.float64)
    s = active_w.sum()
    return None if s <= 0 else rng.choice(active, p=active_w / s)


def _dataset_bytes_per_step(names, all_datasets, batch_size, seq_len):
    return {
        name: batch_size * seq_len * np.dtype(getattr(all_datasets[name], "dtype", "uint8")).itemsize
        for name in names
    }


def _uniform_block_generator(data_generator, block_size, encode_item, sep_bytes=None, pad_func=None):
    buffer = bytearray()
    for item in data_generator:
        item_bytes = encode_item(item)
        buffer.extend(item_bytes)
        if sep_bytes is not None:
            buffer.extend(sep_bytes)
        while len(buffer) >= block_size:
            yield bytes(buffer[:block_size])
            del buffer[:block_size]
    if len(buffer) > 0:
        pad_len = block_size - len(buffer)
        pad = pad_func(pad_len) if pad_func else b"\x00" * pad_len
        buffer.extend(pad)
        yield bytes(buffer)


@functools.cache
def _get_default_sharding():
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from jax.experimental import mesh_utils

    devices = jax.devices()
    mesh = Mesh(
        mesh_utils.create_device_mesh((len(devices),)), axis_names=("data",)
    )
    sharding = NamedSharding(mesh, P("data", None))
    return mesh, sharding


class RoxxelStream:
    """
    A wrapper around the Python generator returned by stream() that exposes
    the exact __len__ of training steps and prefetches batches asynchronously
    on a background thread to eliminate data starvation on accelerators.
    """

    def __init__(self, generator, total_steps, prefetch_size: int = 4):
        """
        Args:
            generator: The underlying generator yielding batches.
            total_steps (int): The total number of steps in this stream.
            prefetch_size (int): The number of batches to prefetch asynchronously.
                Set to 0 to disable prefetching. Defaults to 4.
        """
        self.generator = generator
        self.total_steps = total_steps
        self.prefetch_size = prefetch_size
        self._queue = queue.Queue(maxsize=prefetch_size) if prefetch_size > 0 else None
        self._thread = None
        self._exception = None
        self._started = False
        self._stop_event = threading.Event()

    @staticmethod
    def _put_with_retry(q_inst, item, stop_event):
        while not stop_event.is_set():
            try:
                q_inst.put(item, timeout=0.1)
                return
            except queue.Full:
                continue

    @staticmethod
    def _prefetch_worker(stop_event, q_inst, generator, exception_ref):
        try:
            for item in generator:
                if stop_event.is_set():
                    break
                RoxxelStream._put_with_retry(q_inst, item, stop_event)

            if not stop_event.is_set():
                RoxxelStream._put_with_retry(q_inst, None, stop_event)
        except Exception as e:
            ref = exception_ref()
            if ref is not None:
                ref._exception = e
            RoxxelStream._put_with_retry(q_inst, None, stop_event)

    def __iter__(self):
        if not self._started and self.prefetch_size > 0:
            self._started = True
            import weakref

            self._thread = threading.Thread(
                target=self._prefetch_worker,
                args=(self._stop_event, self._queue, self.generator, weakref.ref(self)),
                daemon=True,
            )
            self._thread.start()
        return self

    def __next__(self):
        if self.prefetch_size > 0:
            if not self._started:
                self.__iter__()
            item = self._queue.get()
            if self._exception is not None:
                raise self._exception
            if item is None:
                raise StopIteration
            return item
        else:
            return next(self.generator)

    def close(self):
        self._stop_event.set()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=1.0)
        self._thread = None
        self.generator = None

    def __del__(self):
        self.close()

    def __len__(self):
        return self.total_steps


class Roxxel:
    """
    A bare-bones, zero-RAM sharded block-based dataset manager.
    Packs arbitrary data streams into strictly uniform blocks on disk,
    virtualizes sharded structures, and streams high-performance JAX/NumPy batches.
    """

    MAGIC_SIGNATURE = b"ROXXEL02"  # 8-byte secure signature tag

    def __init__(self, filepath="./stream_reservoir.rox"):
        """
        Args:
            filepath (str or list of str): A single file path, glob pattern, directory,
                or a list of file paths containing Roxxel shards.
        """
        self.raw_data = None
        self.index_table = None
        self._total_records = 0
        self._is_open = False
        self._shards = []
        self._shard_boundaries = []
        self.raw_filepath = None

        # Support single string, list of strings, or glob patterns
        if isinstance(filepath, list):
            self.filepaths = filepath
        elif isinstance(filepath, str):
            self.raw_filepath = filepath
            if "*" in filepath or "?" in filepath:
                self.filepaths = sorted(glob.glob(filepath))
            else:
                self.filepaths = [filepath]
        else:
            raise TypeError(
                "filepath must be a string (file/pattern) or a list of strings."
            )

    # =====================================================================
    # API 1: FUSED FIXED-BLOCK WRITE STREAM (WITH SHARDING)
    # =====================================================================

    @staticmethod
    def _strip_existing_footer(path):
        if not os.path.exists(path):
            return [], 0
        total_file_bytes = os.path.getsize(path)
        if total_file_bytes < 32:
            return [], 0
        with open(path, "rb") as f:
            f.seek(total_file_bytes - 32)
            footer_block = f.read(32)
            total_records, raw_data_size, dtype_bytes, file_signature = (
                struct.unpack("<qq8s8s", footer_block)
            )
        if file_signature != b"ROXXEL02":
            return [], 0
        with open(path, "rb") as f:
            f.seek(raw_data_size)
            end_offsets = np.fromfile(f, dtype="<i8", count=total_records).tolist()
        with open(path, "r+b") as f:
            f.truncate(raw_data_size)
        return end_offsets, raw_data_size

    @staticmethod
    def _load_tokenizer(tokenizer):
        """
        Resolves a tokenizer argument into a tokenizer instance.

        Args:
            tokenizer: A tokenizer instance (with an encode method), or a string
                (HuggingFace model ID or local path) to load one from.

        Returns:
            A tokenizer instance.
        """
        if hasattr(tokenizer, "encode"):
            return tokenizer

        if isinstance(tokenizer, str):
            try:
                from tokenizers import Tokenizer
                return Tokenizer.from_pretrained(tokenizer)
            except (ImportError, Exception):
                try:
                    from transformers import AutoTokenizer
                    return AutoTokenizer.from_pretrained(tokenizer)
                except ImportError:
                    raise ImportError(
                        "The 'tokenizers' or 'transformers' package is required to load a tokenizer from a string. "
                        "Please install one of them."
                    )
        else:
            raise TypeError(
                "tokenizer must be a tokenizer instance (with an encode method) or a "
                "HuggingFace model ID/local path string."
            )

    @property
    def _base_path(self):
        if len(self.filepaths) == 0:
            if self.raw_filepath:
                return self.raw_filepath
            raise ValueError("No filepath specified to write to.")
        return self.filepaths[0]

    def write(
        self,
        data_generator,
        separator: bytes = None,
        block_size: int = 4096,
        max_shard_bytes: int = None,
        dtype: str = None,
        tokenizer=None,
    ):
        """
        Accepts a stream of strings, bytes, or numpy arrays, packs them into strictly uniform
        blocks of `block_size` bytes (with padding), and writes them to shards or a single file.

        When a ``tokenizer`` is provided, string inputs are automatically tokenized
        and the tokenizer's EOS token is used as a document separator. Padding uses
        the tokenizer's pad token (falling back to EOS if no pad token exists).

        Args:
            data_generator: Iterator yielding strings, raw bytes, bytearrays, or numpy arrays.
            separator (bytes, optional): Binary separator appended after each item.
                Mutually exclusive with ``tokenizer``. Defaults to None.
            block_size (int, optional): The target size of each uniform block in bytes. Defaults to 4096.
            max_shard_bytes (int, optional): Maximum size of each shard file in bytes. If exceeded,
                a new shard is created. Defaults to None (single file).
            dtype (str, optional): Target numpy dtype for the items. If None, it is automatically detected.
                Defaults to None.
            tokenizer (tokenizer or str, optional): A HuggingFace tokenizer instance
                or a model ID string to load one from. When provided, text inputs are tokenized
                automatically and the tokenizer's EOS token ID is used as the document separator.
                Mutually exclusive with ``separator``. Defaults to None.
        """
        if tokenizer is not None and separator is not None:
            raise ValueError(
                "Cannot specify both 'tokenizer' and 'separator'. "
                "When a tokenizer is provided, the EOS token is used as the separator automatically."
            )

        if tokenizer is not None:
            self._write_tokenized(
                data_generator, tokenizer, block_size, max_shard_bytes, dtype
            )
        else:
            self._write_raw(
                data_generator, separator, block_size, max_shard_bytes, dtype
            )

    def _write_tokenized(
        self,
        data_generator,
        tokenizer,
        block_size: int = 4096,
        max_shard_bytes: int = None,
        dtype: str = None,
    ):
        """
        Internal tokenized write path. Tokenizes text inputs on the fly,
        injects the EOS token between documents, and packs into uniform blocks.
        """
        tok = self._load_tokenizer(tokenizer)
        self.close()
        base_path = self._base_path

        # Extract separator and padding token IDs
        eos_id = None
        if hasattr(tok, 'eos_token_id') and tok.eos_token_id is not None:
            eos_id = tok.eos_token_id

        if eos_id is None and hasattr(tok, 'token_to_id'):
            eos_id = next(
                (tok.token_to_id(c) for c in ['</s>', '<|endoftext|>', '<eos>', '<|end|>', '[EOS]']
                 if tok.token_to_id(c) is not None),
                None
            )

        if eos_id is None:
            eos_id = (
                tok.get_vocab_size() - 1 if hasattr(tok, 'get_vocab_size')
                else tok.vocab_size - 1 if hasattr(tok, 'vocab_size')
                else 0
            )

        # Determine pad token ID (fall back to EOS)
        pad_id = None
        if hasattr(tok, 'pad_token_id') and tok.pad_token_id is not None:
            pad_id = tok.pad_token_id

        if pad_id is None and hasattr(tok, 'token_to_id'):
            pad_id = next(
                (tok.token_to_id(c) for c in ['<pad>', '[PAD]', '<|pad|>']
                 if tok.token_to_id(c) is not None),
                None
            )
        if pad_id is None:
            pad_id = eos_id

        # Determine vocab size
        vocab_size = (
            tok.get_vocab_size() if hasattr(tok, 'get_vocab_size')
            else tok.vocab_size if hasattr(tok, 'vocab_size')
            else 65536
        )

        # Determine token dtype — use int32 for vocab sizes > 65535, else int16
        if dtype is not None:
            token_dtype = np.dtype(dtype)
        elif vocab_size > 65535:
            token_dtype = np.dtype("int32")
        else:
            token_dtype = np.dtype("int16")

        element_size = token_dtype.itemsize
        detected_dtype = str(token_dtype)

        # Separator as a single-element numpy array in the token dtype
        sep_bytes = np.array([eos_id], dtype=token_dtype).tobytes()
        pad_bytes_single = np.array([pad_id], dtype=token_dtype).tobytes()

        def encode_item(item):
            match item:
                case str():
                    encoding = tok.encode(item)
                    token_ids = (
                        encoding.ids if hasattr(encoding, 'ids')
                        else encoding['input_ids'] if isinstance(encoding, dict) and 'input_ids' in encoding
                        else encoding
                    )
                    return np.array(token_ids, dtype=token_dtype).tobytes()
                case np.ndarray():
                    return item.astype(token_dtype).tobytes()
                case list() | tuple():
                    return np.array(item, dtype=token_dtype).tobytes()
                case bytes() | bytearray():
                    return bytes(item)
                case _:
                    raise TypeError(
                        "Data generator items must be strings, numpy arrays, "
                        "lists/tuples of token IDs, or raw bytes."
                    )

        block_stream = _uniform_block_generator(
            data_generator, block_size, encode_item,
            sep_bytes=sep_bytes,
            pad_func=lambda pad_len: (pad_bytes_single * (pad_len // element_size + 1))[:pad_len],
        )

        # Call underlying write orchestrator
        self._write_orchestrator(
            block_stream,
            max_shard_bytes,
            lambda: detected_dtype,
        )

    def _write_raw(
        self,
        data_generator,
        separator: bytes = None,
        block_size: int = 4096,
        max_shard_bytes: int = None,
        dtype: str = None,
    ):
        """
        Internal raw write path. Original byte-level packing logic with an explicit
        binary separator.
        """
        self.close()
        base_path = self._base_path
        detected_dtype = dtype

        def encode_item(item):
            nonlocal detected_dtype
            match item:
                case str():
                    detected_dtype = detected_dtype or "uint8"
                    return item.encode("utf-8")
                case bytes() | bytearray():
                    detected_dtype = detected_dtype or "uint8"
                    return bytes(item)
                case np.ndarray():
                    detected_dtype = detected_dtype or str(item.dtype)
                    return item.tobytes()
                case _:
                    raise TypeError(
                        "Data generator items must be strings, raw bytes/bytearrays, or numpy arrays."
                    )

        block_stream = _uniform_block_generator(
            data_generator, block_size, encode_item,
            sep_bytes=separator,
            pad_func=(lambda pad_len: (separator * (pad_len // len(separator) + 1))[:pad_len]) if separator else None,
        )

        # Call underlying write orchestrator
        self._write_orchestrator(
            block_stream,
            max_shard_bytes,
            lambda: detected_dtype or "uint8",
        )

    def _write_orchestrator(
        self, block_stream, max_shard_bytes=None, get_dtype=lambda: "uint8"
    ):
        base_path = self._base_path
        if max_shard_bytes is None:
            if "*" in base_path or "?" in base_path:
                base_path = base_path.replace("*", "base").replace("?", "base")
            self._write_single_file(base_path, block_stream, get_dtype)
            return

        if base_path.endswith(".rox"):
            base_name = base_path[:-4]
        else:
            base_name = base_path

        if "*" in base_name or "?" in base_name:
            base_name = base_name.replace("*", "base").replace("?", "base")

        # Find first unused shard index
        shard_idx = 0
        while os.path.exists(f"{base_name}_{shard_idx:04d}.rox"):
            shard_idx += 1

        current_shard_path = None
        end_offsets = []
        raw_data_size = 0

        # Try to append to the last existing shard if it has room
        if shard_idx > 0:
            last_shard_path = f"{base_name}_{shard_idx - 1:04d}.rox"
            last_shard_size = os.path.getsize(last_shard_path)
            if last_shard_size < max_shard_bytes:
                current_shard_path = last_shard_path
                shard_idx -= 1
                end_offsets, raw_data_size = self._strip_existing_footer(last_shard_path)
                if not end_offsets:
                    current_shard_path = f"{base_name}_{shard_idx:04d}.rox"
                    raw_data_size = 0
            else:
                current_shard_path = f"{base_name}_{shard_idx:04d}.rox"
        else:
            current_shard_path = f"{base_name}_{shard_idx:04d}.rox"

        current_offset = raw_data_size
        # Truncate file to 0 if starting a fresh or overwritten shard
        if current_offset == 0 and os.path.exists(current_shard_path):
            open(current_shard_path, "wb").close()

        f_out = open(current_shard_path, "ab")

        try:
            for block_bytes in block_stream:
                payload_size = len(block_bytes)
                estimated_size = (
                    current_offset + payload_size + (len(end_offsets) + 1) * 8 + 32
                )
                if estimated_size > max_shard_bytes and len(end_offsets) > 0:
                    f_out.close()
                    self._finalize_shard(
                        current_shard_path, end_offsets, current_offset, get_dtype()
                    )

                    shard_idx += 1
                    current_shard_path = f"{base_name}_{shard_idx:04d}.rox"
                    print(
                        f"📦 Shard limit reached. Creating new shard: {current_shard_path}"
                    )

                    end_offsets = []
                    current_offset = 0
                    f_out = open(current_shard_path, "ab")

                f_out.write(block_bytes)
                current_offset += payload_size
                end_offsets.append(current_offset)
        finally:
            f_out.close()

        if len(end_offsets) > 0:
            self._finalize_shard(
                current_shard_path, end_offsets, current_offset, get_dtype()
            )

    def _write_single_file(self, path, block_stream, get_dtype=lambda: "uint8"):
        end_offsets, raw_data_size = self._strip_existing_footer(path)
        if end_offsets:
            print(f"♻️ Found existing archive. Stripping index and footer...")

        current_offset = raw_data_size
        # Truncate file to 0 if starting fresh or overwriting an invalid archive
        if current_offset == 0 and os.path.exists(path):
            open(path, "wb").close()

        with open(path, "ab") as f:
            for block_bytes in block_stream:
                f.write(block_bytes)
                current_offset += len(block_bytes)
                end_offsets.append(current_offset)

        if len(end_offsets) > 0:
            self._finalize_shard(path, end_offsets, current_offset, get_dtype())

    def _finalize_shard(self, path, end_offsets, raw_data_size, dtype="uint8"):
        total_records = len(end_offsets)
        dtype_bytes = dtype.encode("utf-8").ljust(8, b"\x00")[:8]

        with open(path, "ab") as f:
            np.array(end_offsets, dtype="<i8").tofile(f)
            footer = struct.pack(
                "<qq8s8s", total_records, raw_data_size, dtype_bytes, b"ROXXEL02"
            )
            f.write(footer)
        print(
            f"✅ Finalized shard {os.path.basename(path)} - Records: {total_records}, Data Bytes: {raw_data_size}, Dtype: {dtype}"
        )

    # =====================================================================
    # API 2: READ / LOAD (SHARDED SEQUENCE INTERFACE)
    # =====================================================================
    def open(self):
        """
        Memory maps all files in the sharded dataset for high-performance read-only access.

        Raises:
            FileNotFoundError: If no matching shard files are found.
            ValueError: If a shard file is corrupted (e.g. invalid signature or size).
        """
        if self._is_open:
            return

        self._shards = []
        self._shard_boundaries = []
        self._total_records = 0

        # In case globs returned nothing
        if len(self.filepaths) == 0:
            raise FileNotFoundError(
                "No matching files found for the specified dataset path/pattern."
            )

        # Resolve directory or prefix paths dynamically on open
        resolved_paths = []
        for path in self.filepaths:
            if os.path.isdir(path):
                dir_shards = sorted(glob.glob(os.path.join(path, "*.rox")))
                resolved_paths.extend(dir_shards)
            elif not os.path.exists(path):
                prefix = path[:-4] if path.endswith(".rox") else path
                shards = sorted(glob.glob(f"{prefix}_*.rox"))
                if not shards:
                    shards = sorted(glob.glob(f"{prefix}*.rox"))
                if shards:
                    resolved_paths.extend(shards)
                else:
                    resolved_paths.append(path)
            else:
                resolved_paths.append(path)

        if len(resolved_paths) == 0:
            raise FileNotFoundError(
                "No matching files found for the specified dataset path/pattern."
            )

        self.filepaths = resolved_paths

        try:
            for path in resolved_paths:
                if not os.path.exists(path):
                    raise FileNotFoundError(f"Missing dataset shard file at {path}.")

                total_file_bytes = os.path.getsize(path)
                if total_file_bytes < 32:
                    raise ValueError(
                        f"Corrupted shard {path}: size is less than 32-byte footer size."
                    )

                with open(path, "rb") as f:
                    f.seek(total_file_bytes - 32)
                    footer_block = f.read(32)
                    total_records, raw_data_size, dtype_bytes, file_signature = (
                        struct.unpack("<qq8s8s", footer_block)
                    )
                    if file_signature != b"ROXXEL02":
                        raise ValueError(f"Corrupted signature in shard {path}.")
                    dtype = dtype_bytes.decode("utf-8").strip("\x00")

                # Open standard python file handle for safe, pythonic descriptor management
                f_handle = open(path, "rb")

                # Memory map the raw data and index table using the file handle
                raw_data = np.memmap(
                    f_handle, dtype=np.uint8, mode="r", offset=0, shape=(raw_data_size,)
                )

                index_table = np.memmap(
                    f_handle,
                    dtype=np.int64,
                    mode="r",
                    offset=raw_data_size,
                    shape=(total_records,),
                )

                self._shards.append(
                    {
                        "file_handle": f_handle,
                        "raw_data": raw_data,
                        "index_table": index_table,
                        "total_records": total_records,
                        "dtype": dtype,
                    }
                )

                self._total_records += total_records
                self._shard_boundaries.append(self._total_records)

            # Expose primary shard properties for backward-compatibility if only 1 file exists
            if len(self._shards) == 1:
                self.raw_data = self._shards[0]["raw_data"]
                self.index_table = self._shards[0]["index_table"]
                self.dtype = self._shards[0]["dtype"]
            elif len(self._shards) > 1:
                self.dtype = self._shards[0]["dtype"]

            self._is_open = True
        except Exception:
            self.close()
            raise

    def close(self):
        """
        Closes all mapped file handles and clears metadata.
        """
        if not self._is_open:
            return

        for shard in self._shards:
            # Delete references to the memmap objects
            del shard["raw_data"]
            del shard["index_table"]

            # Cleanly close the underlying Python file handle
            if shard["file_handle"] is not None:
                shard["file_handle"].close()

        self._shards = []
        self._shard_boundaries = []
        self._total_records = 0
        self.raw_data = None
        self.index_table = None
        self._is_open = False

    def __len__(self):
        if not self._is_open:
            self.open()
        return self._total_records

    def __getitem__(self, idx):
        if not self._is_open:
            self.open()

        if isinstance(idx, slice):
            start, stop, step = idx.indices(self._total_records)
            return [self._get_single_item(i) for i in range(start, stop, step)]

        if idx < 0:
            idx += self._total_records

        if idx < 0 or idx >= self._total_records:
            raise IndexError("Record index out of range.")

        return self._get_single_item(idx)

    def _get_single_item(self, idx):
        # Find which shard holds this global index using binary search
        shard_idx = bisect.bisect_right(self._shard_boundaries, idx)

        # Calculate local index within that shard
        local_offset = 0 if shard_idx == 0 else self._shard_boundaries[shard_idx - 1]
        local_idx = idx - local_offset

        shard = self._shards[shard_idx]
        start = 0 if local_idx == 0 else shard["index_table"][local_idx - 1]
        end = shard["index_table"][local_idx]
        return shard["raw_data"][start:end]

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    def __del__(self):
        self.close()

    def estimate_steps(self, seq_len: int, batch_size: int) -> int:
        """
        Calculates the exact number of training steps per epoch for a given sequence length and batch size.

        Args:
            seq_len (int): Sequence length of each training sample.
            batch_size (int): The number of samples per batch.

        Returns:
            The exact number of steps in an epoch.
        """
        if not self._is_open:
            self.open()
        total_blocks = len(self)
        if total_blocks == 0:
            return 0

        compile_block_size = len(self[0])
        native_dtype_name = getattr(self, "dtype", "uint8")
        native_dtype = np.dtype(native_dtype_name)
        element_size = native_dtype.itemsize

        total_bytes = total_blocks * compile_block_size
        total_bytes_per_batch = batch_size * seq_len * element_size
        return total_bytes // total_bytes_per_batch

    # =====================================================================
    # API 3: UNIFIED SEQUENCE STREAMING ENGINE (NUMPY / JAX)
    # =====================================================================
    def stream(
        self,
        seq_len: int,
        batch_size: int,
        seed: int,
        start_step: int = 0,
        completed_phases: list = None,
        total_steps: int = None,
        dtype=np.int32,
        mesh=None,
        data_sharding=None,
        mix_datasets: dict = None,
        weights: dict = None,
        prefetch_size: int = 4,
    ) -> RoxxelStream:
        """
        Streams from an open Roxxel instance with absolute bit-level determinism.
        Supports multi-phase curriculum training with N phases having different
        batch sizes and sequence lengths.

        Optionally mixes multiple Roxxel datasets according to specified weights.

        Args:
            seq_len (int): Sequence length of each training sample.
            batch_size (int): The number of samples per batch.
            seed (int): Random seed for shuffle reproducibility.
            start_step (int, optional): The global step to resume streaming from. Defaults to 0.
            completed_phases (list of tuple, optional): List of (steps, batch_size, seq_len)
                for historical training phases. Used to calculate skips accurately. Defaults to None.
            total_steps (int, optional): Limit the stream to a maximum number of steps. Defaults to None.
            dtype (numpy dtype, optional): The datatype of the training arrays to yield. Defaults to np.int32.
            mesh (jax.sharding.Mesh, optional): JAX hardware device mesh for sharding. If None,
                it is automatically generated. Defaults to None.
            data_sharding (jax.sharding.NamedSharding, optional): JAX named sharding specification.
                If None, it is automatically generated. Defaults to None.
            mix_datasets (dict, optional): Dict mapping names to other Roxxel dataset instances to mix.
                Defaults to None.
            weights (dict, optional): Dict mapping dataset names to mixing weights. Defaults to None.

        Returns:
            An iterator yielding JAX device arrays.
        """
        if mix_datasets and weights:
            return self._stream_mixed(seq_len, batch_size, seed, start_step, completed_phases, total_steps, dtype, mesh, data_sharding, mix_datasets, weights, prefetch_size)
        return self._stream_single(seq_len, batch_size, seed, start_step, completed_phases, total_steps, dtype, mesh, data_sharding, prefetch_size)

    def _stream_mixed(
        self,
        seq_len: int,
        batch_size: int,
        seed: int,
        start_step: int = 0,
        completed_phases: list = None,
        total_steps: int = None,
        dtype=np.int32,
        mesh=None,
        data_sharding=None,
        mix_datasets: dict = None,
        weights: dict = None,
        prefetch_size: int = 4,
    ) -> RoxxelStream:
        # Check that keys match
        all_datasets = {"self": self}
        all_datasets.update(mix_datasets)

        if set(all_datasets.keys()) != set(weights.keys()):
            raise ValueError(
                "mix_datasets/self and weights must have matching keys."
            )

        names = list(all_datasets.keys())

        # Determine total bytes for each dataset
        dataset_bytes = []
        for name in names:
            ds = all_datasets[name]
            if not ds._is_open:
                ds.open()
            compile_block_size = len(ds[0])
            total_bytes = len(ds) * compile_block_size
            dataset_bytes.append(total_bytes)

        # We use a deterministic RNG for the entire simulation
        rng_sim = np.random.default_rng(seed)

        # Track remaining bytes for each dataset
        rem_bytes = {name: dataset_bytes[names.index(name)] for name in names}

        # We track local steps completed by each dataset in each phase
        local_completed_phases = {name: [] for name in names}
        local_start_steps = {name: 0 for name in names}

        # List of historical phases plus the current phase up to start_step
        phases_to_simulate = []
        if completed_phases:
            for p_steps, p_batch_size, p_seq_len in completed_phases:
                phases_to_simulate.append((p_steps, p_batch_size, p_seq_len, False))
        # Add the current phase up to start_step
        current_phase_steps = (
            start_step - sum(p[0] for p in completed_phases)
            if completed_phases
            else start_step
        )
        if current_phase_steps > 0:
            phases_to_simulate.append(
                (current_phase_steps, batch_size, seq_len, True)
            )

        # Run the step-by-step simulation
        for p_steps, p_batch_size, p_seq_len, is_current in phases_to_simulate:
            p_bytes_per_step = _dataset_bytes_per_step(names, all_datasets, p_batch_size, p_seq_len)

            phase_counts = {name: 0 for name in names}

            for t in range(p_steps):
                chosen_name = _weighted_choice(names, weights, rem_bytes, p_bytes_per_step, rng_sim)
                if chosen_name is None:
                    break
                rem_bytes[chosen_name] -= p_bytes_per_step[chosen_name]
                phase_counts[chosen_name] += 1

            if is_current:
                for name in names:
                    local_start_steps[name] = phase_counts[name]
            else:
                for name in names:
                    local_completed_phases[name].append(
                        (phase_counts[name], p_batch_size, p_seq_len)
                    )

        # Instantiate underlying streams recursively
        local_streams = {}
        for i, name in enumerate(names):
            local_streams[name] = all_datasets[name].stream(
                seq_len=seq_len,
                batch_size=batch_size,
                seed=seed + i + 1,
                start_step=local_start_steps[name],
                completed_phases=local_completed_phases[name],
                total_steps=None,
                dtype=dtype,
                mesh=mesh,
                data_sharding=data_sharding,
                mix_datasets=None,
                weights=None,
                prefetch_size=0,
            )

        # Determine the remaining steps and the active choices sequence
        cur_bytes_per_step = _dataset_bytes_per_step(names, all_datasets, batch_size, seq_len)

        # Count total available steps without materializing the choice list
        rng_state_snapshot = rng_sim.bit_generator.state
        rem_bytes_snapshot = dict(rem_bytes)
        step_limit = total_steps if total_steps is not None else float("inf")
        counted_steps = 0

        while counted_steps < step_limit:
            chosen_name = _weighted_choice(names, weights, rem_bytes, cur_bytes_per_step, rng_sim)
            if chosen_name is None:
                break
            rem_bytes[chosen_name] -= cur_bytes_per_step[chosen_name]
            counted_steps += 1
        total_steps = counted_steps

        # Lazy generator — replays the same RNG sequence without storing all choices
        def mix_generator():
            rng_replay = np.random.default_rng(0)
            rng_replay.bit_generator.state = rng_state_snapshot
            rem = dict(rem_bytes_snapshot)
            for _ in range(total_steps):
                chosen_name = _weighted_choice(names, weights, rem, cur_bytes_per_step, rng_replay)
                if chosen_name is None:
                    return
                rem[chosen_name] -= cur_bytes_per_step[chosen_name]
                try:
                    yield next(local_streams[chosen_name])
                except StopIteration:
                    return

        return RoxxelStream(mix_generator(), total_steps, prefetch_size)

    def _stream_single(
        self,
        seq_len: int,
        batch_size: int,
        seed: int,
        start_step: int = 0,
        completed_phases: list = None,
        total_steps: int = None,
        dtype=np.int32,
        mesh=None,
        data_sharding=None,
        prefetch_size: int = 4,
    ) -> RoxxelStream:
        total_blocks = len(self)
        if total_blocks == 0:
            raise ValueError("Roxxel database is empty or not opened.")

        global_indices = np.arange(total_blocks)
        rng = np.random.default_rng(seed)
        rng.shuffle(global_indices)

        # Measure compiled block size from the first record
        compile_block_size = len(self[0])

        # Read the file's native data type from metadata (defaults to uint8 for older ROXXEL01 files)
        native_dtype_name = getattr(self, "dtype", "uint8")
        native_dtype = np.dtype(native_dtype_name)
        element_size = native_dtype.itemsize

        # Calculate bytes per batch for the CURRENT phase layout configuration
        total_bytes_per_batch = batch_size * seq_len * element_size
        dtype = np.dtype(dtype)

        # --- GENERALIZED N-PHASE ASYMMETRIC RESUME MATH ---
        total_bytes_to_skip = 0
        current_step_accumulator = 0
        phase_found = False

        if completed_phases:
            for p_steps, p_batch_size, p_seq_len in completed_phases:
                if start_step < current_step_accumulator + p_steps:
                    steps_in_this_phase = start_step - current_step_accumulator
                    total_bytes_to_skip += (
                        steps_in_this_phase * p_batch_size * p_seq_len * element_size
                    )
                    current_step_accumulator = start_step
                    phase_found = True
                    break
                else:
                    total_bytes_to_skip += (
                        p_steps * p_batch_size * p_seq_len * element_size
                    )
                    current_step_accumulator += p_steps

        if not phase_found:
            steps_in_current_phase = start_step - current_step_accumulator
            total_bytes_to_skip += steps_in_current_phase * total_bytes_per_batch

        consumed_blocks, remainder_bytes = divmod(
            total_bytes_to_skip, compile_block_size
        )

        if consumed_blocks > 0:
            global_indices = global_indices[consumed_blocks:].copy()
            print(
                f"⏭️ Roxxel instantly jumped past {consumed_blocks} blocks. Resuming at global step {start_step}."
            )

        total_dataset_bytes = total_blocks * compile_block_size
        remaining_bytes = max(0, total_dataset_bytes - total_bytes_to_skip)
        max_possible_steps = remaining_bytes // total_bytes_per_batch

        if total_steps is None:
            total_steps = max_possible_steps
        else:
            total_steps = min(total_steps, max_possible_steps)

        if mesh is None or data_sharding is None:
            mesh, data_sharding = _get_default_sharding()

        batch_buffer = np.empty(total_bytes_per_batch, dtype=np.uint8)

        def batch_generator():
            record_ptr = 0
            leftover = None

            if remainder_bytes > 0 and record_ptr < len(global_indices):
                idx = global_indices[record_ptr]
                raw_slice = self[int(idx)]
                if remainder_bytes < len(raw_slice):
                    leftover = (raw_slice, int(remainder_bytes))
                record_ptr += 1

            for _ in range(total_steps):
                offset = 0

                if leftover is not None:
                    view, start = leftover
                    available = len(view) - start
                    n = (
                        available
                        if available < total_bytes_per_batch
                        else total_bytes_per_batch
                    )
                    batch_buffer[:n] = view[start : start + n]
                    offset = n
                    if start + n < len(view):
                        leftover = (view, start + n)
                    else:
                        leftover = None

                while offset < total_bytes_per_batch:
                    if record_ptr >= len(global_indices):
                        return
                    idx = global_indices[record_ptr]
                    raw_slice = self[int(idx)]
                    remaining = total_bytes_per_batch - offset
                    n = len(raw_slice) if len(raw_slice) < remaining else remaining
                    batch_buffer[offset : offset + n] = raw_slice[:n]
                    offset += n
                    if n < len(raw_slice):
                        leftover = (raw_slice, n)
                    record_ptr += 1

                try:
                    flat_tokens = batch_buffer.view(native_dtype).astype(dtype)
                except ValueError:
                    flat_tokens = np.frombuffer(
                        batch_buffer.tobytes(), dtype=native_dtype
                    ).astype(dtype)

                numpy_batch = flat_tokens.reshape(batch_size, seq_len)
                yield jax.make_array_from_process_local_data(data_sharding, numpy_batch)

        return RoxxelStream(batch_generator(), total_steps, prefetch_size)

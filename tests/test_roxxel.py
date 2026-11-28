import os
import glob
import numpy as np
from roxxel import Roxxel

def clean_shards(base_name="test_sharded"):
    for file in glob.glob(f"{base_name}*"):
        os.remove(file)

def test_fused_sharded_mode():
    print("--- Testing Fused Sharded Block Compilation ---")
    base_name = "./test_sharded"
    clean_shards(base_name)

    # 1. Generate text sentences of variable lengths
    sentences = [
        "The quick brown fox jumps over the lazy dog.",
        "Generative AI is transforming sequence modeling.",
        "Xenron is a state space model with dynamic causal routing.",
        "Zero-RAM memory mapping is incredibly efficient."
    ]

    # 2. Write uniform 64-byte block records natively using Roxxel
    # Pattern will be dynamically resolved to a valid base file for writing!
    rox = Roxxel(filepath=f"{base_name}_*.rox")
    rox.write(sentences, block_size=64, max_shard_bytes=180, separator=b"\xff")

    # Verify shards were created on-disk
    created_shards = sorted(glob.glob(f"{base_name}_*.rox"))
    print(f"Created shards: {created_shards}")
    assert len(created_shards) > 1

    # 3. Read and stream using the unified stream API
    with Roxxel(filepath=f"{base_name}_*.rox") as dataset:
        print(f"Virtualized Block Dataset Length: {len(dataset)}")
        assert len(dataset[0]) == 64  # Every record is exactly 64 bytes!
        
        # Verify steps estimation helper
        assert dataset.estimate_steps(seq_len=32, batch_size=2) == 4
        
        # Test NumPy streaming of shape (batch_size=2, seq_len=32)
        stream = dataset.stream(seq_len=32, batch_size=2, seed=42)
        assert len(stream) == 4  # Expose exact step count!
        
        first_batch = next(stream)
        print(f"Batch Shape: {first_batch.shape}, dtype: {first_batch.dtype}")
        assert first_batch.shape == (2, 32)
        assert first_batch.dtype == np.int32

    # Clean up files
    clean_shards(base_name)
    print("Fused Sharded Block Compilation passed successfully!\n")

def test_int32_tokenized_dataset():
    print("--- Testing Tokenized int32 Dataset ---")
    base_name = "./test_tokenized"
    clean_shards(base_name)

    # 1. Generate fake token arrays (dtype=int32)
    # Each sequence has 16 tokens of 4 bytes each = 64 bytes
    fake_tokens = [
        np.arange(16, dtype=np.int32),
        np.arange(16, 32, dtype=np.int32),
        np.arange(32, 48, dtype=np.int32),
        np.arange(48, 64, dtype=np.int32),
    ]

    # 2. Write natively (dtype=int32 will be auto-detected!)
    rox = Roxxel(filepath=f"{base_name}_*.rox")
    rox.write(fake_tokens, block_size=64, max_shard_bytes=180, separator=None)

    # Verify shards were created
    created_shards = sorted(glob.glob(f"{base_name}_*.rox"))
    print(f"Created shards: {created_shards}")
    assert len(created_shards) > 1

    # 3. Read and stream natively
    with Roxxel(filepath=f"{base_name}_*.rox") as dataset:
        print(f"Virtualized Dataset Native Dtype: {dataset.dtype}")
        assert dataset.dtype == "int32"
        assert len(dataset) == 4
        
        # Verify steps estimation helper for multi-byte dtypes (2 * 8 * 4 = 64 bytes per batch)
        assert dataset.estimate_steps(seq_len=8, batch_size=2) == 4
        
        # Stream shape (batch_size=2, seq_len=8, dtype=int32)
        stream = dataset.stream(seq_len=8, batch_size=2, seed=42)
        assert len(stream) == 4  # Expose exact step count!
        
        first_batch = next(stream)
        print(f"Batch Shape: {first_batch.shape}, dtype: {first_batch.dtype}")
        assert first_batch.shape == (2, 8)
        assert first_batch.dtype == np.int32
        
        # Verify the actual token values are preserved and not corrupted!
        assert np.all(first_batch >= 0) and np.all(first_batch < 64)

    # Clean up files
    clean_shards(base_name)
    print("Tokenized int32 Dataset passed successfully!\n")

def test_logger():
    print("--- Testing Logger ---")
    import csv
    import tempfile
    import shutil
    from roxxel import Logger
    
    # 1. Test standard tqdm console logging
    with Logger(log_dir=None) as logger:
        logger.init_pbar(total_steps=100, initial_step=0)
        logger.log_message("Hello from console!")
        logger.log_metrics_summary(step=10, metrics={"loss": 1.23456})
        assert logger.pbar is not None
        assert logger.pbar.n == 10
        logger.update_pbar(step=15)
        assert logger.pbar.n == 15

    # 2. Test rank-0 CSV logging
    temp_dir = tempfile.mkdtemp()
    try:
        with Logger(log_dir=temp_dir) as logger:
            logger.log_metrics_summary(step=1, metrics={"loss": 2.5, "acc": 0.5})
            logger.log_metrics_summary(step=2, metrics={"loss": 1.5, "acc": 0.75})

        csv_path = os.path.join(temp_dir, "metrics.csv")
        assert os.path.exists(csv_path)
        with open(csv_path, "r", newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 2
        assert rows[0]["step"] == "1" and float(rows[0]["loss"]) == 2.5 and float(rows[0]["acc"]) == 0.5
        assert rows[1]["step"] == "2" and float(rows[1]["loss"]) == 1.5 and float(rows[1]["acc"]) == 0.75
    finally:
        shutil.rmtree(temp_dir)
            
    print("Logger tests passed successfully!\n")

def test_incomplete_shard_recovery():
    print("--- Testing Incomplete Shard Recovery (Errno 22 Fix) ---")
    base_name = "./test_incomplete"
    clean_shards(base_name)
    
    # 1. Create a corrupted/empty shard file of 5 bytes (size < 24)
    corrupted_shard = f"{base_name}_0000.rox"
    with open(corrupted_shard, "wb") as f:
        f.write(b"hello")
        
    # 2. Try writing to this sharded path. Roxxel should successfully reuse/overwrite the file 
    # without raising OSError [Errno 22] Invalid argument.
    # Instantiate with the base path, not the wildcard!
    rox = Roxxel(filepath=f"{base_name}.rox")
    rox.write(["Test sentence to overwrite the corrupt file."], block_size=64, max_shard_bytes=100, separator=None)
    
    # 3. Read it back using a wildcard pattern and assert it is valid
    with Roxxel(filepath=f"{base_name}_*.rox") as dataset:
        assert len(dataset) == 1
        assert len(dataset[0]) == 64
        
    clean_shards(base_name)
    print("Incomplete Shard Recovery test passed successfully!\n")

def test_multiphase_curriculum_stream():
    print("--- Testing Multiphase Curriculum Stream Resumption ---")
    base_name = "./test_curriculum"
    clean_shards(base_name)

    # 1. Write a sequence of int32 tokens: 16 blocks of 64 tokens = 1024 tokens.
    fake_tokens = [
        np.arange(i * 64, (i + 1) * 64, dtype=np.int32)
        for i in range(16)
    ]
    
    rox = Roxxel(filepath=f"{base_name}_*.rox")
    # Write to a single or sharded file
    rox.write(fake_tokens, block_size=256, max_shard_bytes=10000, separator=None)

    with Roxxel(filepath=f"{base_name}_*.rox") as dataset:
        # Load all tokens sequentially in shuffled block order to compare
        total_blocks = len(dataset)
        global_indices = np.arange(total_blocks)
        rng = np.random.default_rng(42)
        rng.shuffle(global_indices)
        
        flat_shuffled_bytes = np.concatenate([dataset[int(idx)] for idx in global_indices])
        flat_shuffled = np.frombuffer(flat_shuffled_bytes.tobytes(), dtype=np.dtype(dataset.dtype))
        
        # Define the curriculum:
        # Phase 0: 5 steps, batch_size=4, seq_len=8 (total 160 tokens)
        # Phase 1: 3 steps, batch_size=2, seq_len=16 (total 96 tokens)
        # Phase 2: 2 steps, batch_size=8, seq_len=4 (total 64 tokens)
        
        completed_phases = [
            (5, 4, 8),    # Phase 0: 5 steps, batch_size 4, seq_len 8
            (3, 2, 16),   # Phase 1: 3 steps, batch_size 2, seq_len 16
        ]
        
        # Test Case A: Streaming Phase 0 (start_step = 0, no completed phases)
        stream_p0 = dataset.stream(seq_len=8, batch_size=4, seed=42, start_step=0, total_steps=5)
        assert len(stream_p0) == 5
        batches_p0 = list(stream_p0)
        assert len(batches_p0) == 5
        assert batches_p0[0].shape == (4, 8)
        # Verify the tokens match flat_shuffled
        p0_reconstructed = np.concatenate([b.flatten() for b in batches_p0])
        assert np.array_equal(p0_reconstructed, flat_shuffled[0:160])
        
        # Test Case B: Resuming Phase 1 at step 5 (completed Phase 0)
        stream_p1 = dataset.stream(
            seq_len=16, batch_size=2, seed=42, start_step=5,
            completed_phases=[(5, 4, 8)], total_steps=3
        )
        assert len(stream_p1) == 3
        batches_p1 = list(stream_p1)
        assert len(batches_p1) == 3
        assert batches_p1[0].shape == (2, 16)
        p1_reconstructed = np.concatenate([b.flatten() for b in batches_p1])
        assert np.array_equal(p1_reconstructed, flat_shuffled[160:256])
        
        # Test Case C: Resuming Phase 2 at step 8 (completed Phase 0 and Phase 1)
        stream_p2 = dataset.stream(
            seq_len=4, batch_size=8, seed=42, start_step=8,
            completed_phases=completed_phases, total_steps=2
        )
        assert len(stream_p2) == 2
        batches_p2 = list(stream_p2)
        assert len(batches_p2) == 2
        assert batches_p2[0].shape == (8, 4)
        p2_reconstructed = np.concatenate([b.flatten() for b in batches_p2])
        assert np.array_equal(p2_reconstructed, flat_shuffled[256:320])

        # Test Case D: Resuming Phase 1 in the middle (e.g. start_step = 6, completed_phases=completed_phases, but we want 2 steps remaining)
        stream_p1_mid = dataset.stream(
            seq_len=16, batch_size=2, seed=42, start_step=6,
            completed_phases=completed_phases, total_steps=2
        )
        assert len(stream_p1_mid) == 2
        batches_p1_mid = list(stream_p1_mid)
        assert len(batches_p1_mid) == 2
        p1_mid_reconstructed = np.concatenate([b.flatten() for b in batches_p1_mid])
        assert np.array_equal(p1_mid_reconstructed, flat_shuffled[192:256])

    clean_shards(base_name)
    print("Multiphase Curriculum Stream Resumption passed successfully!\n")

def test_mixer_multiphase_stream():
    print("--- Testing Unified Roxxel.stream Mixing with Multiphase Resumption ---")
    import jax

    base_name1 = "./test_mixer_ds1"
    base_name2 = "./test_mixer_ds2"
    clean_shards(base_name1)
    clean_shards(base_name2)

    # 1. Create two distinct datasets
    tokens_ds1 = [np.arange(i * 64, (i + 1) * 64, dtype=np.int32) for i in range(8)]
    tokens_ds2 = [np.arange(1000 + i * 64, 1000 + (i + 1) * 64, dtype=np.int32) for i in range(8)]

    rox1 = Roxxel(filepath=f"{base_name1}_*.rox")
    rox1.write(tokens_ds1, block_size=256, max_shard_bytes=10000, separator=None)
    
    rox2 = Roxxel(filepath=f"{base_name2}_*.rox")
    rox2.write(tokens_ds2, block_size=256, max_shard_bytes=10000, separator=None)

    # Load datasets
    with Roxxel(filepath=f"{base_name1}_*.rox") as ds1, Roxxel(filepath=f"{base_name2}_*.rox") as ds2:
        # Define weights and datasets mapping
        mix_datasets = {"ds2": ds2}
        weights = {"self": 0.3, "ds2": 0.7}

        # Draw global choice simulation to verify manually
        seed = 42
        probs = [0.3, 0.7]
        rng = np.random.default_rng(seed)
        
        # Max steps upper bound:
        # ds1 (self) has 8 * 64 = 512 tokens. At batch=4, seq=8 (32 tokens/step), individual max is 16 steps.
        # ds2 has 512 tokens. Individual max is 16 steps.
        # Total global steps bound: 16 + 16 = 32 steps.
        # Plus any completed phase steps.
        
        # Let's stream from scratch: Phase 0 (5 steps, batch=4, seq=8)
        stream_p0 = ds1.stream(
            seq_len=8, batch_size=4, seed=seed, start_step=0, total_steps=5,
            mix_datasets=mix_datasets, weights=weights
        )
        assert len(stream_p0) == 5
        batches_p0 = list(stream_p0)
        assert len(batches_p0) == 5
        assert isinstance(batches_p0[0], jax.Array)
        assert batches_p0[0].shape == (4, 8)

        # Convert back to numpy to inspect values
        np_batches_p0 = [np.array(b) for b in batches_p0]
        
        # Resimulate choices for Phase 0
        all_choices = rng.choice(2, size=32 + 5, p=probs)  # 32 is max_possible_global_steps
        p0_choices = all_choices[0:5]
        
        # Verify choices
        # Let's get independent local streams using seed+i+1
        # seed for ds1 (self): seed + 1 = 43
        # seed for ds2: seed + 2 = 44
        counts_p0 = np.bincount(p0_choices, minlength=2)
        local_stream_ds1 = ds1.stream(seq_len=8, batch_size=4, seed=43, total_steps=counts_p0[0])
        local_stream_ds2 = ds2.stream(seq_len=8, batch_size=4, seed=44, total_steps=counts_p0[1])
        
        expected_batches = []
        for choice in p0_choices:
            if choice == 0:
                expected_batches.append(np.array(next(local_stream_ds1)))
            else:
                expected_batches.append(np.array(next(local_stream_ds2)))

        for b_act, b_exp in zip(np_batches_p0, expected_batches):
            assert np.array_equal(b_act, b_exp)

        # Test Case: Resume Phase 1 at step 5
        # Completed phases: [(5, 4, 8)]
        # Phase 1: 3 steps, batch_size=2, seq_len=16
        stream_p1 = ds1.stream(
            seq_len=16, batch_size=2, seed=seed, start_step=5,
            completed_phases=[(5, 4, 8)], total_steps=3,
            mix_datasets=mix_datasets, weights=weights
        )
        assert len(stream_p1) == 3
        batches_p1 = list(stream_p1)
        assert len(batches_p1) == 3
        
        # Resimulate local completed phase and start step allocation
        # Phase 0: 5 steps
        counts_p0 = np.bincount(all_choices[0:5], minlength=2)
        # Current step starts at 5, so no steps in current phase are simulated before start_step
        # Local start steps = 0 for the current phase (since start_step == global_accumulator)
        # So we expect:
        # local_completed_phases: self: [(counts_p0[0], 4, 8)], ds2: [(counts_p0[1], 4, 8)]
        # local_start_steps: self: 0, ds2: 0
        # Stream Phase 1: choices are all_choices[5:8]
        p1_choices = all_choices[5:8]
        counts_p1 = np.bincount(p1_choices, minlength=2)
        
        local_stream_p1_ds1 = ds1.stream(
            seq_len=16, batch_size=2, seed=43, start_step=0,
            completed_phases=[(counts_p0[0], 4, 8)], total_steps=counts_p1[0]
        )
        local_stream_p1_ds2 = ds2.stream(
            seq_len=16, batch_size=2, seed=44, start_step=0,
            completed_phases=[(counts_p0[1], 4, 8)], total_steps=counts_p1[1]
        )
        
        expected_batches_p1 = []
        for choice in p1_choices:
            if choice == 0:
                expected_batches_p1.append(np.array(next(local_stream_p1_ds1)))
            else:
                expected_batches_p1.append(np.array(next(local_stream_p1_ds2)))

        for b_act, b_exp in zip(batches_p1, expected_batches_p1):
            assert np.array_equal(np.array(b_act), b_exp)

    clean_shards(base_name1)
    clean_shards(base_name2)
    print("Unified Roxxel.stream mixing with Multiphase Resumption passed successfully!\n")

def test_filepath_auto_resolution():
    print("--- Testing Filepath Auto-Resolution ---")
    base_name = "./test_resolution"
    clean_shards(base_name)
    
    # 1. Write some test shards
    sentences = ["Line 1 of dataset", "Line 2 of dataset"]
    rox = Roxxel(filepath=f"{base_name}.rox")
    rox.write(sentences, block_size=64, max_shard_bytes=80, separator=None)
    
    # Verify shards were created
    shards = sorted(glob.glob(f"{base_name}_*.rox"))
    assert len(shards) > 0
    
    # 2. Test prefix resolution without extension: "./test_resolution"
    rox_prefix = Roxxel(filepath=base_name)
    rox_prefix.open()
    assert len(rox_prefix.filepaths) == len(shards)
    assert rox_prefix.filepaths == shards
    rox_prefix.close()
    
    # 3. Test prefix resolution with extension: "./test_resolution.rox"
    rox_ext = Roxxel(filepath=f"{base_name}.rox")
    rox_ext.open()
    assert len(rox_ext.filepaths) == len(shards)
    assert rox_ext.filepaths == shards
    rox_ext.close()

    # 4. Test directory resolution
    import tempfile
    import shutil
    
    temp_dir = tempfile.mkdtemp()
    try:
        for shard in shards:
            shutil.copy(shard, temp_dir)
            
        rox_dir = Roxxel(filepath=temp_dir)
        rox_dir.open()
        assert len(rox_dir.filepaths) == len(shards)
        assert all(os.path.basename(f) in [os.path.basename(s) for s in shards] for f in rox_dir.filepaths)
        rox_dir.close()
    finally:
        shutil.rmtree(temp_dir)
        
    clean_shards(base_name)
    print("Filepath Auto-Resolution passed successfully!\n")

def test_mixer_exhaustion_renormalization():
    print("--- Testing RoxxelMixer Exhaustion and Re-normalization ---")
    import jax
    
    base_name1 = "./test_ex_ds1"
    base_name2 = "./test_ex_ds2"
    clean_shards(base_name1)
    clean_shards(base_name2)
    
    # Dataset 1 (tiny): only 2 blocks of 64 tokens = 128 tokens
    tokens_ds1 = [np.arange(i * 64, (i + 1) * 64, dtype=np.int32) for i in range(2)]
    # Dataset 2 (large): 16 blocks of 64 tokens = 1024 tokens
    tokens_ds2 = [np.arange(1000 + i * 64, 1000 + (i + 1) * 64, dtype=np.int32) for i in range(16)]
    
    rox1 = Roxxel(filepath=f"{base_name1}_*.rox")
    rox1.write(tokens_ds1, block_size=256, max_shard_bytes=10000, separator=None)
    
    rox2 = Roxxel(filepath=f"{base_name2}_*.rox")
    rox2.write(tokens_ds2, block_size=256, max_shard_bytes=10000, separator=None)
    
    with Roxxel(filepath=f"{base_name1}_*.rox") as ds1, Roxxel(filepath=f"{base_name2}_*.rox") as ds2:
        mix_datasets = {"ds2": ds2}
        weights = {"self": 0.5, "ds2": 0.5}
        
        # We request 20 global steps (ds1 runs out of capacity around step 8, ds2 continues alone)
        stream = ds1.stream(
            seq_len=8, batch_size=4, seed=42, start_step=0, total_steps=20,
            mix_datasets=mix_datasets, weights=weights
        )
        assert len(stream) == 20
        batches = list(stream)
        assert len(batches) == 20
        
        # Check that the last batch only contains ds2 tokens (ds1 was exhausted)
        last_batch = np.array(batches[-1])
        assert np.all(last_batch >= 1000)
        
    clean_shards(base_name1)
    clean_shards(base_name2)
    print("RoxxelMixer Exhaustion and Re-normalization test passed successfully!\n")

def test_curriculum_trainer():
    print("--- Testing Curriculum Trainer ---")
    try:
        from roxxel.trainer import Curriculum, Trainer, ModelState
        from flax import nnx
        import optax
        import jax.numpy as jnp
    except ImportError:
        import pytest
        pytest.skip("Flax and checkpoint dependencies are not installed.")
        return

    import tempfile
    import shutil

    base_name = "./test_trainer_ds"
    clean_shards(base_name)
    
    tokens = [np.arange(i * 64, (i + 1) * 64, dtype=np.int32) for i in range(10)]
    rox = Roxxel(filepath=f"{base_name}_*.rox")
    rox.write(tokens, separator=None, block_size=256, max_shard_bytes=10000)
    
    class SimpleModel(nnx.Module):
        def __init__(self):
            self.w = nnx.Param(jnp.array([1.0]))
        def __call__(self, x):
            return jnp.sum(x.astype(jnp.float32)) * self.w

    model = SimpleModel()
    tx = optax.sgd(0.01)
    optimizer = nnx.Optimizer(model, tx, wrt=nnx.Param)
    
    def mock_loss_fn(model, batch):
        return jnp.sum(model(batch)) * 0.0
        
    temp_dir = tempfile.mkdtemp()
    
    try:
        with Roxxel(filepath=f"{base_name}_*.rox") as ds:
            phases = [
                {"steps": 2, "batch_size": 2, "seq_len": 8},
                {"steps": 3, "batch_size": 1, "seq_len": 16}
            ]
            curriculum = Curriculum(primary_streamer=ds, phases=phases)
            
            trainer = Trainer(
                model=model,
                optimizer=optimizer,
                curriculum=curriculum,
                loss_fn=mock_loss_fn,
                save_path=temp_dir,
                log_every=1,
                checkpoint_every=2,
                eval_every=2,
                eval_fn=lambda st: "mock_eval",
                seed=42,
                grad_accum_steps=2
            )
            
            # Verify internal ModelState is instantiated
            assert isinstance(trainer.state, ModelState)
            
            trainer.run()
            
            # Verify steps executed
            assert int(trainer.state.step[...]) == 5
            
            # Verify checkpointer created checkpoint directory
            assert os.path.exists(os.path.join(temp_dir, "checkpoints"))

            # Verify restoration from checkpoints directory
            restored_step = trainer.checkpointer.restore()
            assert restored_step == 4
    finally:
        shutil.rmtree(temp_dir)
        clean_shards(base_name)

def test_sharded_streaming_mesh():
    print("--- Testing Distributed Sharded Streaming with JAX Mesh ---")
    try:
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        from jax.experimental import mesh_utils
        import jax
    except ImportError:
        import pytest
        pytest.skip("JAX sharding tools are not available.")
        return

    base_name = "./test_sharded_ds"
    clean_shards(base_name)
    
    tokens = [np.arange(i * 64, (i + 1) * 64, dtype=np.int32) for i in range(5)]
    rox = Roxxel(filepath=f"{base_name}_*.rox")
    rox.write(tokens, separator=None, block_size=256, max_shard_bytes=10000)
    
    try:
        devices = jax.devices()
        mesh = Mesh(mesh_utils.create_device_mesh((len(devices),)), axis_names=('data',))
        data_sharding = NamedSharding(mesh, P('data', None))
        
        with Roxxel(filepath=f"{base_name}_*.rox") as ds:
            stream = ds.stream(
                seq_len=8,
                batch_size=4,
                seed=42,
                mesh=mesh,
                data_sharding=data_sharding
            )
            for batch in stream:
                # Check sharding configuration is applied to JAX array
                assert isinstance(batch, jax.Array)
                assert batch.sharding == data_sharding
                break
    finally:
        clean_shards(base_name)

def test_strict_resumption_determinism():
    print("--- Testing Strict Resumption Determinism (Bit-for-Bit Matching) ---")
    try:
        from roxxel.trainer import Curriculum, Trainer, ModelState
        from flax import nnx
        import optax
        import jax.numpy as jnp
        import jax
        import tempfile
        import shutil
    except ImportError:
        import pytest
        pytest.skip("Flax/optax dependencies are not installed.")
        return

    base_name = "./test_determ_ds"
    clean_shards(base_name)
    
    # Write a dataset of simple numbers to stream
    tokens = [np.arange(i * 128, (i + 1) * 128, dtype=np.int32) for i in range(10)]
    rox = Roxxel(filepath=f"{base_name}_*.rox")
    rox.write(tokens, separator=None, block_size=512, max_shard_bytes=20000)
    
    class SimpleModel(nnx.Module):
        def __init__(self):
            self.w = nnx.Param(jnp.array([1.5]))
        def __call__(self, x):
            return jnp.sum(x.astype(jnp.float32)) * self.w

    def mock_loss_fn(model, batch):
        return jnp.sum(model(batch)) * 0.01

    temp_dir_1 = tempfile.mkdtemp()
    temp_dir_2 = tempfile.mkdtemp()
    
    try:
        # 1. Non-Stop Run (Steps 0 to 6)
        model_ns = SimpleModel()
        tx_ns = optax.sgd(0.01)
        opt_ns = nnx.Optimizer(model_ns, tx_ns, wrt=nnx.Param)
        
        with Roxxel(filepath=f"{base_name}_*.rox") as ds:
            phases = [{"steps": 6, "batch_size": 2, "seq_len": 16}]
            curr_ns = Curriculum(primary_streamer=ds, phases=phases)
            
            trainer_ns = Trainer(
                model=model_ns,
                optimizer=opt_ns,
                curriculum=curr_ns,
                loss_fn=mock_loss_fn,
                save_path=temp_dir_1,
                checkpoint_every=3,  # Checkpoint at step 3
                log_every=1,
                seed=42,
                async_queue_depth=1
            )
            trainer_ns.run()
            
            ns_weights = nnx.state(trainer_ns.state.model)

        # 2. Resumed Run (Start from step 0, run to step 3, restore checkpoint, run to step 6)
        model_res = SimpleModel()
        tx_res = optax.sgd(0.01)
        opt_res = nnx.Optimizer(model_res, tx_res, wrt=nnx.Param)
        
        # Save a checkpoint at step 3 first by running a trainer to step 3
        with Roxxel(filepath=f"{base_name}_*.rox") as ds:
            phases_part1 = [{"steps": 3, "batch_size": 2, "seq_len": 16}]
            curr_part1 = Curriculum(primary_streamer=ds, phases=phases_part1)
            trainer_part1 = Trainer(
                model=model_res,
                optimizer=opt_res,
                curriculum=curr_part1,
                loss_fn=mock_loss_fn,
                save_path=temp_dir_2,
                checkpoint_every=3,
                log_every=1,
                seed=42,
                async_queue_depth=1
            )
            trainer_part1.run()
            
            # Verify we have a checkpoint at step 3
            assert os.path.exists(os.path.join(temp_dir_2, "checkpoints"))

        # Re-instantiate a trainer with the checkpoint path to restore from step 3 and continue to step 6
        model_resume = SimpleModel()
        tx_resume = optax.sgd(0.01)
        opt_resume = nnx.Optimizer(model_resume, tx_resume, wrt=nnx.Param)
        
        with Roxxel(filepath=f"{base_name}_*.rox") as ds:
            # Full curriculum (6 steps)
            phases_full = [{"steps": 6, "batch_size": 2, "seq_len": 16}]
            curr_full = Curriculum(primary_streamer=ds, phases=phases_full)
            
            trainer_resume = Trainer(
                model=model_resume,
                optimizer=opt_resume,
                curriculum=curr_full,
                loss_fn=mock_loss_fn,
                save_path=temp_dir_2,  # Read checkpoint from here
                checkpoint_every=3,
                log_every=1,
                seed=42,
                async_queue_depth=1
            )
            
            # This should restore step 3 and execute steps 4 to 6
            trainer_resume.run()
            
            res_weights = nnx.state(trainer_resume.state.model)
            
        # 3. Assert Bit-Level Deterministic Matching!
        # Match model weights using JAX tree flattening
        flat_ns, _ = jax.tree_util.tree_flatten(ns_weights)
        flat_res, _ = jax.tree_util.tree_flatten(res_weights)
        assert len(flat_ns) == len(flat_res)
        for val_ns, val_res in zip(flat_ns, flat_res):
            # Extract underlying array values safely
            v_ns = val_ns[...] if hasattr(val_ns, "value") else val_ns
            v_res = val_res[...] if hasattr(val_res, "value") else val_res
            np.testing.assert_array_equal(v_ns, v_res)
            
        # Match step counter
        assert int(trainer_ns.state.step[...]) == int(trainer_resume.state.step[...])
        
    finally:
        shutil.rmtree(temp_dir_1)
        shutil.rmtree(temp_dir_2)
        clean_shards(base_name)

def test_trainer_nan_handling():
    print("--- Testing Trainer NaN Loss Handling ---")
    try:
        from roxxel.trainer import Curriculum, Trainer
        from flax import nnx
        import optax
        import jax.numpy as jnp
        import pytest
    except ImportError:
        return

    import tempfile
    import shutil

    base_name = "./test_trainer_nan"
    clean_shards(base_name)
    
    tokens = [np.arange(64, dtype=np.int32)]
    rox = Roxxel(filepath=f"{base_name}_*.rox")
    rox.write(tokens, separator=None, block_size=256, max_shard_bytes=10000)
    
    class SimpleModel(nnx.Module):
        def __init__(self):
            self.w = nnx.Param(jnp.array([1.0]))
        def __call__(self, x):
            return jnp.sum(x.astype(jnp.float32)) * self.w

    model = SimpleModel()
    tx = optax.sgd(0.01)
    optimizer = nnx.Optimizer(model, tx, wrt=nnx.Param)
    
    def nan_loss_fn(model, batch):
        return jnp.nan
        
    temp_dir = tempfile.mkdtemp()
    
    try:
        with Roxxel(filepath=f"{base_name}_*.rox") as ds:
            phases = [{"steps": 2, "batch_size": 2, "seq_len": 8}]
            curriculum = Curriculum(primary_streamer=ds, phases=phases)
            
            trainer = Trainer(
                model=model,
                optimizer=optimizer,
                curriculum=curriculum,
                loss_fn=nan_loss_fn,
                save_path=temp_dir,
                log_every=1,
                checkpoint_every=1,
                seed=42
            )
            
            with pytest.raises((ValueError, RuntimeError), match="NaN loss detected"):
                trainer.run()
    finally:
        shutil.rmtree(temp_dir)
        clean_shards(base_name)

def test_tokenizer_integration():
    print("--- Testing Tokenizer Integration ---")
    import pytest
    
    # 1. Create a mock tokenizer
    class DummyTokenizer:
        def __init__(self, vocab_size=1000, eos_token_id=2, pad_token_id=0):
            self.vocab_size = vocab_size
            self.eos_token_id = eos_token_id
            self.pad_token_id = pad_token_id
            
        def encode(self, text):
            # Let's say it just returns the length of the words as token IDs
            return [len(word) for word in text.split()]
            
        def token_to_id(self, token):
            if token in ('</s>', '<|endoftext|>', '<eos>', '<|end|>', '[EOS]'):
                return self.eos_token_id
            if token in ('<pad>', '[PAD]', '<|pad|>'):
                return self.pad_token_id
            return None
            
        def get_vocab_size(self):
            return self.vocab_size

    tok_16 = DummyTokenizer(vocab_size=500) # Should use int16
    tok_32 = DummyTokenizer(vocab_size=100000) # Should use int32

    base_name = "./test_tokenizer_int"
    clean_shards(base_name)

    # 2. Test input validation (cannot specify both)
    rox_val = Roxxel(filepath=f"{base_name}_*.rox")
    with pytest.raises(ValueError, match="Cannot specify both 'tokenizer' and 'separator'"):
        rox_val.write(["hello"], separator=b"\xff", tokenizer=tok_16)

    # 3. Test writing with int16 tokenizer auto-detection and tokenization
    sentences = ["hello world", "jax native training"]
    rox = Roxxel(filepath=f"{base_name}_*.rox")
    rox.write(sentences, tokenizer=tok_16, block_size=16) # small block size
    
    with Roxxel(filepath=f"{base_name}_*.rox") as ds:
        assert ds.dtype == "int16"
        assert len(ds) > 0
        assert len(ds[0]) == 16
        
    clean_shards(base_name)

    # 4. Test writing with int32 tokenizer auto-detection
    rox.write(sentences, tokenizer=tok_32, block_size=32)
    with Roxxel(filepath=f"{base_name}_*.rox") as ds:
        assert ds.dtype == "int32"
        assert len(ds) > 0
        assert len(ds[0]) == 32
        
    clean_shards(base_name)
    print("Tokenizer integration tests passed successfully!\n")


def test_trainer_aux_and_csv_logging():
    print("--- Testing Trainer (loss, aux) and CSV Logging ---")
    try:
        from roxxel.trainer import Curriculum, Trainer
        from flax import nnx
        import optax
        import jax.numpy as jnp
    except ImportError:
        import pytest
        pytest.skip("Flax and optax dependencies are not installed.")
        return

    import csv
    import tempfile
    import shutil

    base_name = "./test_trainer_aux_ds"
    clean_shards(base_name)

    tokens = [np.arange(i * 64, (i + 1) * 64, dtype=np.int32) for i in range(6)]
    rox = Roxxel(filepath=f"{base_name}_*.rox")
    rox.write(tokens, separator=None, block_size=256, max_shard_bytes=10000)

    class SimpleModel(nnx.Module):
        def __init__(self):
            self.w = nnx.Param(jnp.array([1.0]))
        def __call__(self, x):
            return jnp.mean(x.astype(jnp.float32)) * self.w[0]

    for grad_accum, use_dict in [(1, False), (2, True)]:
        model = SimpleModel()
        optimizer = nnx.Optimizer(model, optax.sgd(0.001), wrt=nnx.Param)

        def loss_fn(model, batch):
            loss = model(batch) * 0.01
            if use_dict:
                return {"loss": loss, "acc": jnp.array(0.8)}
            return loss, {"acc": jnp.array(0.8)}

        temp_dir = tempfile.mkdtemp()
        try:
            with Roxxel(filepath=f"{base_name}_*.rox") as ds:
                phases = [{"steps": 2, "batch_size": 2, "seq_len": 8}]
                curriculum = Curriculum(primary_streamer=ds, phases=phases)
                trainer = Trainer(
                    model=model,
                    optimizer=optimizer,
                    curriculum=curriculum,
                    loss_fn=loss_fn,
                    save_path=temp_dir,
                    log_every=1,
                    checkpoint_every=10,
                    seed=42,
                    grad_accum_steps=grad_accum,
                )
                trainer.run()

            csv_path = os.path.join(temp_dir, "metrics.csv")
            assert os.path.exists(csv_path)
            with open(csv_path, "r", newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            assert len(rows) == 2
            assert set(rows[0].keys()) == {"step", "loss", "perplexity", "acc"}
            assert abs(float(rows[0]["acc"]) - 0.8) < 1e-5
        finally:
            shutil.rmtree(temp_dir)

    clean_shards(base_name)
    print("Trainer (loss, aux) and CSV Logging tests passed successfully!\n")


if __name__ == "__main__":
    test_fused_sharded_mode()
    test_int32_tokenized_dataset()
    test_logger()
    test_incomplete_shard_recovery()
    test_multiphase_curriculum_stream()
    test_mixer_multiphase_stream()
    test_filepath_auto_resolution()
    test_mixer_exhaustion_renormalization()
    test_curriculum_trainer()
    test_sharded_streaming_mesh()
    test_strict_resumption_determinism()
    test_trainer_nan_handling()
    test_tokenizer_integration()


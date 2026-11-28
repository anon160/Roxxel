# Roxxel

A memory-mapped dataloader, async checkpointer, and logging trainer for pre-training with JAX and Flax NNX.

Roxxel handles the parts of a training run that tend to eat your time: streaming a large tokenized dataset without loading it into Python memory, resuming exactly where you stopped, switching sequence length and batch size mid-run, and not losing a run to a NaN. It is small enough to read in an afternoon.

**Status:** `Roxxel`'s `.rox` dataloader was used to pre-train [Xenron-50M](https://huggingface.co/Anon170/xenron-50m) (50.15M parameters on 1.00B tokens). `Trainer`, `Curriculum`, `Checkpointer`, and `Logger` are verified by the unit and integration test suite ([tests/test_roxxel.py](tests/test_roxxel.py)).
**Tested on:** `Roxxel` dataloader tested on 2× NVIDIA T4 GPUs (Kaggle) and single-device CPU JAX; `Trainer` tested on single-device CPU JAX. Multi-host support is designed in (via `jax.make_array_from_process_local_data` and rank-0 logging) but not yet tested on multi-host TPU/GPU pods.

## What it does

**Dataloader**
- **Memory-mapped datasets.** Datasets are mapped with `numpy.memmap`, so Python heap usage stays small regardless of dataset size. Pages are served by the OS page cache.
- **Streaming onto device layouts.** Batches are chunked, shuffled at the block level, prefetched on a background thread, and placed onto your `NamedSharding` mesh with `jax.make_array_from_process_local_data`. `len(stream)` gives the exact step count.
- **Resume by offset.** Streaming can restart from any step index using stored binary offsets in the shard index table, with no replay of skipped batches.
- **Dtype detection.** `int16`/`int32` token IDs (via tokenizer vocab size), NumPy array dtypes (e.g., `int32`, `float32`), and `uint8` text/bytes are recorded in the `.rox` footer on write and decoded on read.
- **Dataset blending.** Mix a primary dataset with secondary datasets by weight. If one runs out mid-phase, it is dropped and the remaining weights are re-normalized.
- **Curriculum phases.** Change sequence length and batch size at exact step boundaries.

**Trainer**
- **Compiles your train step.** `Trainer` wraps your loss in `nnx.jit` and `nnx.value_and_grad` (or `optax.microbatching.microbatch` when `grad_accum_steps > 1`).
- **Flexible loss return.** `loss_fn(model, batch)` can return a scalar, a `(loss, aux_dict)` tuple, or a dict such as `{"loss": ...}`. The scalar loss is differentiated and auxiliary scalar metrics are logged.
- **Bundled state.** Model, optimizer, and step counter are tracked together in `ModelState`, so there is no `TrainState` boilerplate.
- **NaN guard.** At logging and checkpoint intervals (and via `jax.debug.callback` inside `train_step`), the materialized loss is checked and the run stops with a `ValueError` on NaN.
- **Stream swapping.** At phase transitions, the active stream is closed and replaced with the next phase's stream, and `jax.clear_caches()` frees compiled programs for the previous shape.

**Checkpointing and logging**
- **Async checkpoints.** PyTree serialization runs in background threads through Orbax's `CheckpointManager`. Restores use `nnx.eval_shape` abstract templates; restored PyTree leaves must still match the initialized model/optimizer structure.
- **Rank-0 logging.** Only rank 0 (`jax.process_index() == 0`) updates the `tqdm` progress bar, prints messages to stdout, and writes `metrics.csv` when `log_dir` is set.
- **Crash-safe flush.** On an uncaught exception, `Logger` prints the stack trace to `stderr` and flushes and closes `metrics.csv` on rank 0 before re-raising.

Passing `save_path="./run"` sets up checkpoints in `run/checkpoints` and `metrics.csv` in `run/`.

## Installation

```bash
pip install roxxel
```

Requires: Python >=3.11, JAX >=0.10.1, Flax >=0.12.7, Optax >=0.2.8, Orbax Checkpoint >=0.11.40, NumPy >=1.20.0, tqdm >=4.65.0. (Optional: `tokenizers>=0.15.0` to load HuggingFace tokenizers by name.)

## Preparing a dataset

Roxxel reads `.rox` files. To create them from your data:

```python
from roxxel import Roxxel

rox = Roxxel("./wiki_tokens_*.rox")

# Option 1: Tokenize raw text on the fly with a HuggingFace tokenizer
rox.write(texts, tokenizer="gpt2", block_size=4096, max_shard_bytes=512 * 1024 * 1024)

# Option 2: Pack pre-tokenized NumPy arrays (e.g., int32)
rox.write(token_arrays, block_size=4096, max_shard_bytes=512 * 1024 * 1024)
```

Each `.rox` file packs records into fixed `block_size`-byte blocks followed by an `int64` offset table and a 32-byte `ROXXEL02` footer. When `max_shard_bytes` is set, output is split into numbered shards such as `wiki_tokens_0000.rox`, `wiki_tokens_0001.rox`, etc.

## Quick start

This is a smoke test with a single linear layer and MSE loss. It verifies the pipeline end to end and is not a language-modeling recipe.

```python
import jax
import optax
from flax import nnx
from roxxel import Roxxel, Curriculum, Trainer

model = nnx.Linear(1, 1, rngs=nnx.Rngs(42))
optimizer = nnx.Optimizer(model, optax.sgd(0.01), wrt=nnx.Param)

phases = [
    {"steps": 1000, "batch_size": 16, "seq_len": 128},
    {"steps": 500,  "batch_size": 4,  "seq_len": 512},
]
curriculum = Curriculum(
    primary_streamer=Roxxel("./wiki_tokens_*.rox"),
    phases=phases,
)

def loss_fn(model, batch):
    x = batch[:, :-1, None].astype(jax.numpy.float32)
    targets = batch[:, 1:, None].astype(jax.numpy.float32)
    logits = model(x)
    return jax.numpy.mean((logits - targets) ** 2)

trainer = Trainer(
    model=model,
    optimizer=optimizer,
    curriculum=curriculum,
    loss_fn=loss_fn,
    save_path="./run_delta",
    checkpoint_every=100,
    log_every=10,
)
trainer.run()
```

## Example: training a language model

[Xenron-50M](https://huggingface.co/Anon170/xenron-50m) uses `Roxxel` (`.rox` streaming via `Roxxel.stream`) to pre-train a 50.15M-parameter Llama-style decoder-only Transformer from scratch:

- **Model:** 50.15M parameters (`13` layers, `512` dim, `8` heads, `1024` context length, FP16 mixed precision)
- **Dataset:** ~1.00B tokens (`999,997,440` tokens) of FineWeb-Edu
- **Hardware:** 2× NVIDIA T4 GPUs (Kaggle)
- **Throughput & Time:** `36,663.6 tok/s` average, ~7h 35m pure train time (`61,035` steps, `batch_size = 16`)
- **Result:** Best `val_loss = 3.2412` (`val_ppl = 25.57`) at step 60,000; final `val_loss = 3.2427` (`val_ppl = 25.60`) at step 61,035

Note: The Xenron-50M pre-training script uses `Roxxel` directly with a custom `jax.pmap` training loop rather than `roxxel.Trainer`.

## Resume correctness

Verified in `test_strict_resumption_determinism` ([tests/test_roxxel.py](tests/test_roxxel.py)): an uninterrupted 6-step run is compared against a run stopped at step 3, restored from the Orbax checkpoint, and resumed to step 6. Final model weights and step counters match bit-for-bit (`np.testing.assert_array_equal`).

## Supported and not yet supported

| Feature | Status |
|---|---|
| Single-device training | Yes |
| Multi-host TPU/GPU | Untested (designed in, not yet run on multi-host pods) |
| Gradient accumulation | Yes (via `grad_accum_steps` and `optax.microbatching`) |
| Mixed precision | Not built in (handled in user model/loss) |
| Learning-rate schedules | Via Optax |
| Evaluation loops | Basic (`eval_fn` callback; no built-in eval dataloader) |
| FSDP-style parameter sharding | Not built in (data-parallel `NamedSharding` for batches) |

## Why not an existing framework?

Roxxel is a small, readable alternative when you want simple `.rox` binary shards, deterministic offset-based curriculum phase changes, and a minimal Flax NNX training loop without the configuration surface of larger frameworks like Grain or MaxText. It deliberately leaves out distributed parameter sharding, built-in eval loops, and experiment-tracking backends.

## License

MIT

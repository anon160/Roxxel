# Agent Instructions

## Versioning

Version is derived from git tags via `hatch-vcs`. No manual version in `pyproject.toml`.

- `git tag vX.Y.Z && git push origin main --tags` sets the release version.
- Between tags, builds get an auto `.devN+hash` suffix.

## Workflow

When modifying code, always:

1. Run `python -m pytest tests/ -x -q` before committing.
2. Update `AGENTS.md` with any new conventions or recurring steps introduced.

## Coding Conventions (Functional + OOP Hybrid)

Use **functional core, imperative shell** — OOP for public boundaries (`Roxxel`, `Trainer`, etc.), pure functions for internal logic.

- **`@functools.cache`** over module-level mutable globals (e.g., `_get_default_sharding`).
- **`next()` + generator expressions** over for/if/break loops for "find first match" patterns (e.g., token ID lookups).
- **`bytes.ljust` / `str.ljust`** for fixed-width padding instead of manual if/len branches.
- **Extract pure functions** from duplicated imperative blocks (e.g., `_weighted_choice` replaces 4 copies of weighted RNG selection).
- **`map` + `operator.itemgetter`** for structured dict-to-tuple extraction.
- **`itertools.accumulate`** for cumulative sum construction (e.g., phase boundaries).
- **`all()` / `set.issubset`** for multi-key presence checks.
- **`contextlib.suppress`** for broad safe-close patterns in cleanup.
- **Static methods** for shared validation logic (e.g., `_resolve_grad_accum`, `_strip_existing_footer`).
- **Split long methods** with two disjoint code paths into separate sub-methods (e.g., `stream()` → `_stream_mixed()` + `_stream_single()`).
- **Avoid `@functools.cache`** on functions with unhashable args (lists, dicts, RNG generators).

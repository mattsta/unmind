# Contributing

## Setup

```bash
uv sync
uv run pytest -m "not smoke"
```

Python 3.13. Run every tool through `uv run`.

## Checks

| Command                                               | When                                 | Takes                                  |
| ----------------------------------------------------- | ------------------------------------ | -------------------------------------- |
| `uv run ruff check . && uv run ruff format --check .` | every change                         | seconds                                |
| `uv run pytest -m "not smoke"`                        | every change                         | seconds, no model                      |
| `uv run pytest -m "smoke and not perf"`               | runtime, storage or training changes | 10 minutes or more; loads SmolLM2-135M |
| `uv run pytest -m perf`                               | generation changes                   | alone: other load skews timing         |

Run one model-loading job at a time. Every `-n` worker loads its own model. CI runs
the first two rows; run the smoke tests yourself before opening a pull request.

## Tests

- Tests write only under `tests/.scratch/` (`tmp_path` and `scratch_dir` both do).
  `UNMIND_KEEP_SCRATCH=1` keeps the `scratch_dir` directories.
- Mark anything that loads a model `smoke`, and use a fresh user id.
- A bug fix comes with a test that fails without it.

## Code

- New capabilities are explicit settings in `config.py`, not heuristics.
- State changes are visible: emit a `TurnEvent` or log them.
- No compatibility shims while the project is pre-1.0: change the code and its
  callers together.
- Update the documentation in the same change. [EXTENDING.md](docs/EXTENDING.md)
  has a recipe for each plug-in point.

## Results

Claims need a `unmind bench` run directory in `docs/evidence/`. Follow
[BENCHMARKS.md](docs/BENCHMARKS.md). Null results are welcome.

# Extending unmind

New behaviour plugs in through registries and configuration, not by editing the
turn loop. Each change ships with a test and a documentation update.

- [Replay policy](#replay-policy)
- [Backend](#backend)
- [Benchmark](#benchmark)
- [Configuration setting](#configuration-setting)
- [CLI command](#cli-command)

## Replay policy

Implement two methods and register a factory. Pinned entries must never be evicted;
if everything is pinned, refuse the newcomer.

```python
from unmind import REPLAY_POLICIES


class KeepLongest:
    name = "keep_longest"

    def admit(self, entries, new, *, max_size, seen, rng):
        entries.append(new)
        if len(entries) > max_size:
            loose = [e for e in entries if not e.pinned]
            if loose:
                entries.remove(min(loose, key=lambda e: len(e.pair.assistant_turn.content)))
            else:
                entries.pop()

    def sample(self, entries, k, *, rng):
        return rng.sample(entries, min(k, len(entries)))


REPLAY_POLICIES.register("keep_longest", lambda **_: KeepLongest())
```

`replay.policy: keep_longest` now validates, globally and per tier. Register before
building the config. Use the given `rng` or runs will not be reproducible.
Runnable: [`examples/custom_replay_policy.py`](../examples/custom_replay_policy.py).
Tests: `tests/test_replay_policies.py`.

## Backend

A backend loads the model and switches it between modes. The contract is
`Backend` in [`backends/base.py`](../src/unmind/backends/base.py).

| Member                         | Requirement                                                            |
| ------------------------------ | ---------------------------------------------------------------------- |
| `model`, `tokenizer`           | peft-wrapped causal LM whose adapter is named `default`; pad token set |
| `kind`, `device_type`, `dtype` | Labels for display                                                     |
| `for_inference()`              | KV cache on, gradient checkpointing off, `eval()`                      |
| `for_training()`               | The reverse                                                            |
| `rewrap(base, lora)`           | Attach a fresh adapter to a bare model; used by `graduate`             |
| `supports_8bit_optimizer()`    | Whether bitsandbytes works here                                        |

Initialise adapters inside `seeding.seeded_init(cfg.lora.random_state)`, otherwise
benchmark seeds mean nothing. `cfg.model.dtype` is a string or `None`, and
`use_gradient_checkpointing` is the string `"unsloth"`, `"true"` or `"false"`.

```python
from unmind.backends import BACKENDS

BACKENDS.register("mine", make_backend, probe=can_load_here, auto_priority=10)
```

Add the name to the `Literal` in `BackendConfig.kind`. Import heavy libraries inside
the factory. Set `auto_select=False` until training works. Tests:
`tests/test_backend_registry.py`.

Training itself uses torch and peft directly, so a non-torch backend such as MLX
also needs its own losses, optimizer and storage.

## Benchmark

Write `eval/<name>.py` with a list of examples and a function that returns one
record per example:

```python
def run_mine(cfg, *, ttt=True, examples=None) -> list[dict]:
    async def go(rt):
        records = []
        for ex in DEFAULT_EXAMPLES if examples is None else examples:
            user_id = f"mine_{ex.name}"
            rt.reset_user(user_id)
            ...
            response = await rt.collect(user_id, ex.probe, force_post_update=False)
            records.append(
                {
                    "example": ex.name,
                    "probe_response": response,
                    "score": score_any(response, ex.answers),
                }
            )
        return records

    rt = Runtime(configure(cfg, ttt=ttt))  # greedy decode, trigger set from ttt
    try:
        return asyncio.run(go(rt))
    finally:
        rt.close()
```

Then add a `Benchmark(...)` entry to `benchmarks()` in
[`eval/suite.py`](../src/unmind/eval/suite.py). Seeds, files, statistics and reports
come with it.

- Use `score_any` for alternative spellings of one answer and `score_all` when every
  part is required. Mixing them up halves correct scores.
- If the claim is about memory, use `probe_after_overflow` and set
  `needs_eviction=True`.
- Aim for at least 6 examples; with fewer, no result can be significant.
- Probe with `force_post_update=False` so that measuring does not train.

Tests: `tests/test_bench.py`, `tests/test_eval.py`.

## Configuration setting

1. Add the field to the right section of `config.py` with a bound
   (`Field(default=..., ge=...)`) and a comment saying why someone would change it.
2. Read it where it applies. Do not infer the value elsewhere.
3. Make its effect visible in a `TurnEvent` `info` field or `/info`.
4. Constraints between fields go in a `model_validator`; constraints that need the
   whole config go in `Runtime._check_config`, before the model loads.
5. Test the default, an out-of-range value, and the behaviour.

The CLI flag appears automatically.

## CLI command

Add a function with typed keyword arguments and an `Args:` docstring to a module in
`cli/`, and list it in `COMMANDS` in `cli/__init__.py`. Use `open_runtime` to load a
model, `fail` for errors, and `emit_json` for results. For a chat command, decorate
a `Repl` method with `@command`; `/help` picks it up. A test fails until both are
documented in [CLI.md](CLI.md).

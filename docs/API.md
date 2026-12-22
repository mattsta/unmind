# Python API

Everything here is importable from `unmind` unless a module is given. Imports are
lazy: `import unmind` does not load torch.

- [Quick start](#quick-start)
- [Runtime](#runtime)
- [Events](#events)
- [Configuration](#configuration)
- [State and storage](#state-and-storage)
- [Offline adapter tools](#offline-adapter-tools)
- [AdapterPool](#adapterpool)
- [Benchmarks](#benchmarks)

## Quick start

```python
from unmind import ModelConfig, Runtime, TrainStepConfig, UnmindConfig

cfg = UnmindConfig(
    model=ModelConfig(name="HuggingFaceTB/SmolLM2-135M-Instruct", load_in_4bit=False),
    train=TrainStepConfig(optimizer="adamw"),
)
rt = Runtime(cfg)
try:
    print(rt.turn_sync("alice", "Hello!"))
    print(rt.stats("alice")["update_count"])  # 1
finally:
    rt.close()
```

From a file: `UnmindConfig.model_validate(yaml.safe_load(open("configs/recall.yaml")))`.

## Runtime

One loaded model that serves any number of users, one turn at a time.

### Talking

| Method                                                                        | Notes                                                                             |
| ----------------------------------------------------------------------------- | --------------------------------------------------------------------------------- |
| `turn(user_id, message, *, force_pre_update, force_post_update, target_tier)` | Async generator of [events](#events).                                             |
| `await collect(...)`                                                          | Same arguments; returns the reply text.                                           |
| `turn_sync(...)`                                                              | For code without an event loop. Waits for training even with `async_post_update`. |
| `batch_generate(histories, *, max_new_tokens)`                                | Stateless generation with the current adapter. No history, no training.           |

`force_*_update` overrides the trigger for one turn. If you may stop iterating
early, use `contextlib.aclosing` so the model is released at once:

```python
async with contextlib.aclosing(rt.turn("alice", "Tell me a story")) as events:
    async for ev in events:
        if ev.kind == "token":
            print(ev.text, end="")
```

A turn that fails or is stopped is removed from history. The exception propagates.

### Users and lifecycle

| Method                                | Notes                                                    |
| ------------------------------------- | -------------------------------------------------------- |
| `load_user(user_id) -> UserState`     | Save the current user and switch.                        |
| `await flush(user_id)` / `flush_sync` | Wait for background work and save.                       |
| `await aclose()` / `close()`          | `aclose` waits for background updates; `close` does not. |
| `stats(user_id) -> dict`              | Active user only; otherwise `{"loaded": False}`.         |
| `clear_messages(user_id)`             | Delete conversation and replay, keep the adapter.        |
| `reset_user(user_id)`                 | Delete everything, permanently.                          |

### Adapters

| Method                                                                                                                                              | Notes                                                                               |
| --------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------- |
| `snapshot(user_id, name)`                                                                                                                           | Raises `FileExistsError` if the name is taken.                                      |
| `list_snapshots(user_id)`                                                                                                                           | Newest first.                                                                       |
| `rollback(user_id, name, *, tier=None)`                                                                                                             | Optimizer restarts fresh.                                                           |
| `consolidate(user_id, *, src_tier, dst_tier, n_samples=8, max_new_tokens=128, confidence_threshold=None)`                                           | Multi-tier only.                                                                    |
| `graduate(user_id, *, mode="collapse", tier=None)`                                                                                                  | Afterwards the runtime serves only this user.                                       |
| `export_merged(user_id, path, *, tier=None, push_to_hub=None, hub_private=True, hub_token=None)`                                                    | `tier="all"` sums every tier.                                                       |
| `unlearn(user_id, *, user_message, assistant_message, target_tier=None, n_ascent_steps=4, n_rehearsal_steps=4, rehearsal_n_samples=8, force=False)` | Best effort, not deletion. Does nothing if the exchange is unknown, unless `force`. |

Each returns a JSON-friendly summary. All of these are synchronous. They raise
`RuntimeError` if a background update is running, so `await rt.flush(user)` first.

### Replay

`list_replay(user_id, *, tier)`, `pin_replay(user_id, *, seqs | last_n, tier)`,
`unpin_replay(user_id, *, seqs | all, tier)`. Entries are identified by `seq`, which
is renumbered when a user is reloaded.

### Attributes

Read-only in normal use: `cfg`, `root`, `backend`, `model`, `tokenizer`,
`active_user`, `state`, `stack` (multi-tier, else `None`), `committed_user`.
`pre_trigger` and `post_trigger` may be replaced with any
`(state, surprise) -> bool`.

### Errors

| Exception                              | Meaning                                                                                       |
| -------------------------------------- | --------------------------------------------------------------------------------------------- |
| `ValueError`                           | Invalid user, tier or snapshot name; contradictory config                                     |
| `RuntimeError`                         | Incompatible adapter; wrong base for this user; background update running; `nan_policy: halt` |
| `FileNotFoundError`, `FileExistsError` | Snapshot missing or already present                                                           |
| `NotImplementedError`                  | Multi-tier snapshot into a single-tier runtime; MLX backend                                   |

## Events

```python
@dataclass
class TurnEvent:
    stage: str  # user_load pre_update generate post_update hypernet monitor save turn
    kind: str  # start token complete queued alert   (telemetry also: rewrite aborted)
    text: str | None  # generate/token
    loss: float | None  # *_update/complete
    surprise: float | None  # generate/complete, nats per token
    duration_ms: float | None  # complete
    tokens: int | None  # generate: prompt tokens at start, new tokens at complete
    info: dict
```

Useful `info` keys: `evicted_turns` (`generate/start`); `current_pairs`,
`replay_pairs`, `replay_fraction`, `synth_pairs`, `synth_ms`, `target_tier`
(`post_update/complete`); `alert`, `severity`, `message` (`monitor/alert`).

With `async_post_update`, the events after `queued` go only to the telemetry log.

## Configuration

`UnmindConfig` is a Pydantic model with one sub-model per section: `backend`,
`model`, `lora`, `train`, `trigger`, `generate`, `replay`, `storage`, `telemetry`,
`monitor`, `hypernet`, `synthesis`. Out-of-range values raise `ValidationError` at
construction. Fields, bounds and rationale are in
[`config.py`](../src/unmind/config.py); common ones in
[CLI.md](CLI.md#configuration-reference).

```python
from unmind import LoRAConfig, LoRATierConfig, TierTrainOverrideConfig

lora = LoRAConfig(
    primary_tier="default",
    tiers={
        "default": LoRATierConfig(r=16),
        "session": LoRATierConfig(
            r=8, auto_reset_on_load=True, train=TierTrainOverrideConfig(learning_rate=5e-4)
        ),
    },
)
```

## State and storage

`UserState`: `user_id`, `turns`, `replay`, `tier_replays`, `update_count`,
`last_loss`, plus `diag` (`TurnDiagnostics`: the exact last prompt, surprise,
batch composition and synthesized pairs; never saved).

`unmind.storage` works without a model:

```python
from pathlib import Path
from unmind import ReplayConfig, storage

root = Path(".unmind_state")
storage.list_users(root)
storage.summarize_on_disk(root, "alice")  # sizes, tiers, graduated base
storage.load_state(root, "alice", ReplayConfig())  # conversation and counters
storage.resolve_base_model(root, "alice", "HuggingFaceTB/SmolLM2-1.7B-Instruct")
```

Pass the result of `resolve_base_model` as `model.name` for users who may have been
graduated.

## Offline adapter tools

```python
from unmind import compress_adapter_dir, diff_adapter_dirs, summarize_adapter_dir

summarize_adapter_dir(path, top_layers=8, top_singular=4)
diff_adapter_dirs(path_a, path_b, top_layers=8)
compress_adapter_dir(src, dst, rank=4)  # writes a new directory
```

## AdapterPool

Keeps several users' adapters on one peft model and switches between them without
disk access, evicting the least recently used. It manages adapters only: no
history, training or locking. It is not used by `Runtime`.

```python
from unmind import AdapterPool

pool = AdapterPool(peft_model, lora_config=lora_cfg, max_size=8, save_root="state")
pool.ensure_active("alice", source_dir="state/alice/adapter")  # omit source_dir if new
pool.evict_all()  # save everything
```

## Benchmarks

```python
from pathlib import Path
from unmind.eval.suite import SuiteOptions, run_suite

result = run_suite(cfg, ["hard_recall"], SuiteOptions(seeds=2), out_root=Path("runs"))
result.summary["hard_recall"]["delta"], result.run_dir
```

`unmind.eval.stats.compare` is the paired test on its own.

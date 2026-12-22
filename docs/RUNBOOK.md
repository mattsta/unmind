# Runbook

Operating unmind: setup, daily tasks, monitoring, and what to do when something
goes wrong. Commands assume the repository root. Replace `$CFG` with your config
file and `$ROOT` with `storage.root` (default `./.unmind_state`).

- [Before you start](#before-you-start)
- [Setup by platform](#setup-by-platform)
- [Routine tasks](#routine-tasks)
- [Embedding in a service](#embedding-in-a-service)
- [Monitoring](#monitoring)
- [Incidents](#incidents)
- [Validating a model or config](#validating-a-model-or-config)
- [Release checklist](#release-checklist)

## Before you start

Three facts shape everything below:

1. **One process runs one turn at a time**, and training is part of the turn.
2. **A user directory must be used by one process at a time.** There is no
   cross-process lock. Two processes on one user will overwrite each other.
3. **State is personal data.** It holds full conversations, and the weights can
   reproduce them. Set permissions and backups accordingly.

## Setup by platform

| Platform      | Install                | Config                                                        |
| ------------- | ---------------------- | ------------------------------------------------------------- |
| Apple Silicon | `uv sync`              | `load_in_4bit: false`, `optimizer: adamw`                     |
| NVIDIA        | `uv sync --extra cuda` | `load_in_4bit: true` with `lora.qlora: true` for large models |
| CPU           | `uv sync`              | as Apple Silicon; only practical for tiny models              |

```bash
uv run unmind doctor --cfg $CFG      # exits 1 if anything would fail
uv run pytest -m "not smoke" # seconds; no model
```

`doctor` lists the backend that `auto` selects: `unsloth` when CUDA and the package
are both present, otherwise `hf`.

## Routine tasks

**See who has state, and how much**

```bash
uv run unmind users --state_root $ROOT
uv run unmind stats --user alice --state_root $ROOT | jq .update_count
```

**Back up and restore a user.** Stop the process using them (or `await
rt.flush(user)` and send no turns), then copy the directory:

```bash
cp -Rp $ROOT/alice /backups/alice-2026-12-21
```

Restore by copying it back. The backup only works with the same base model and
LoRA shape, so keep the config beside it. A graduated user's `base/` is a full
model and dominates the size.

**Checkpoint before a risky change**

```bash
uv run unmind snapshot --user alice --name before-lr-change --cfg $CFG
uv run unmind rollback --user alice --snapshot before-lr-change --cfg $CFG
```

Snapshots cover adapter weights only, not conversation or replay, and are never
deleted automatically.

**Delete a user**

```bash
uv run unmind reset --user alice --state_root $ROOT            # asks for the id
uv run unmind reset --user alice --state_root $ROOT --yes true # scripts
```

Also remove, because `reset` cannot know about them: backups, models exported with
`merge`, Hugging Face uploads, telemetry logs, and benchmark runs. Restart any
process that was running on the user's graduated base.

**Change the base model.** Adapters do not transfer. Give users a new state root,
or `merge` each one first and keep the merged model.

**Upgrade unmind.** Back up `$ROOT`, upgrade, run the fast tests, open one user. An
older version refuses state written by a newer one.

## Embedding in a service

```python
import contextlib
from unmind import Runtime, UnmindConfig

rt = Runtime(UnmindConfig.model_validate(config_dict))  # once per process


async def reply(user_id: str, message: str):
    # aclosing: if the client disconnects, stop generating and release the model.
    async with contextlib.aclosing(rt.turn(user_id, message)) as events:
        async for ev in events:
            if ev.stage == "generate" and ev.kind == "token":
                yield ev.text


async def shutdown():
    await rt.aclose()  # waits for a background update; close() does not
```

- Authenticate and map callers to user ids yourself. unmind checks that an id is a
  safe directory name, not that the caller owns it.
- Queue or reject excess requests in front of the runtime: turns are serialised.
- Route each user to a fixed process. To scale, add processes, not threads.
- Run users with a graduated base in their own process.
- Switching users saves one adapter and loads another. Group requests by user.

## Monitoring

Turn on the event log, one JSON object per event:

```yaml
telemetry:
  event_log_path: ./events.jsonl
  include_response_text: false # keep message text out of the log
monitor:
  nan_policy: halt # fail the turn instead of only warning
  frobenius_ceiling: 1500 # choose from `unmind inspect` on a healthy user
```

| Watch                                    | Healthy                     | Act when                                      |
| ---------------------------------------- | --------------------------- | --------------------------------------------- |
| `monitor` / `alert`                      | none                        | any `nan_loss`; repeated `frobenius_ceiling`  |
| `turn` / `aborted`                       | rare; client disconnects    | rising, or `info.error` is not a cancellation |
| `post_update` / `complete`, `info.error` | absent                      | present: a background update failed           |
| `post_update` `loss`                     | noisy, no upward trend      | sustained rise over many turns                |
| `generate` `info.evicted_turns`          | grows with the conversation | never appears in a recall test                |
| `post_update` `duration_ms`              | steady                      | grows: a longer window or more steps          |

```bash
# Alerts and failures
jq -c 'select(.kind=="alert" or .kind=="aborted" or .info.error)' events.jsonl
# Mean update time per user
jq -s 'map(select(.stage=="post_update" and .duration_ms)) | group_by(.user_id)
       | map({user: .[0].user_id, ms: (map(.duration_ms) | add / length)})' events.jsonl
```

The log grows without bound; rotate it while the process is stopped.

## Incidents

**Replies turned repetitive or incoherent**

1. Set updates aside: `/post off` in chat, or `trigger.post: never`.
2. Try an empty conversation (`/clear`). If that fixes it, the prompt was the
   problem, not the adapter.
3. Otherwise `unmind rollback` to a snapshot. With none, `unmind inspect` shows
   whether weights ran away; `reset` is the last resort.
4. Before resuming, lower `learning_rate` or `max_steps_per_update`.

**`nan_loss` alert.** The step was skipped and the adapter is intact. If it
repeats: lower the learning rate; on a 4-bit base set `lora.qlora: true`; try
`model.dtype: float32`.

**`corrupt state artifact ... quarantined`.** One file was unreadable and was
renamed `*.corrupt.<n>`; the user continues with that part empty. Stop the process,
restore the file from a backup, and check the disk.

**`optimizer state ... could not be restored`.** Harmless: momentum restarts.
Expected after changing the optimizer.

**`saved adapter is incompatible with the live LoRAConfig`.** The config changed.
Use the original one. Nothing was modified.

**`graduated base` errors.** The runtime and the user do not match; see
[Graduation](ARCHITECTURE.md#graduation). Start a process on the right base.

**Out of memory.** The turn is aborted and history is unchanged. Reduce
`max_seq_length` first (training memory follows it), then LoRA rank, then the model.

**Wrong or harmful learning.** Roll back to a snapshot from before it. `unlearn`
is best effort. For anything that must be gone, `reset` the user.

**A turn seems stuck.** Turns queue behind a background update, a long generation,
or another user. The last line of the event log shows which stage is running.

## Validating a model or config

Do this before trusting a new model, config, or change to the training path. Each
step gates the next.

```bash
# 1. Logic. Seconds, no model.
uv run pytest -m "not smoke"

# 2. The loop, end to end, on a tiny model. Minutes.
uv run pytest -m "smoke and not perf"
uv run pytest -m perf                       # timing test: run it alone

# 3. The benchmark pipeline on your model.
uv run unmind bench --quick true --cfg $CFG

# 4. Does it remember, and what does it cost?
uv run unmind bench --name candidate --cfg $CFG \
    --benchmarks hard_recall,neg_control,gen_eval
```

Accept a configuration only if, in one run:

- `hard_recall` has all pairs valid and Δ clearly above 0 (`p < 0.05`);
- `gen_eval` drift is near 0;
- `neg_control` Δ is near 0 or positive.

Memory that comes with a drop in the other two is not an improvement.
[BENCHMARKS.md](BENCHMARKS.md) explains how to read the report.

| Result                    | Next step                                                                              |
| ------------------------- | -------------------------------------------------------------------------------------- |
| Recall 0, pairs valid     | Synthesis off? `replay.policy` not `importance`? Then more steps, then a larger model. |
| Recall works, drift rises | Fewer steps, lower learning rate, more replay.                                         |
| Lies are repeated         | Expected with synthesis: it stores what it is told. Try `trigger.post: confidence`.    |
| Loss not finite           | Lower learning rate; `lora.qlora` on 4-bit.                                            |

**Run one of these at a time.** Each process holds its own model and training state.
Two 1.7B benchmarks side by side, plus test workers, used 40 GB of RAM and 50 GB of
swap on a 64 GB Mac. Watch memory during a first run, and stop if it starts to swap.

## Release checklist

1. `uv run ruff check .` and `uv run ruff format --check .`
2. All of steps 1 and 2 above pass.
3. `uv lock --check` and `uv build`.
4. Every number in README and RESULTS links to a run in `docs/evidence/`.
5. `CHANGELOG.md` and `version` in `pyproject.toml` updated.

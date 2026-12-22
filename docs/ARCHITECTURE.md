# Architecture

unmind wraps a frozen language model with a small LoRA adapter per user and
trains that adapter a little after every reply. This document explains how the
pieces fit, the invariants they rely on, and where to change things.

- [The idea](#the-idea)
- [Anatomy of a turn](#anatomy-of-a-turn)
- [What is trained, and why it matters](#what-is-trained-and-why-it-matters)
- [Replay](#replay)
- [Single-tier and multi-tier adapters](#single-tier-and-multi-tier-adapters)
- [Concurrency and cancellation](#concurrency-and-cancellation)
- [Persistence](#persistence)
- [Isolation between users](#isolation-between-users)
- [Graduation](#graduation)
- [Module map](#module-map)
- [Invariants](#invariants)
- [Known limits](#known-limits)

## The idea

A normal chat model learns nothing from a conversation: once text leaves the
context window, it is gone. unmind keeps the base model frozen and gives each
user a LoRA adapter that is updated by gradient descent as they talk. What
survives the context window survives in the adapter's weights.

```mermaid
flowchart LR
  U[user message] --> W[fit prompt to window]
  W --> G[generate with base + adapter]
  G --> R[reply]
  G --> T[train adapter on this turn + replay]
  T --> S[(save user state)]
  S -. next turn .-> W
```

The base model is shared and never modified. Everything personal is in one
directory per user, which can be inspected, copied, rolled back or deleted.

## Anatomy of a turn

`Runtime.turn(user_id, message)` is an async generator that yields a `TurnEvent`
for each step:

| Stage         | What happens                                                               | Skipped when                          |
| ------------- | -------------------------------------------------------------------------- | ------------------------------------- |
| `user_load`   | Save the previous user, load this one.                                     | never (instant if already active)     |
| `pre_update`  | Train on the previous exchange before replying.                            | `trigger.pre` says no (default)       |
| `generate`    | Evict old turns to fit the prompt budget, stream tokens, measure surprise. | never                                 |
| `post_update` | Synthesize fact pairs (optional), mix in replay, take a few SGD steps.     | `trigger.post` says no                |
| `hypernet`    | Forward-only adapter blend (experimental).                                 | `hypernet.enabled` is false (default) |
| `save`        | Persist weights, optimizer, conversation.                                  | never                                 |
| `turn`        | Terminator.                                                                | turn failed or was cancelled          |

`monitor` / `alert` events appear after an update that looks unhealthy. With
`train.async_post_update`, `post_update` is announced as `queued`, the turn ends,
and training plus saving continue in the background.

**Prompt window.** `prompt_window.fit_prompt` drops the oldest turns until the
rendered prompt fits `generate.max_prompt_tokens` (default: `max_seq_length`
minus `max_new_tokens`). System messages and the newest turn are always kept.

**Surprise** is the mean negative log-likelihood, in nats per token, of the reply
under the model's raw logits. It does not depend on temperature or top-p. The
`surprise` and `confidence` triggers use it.

## What is trained, and why it matters

This is the most important design decision in the project, and it came from
experiments ([RESULTS.md](RESULTS.md)).

| Objective                                    | Trains the model to                         | Recalls facts?                                                         |
| -------------------------------------------- | ------------------------------------------- | ---------------------------------------------------------------------- |
| `train.loss: sft` (default)                  | reproduce its own replies, given the prompt | No. The user's fact is in the prompt, which is masked out of the loss. |
| `train.loss: ntp`                            | predict every token of the exchange         | No. The fact is learned only as a continuation of its own sentence.    |
| `synthesis.enabled`                          | answer a question whose answer is the fact  | Yes, but facts interfere with each other.                              |
| `synthesis.enabled` + `synthesis.pin_replay` | the same, rehearsed on later turns          | Yes. This is the recommended setup.                                    |

With synthesis on, the model is asked to turn each user message into up to
`max_pairs` question/answer pairs. An answer is kept only if it is a literal
span of the message (`verbatim_answers`), so the adapter is never trained on a
paraphrase. If nothing survives, one generic question is paired with the most
salient span. The pairs are trained as ordinary response-masked examples.

[`configs/recall.yaml`](../configs/recall.yaml) turns this on. **The library
default does not**: out of the box unmind adapts behaviour, not memory.

## Replay

Training on one turn at a time makes the adapter forget earlier ones, so each
update mixes in stored exchanges. `replay.mix_ratio` is the long-run fraction of
a batch that comes from replay (drawn randomly per update).

| Policy           | Evicts                                             | Samples                 |
| ---------------- | -------------------------------------------------- | ----------------------- |
| `fifo` (default) | oldest                                             | uniformly               |
| `reservoir`      | randomly, so all of history is equally represented | uniformly               |
| `importance`     | lowest weight                                      | in proportion to weight |
| `recency`        | oldest                                             | newest first            |

An entry's weight is its training loss (surprising turns matter more), or
`synthesis.replay_weight` for synthesized facts. Pinned entries are never
evicted. Weights only have an effect under `importance`.

## Single-tier and multi-tier adapters

By default each user has one adapter. Setting `lora.tiers` gives them several
named adapters that are **summed** at inference and trained **one at a time**.
[`configs/tiered.yaml`](../configs/tiered.yaml) defines a `session` tier that is
wiped on every load and a durable `default` tier.

Each tier can override rank, learning rate, steps, replay buffer and
`inference_weight`. `Runtime.consolidate` moves learning between tiers by
distillation: the source tier answers replayed prompts and the destination is
trained to imitate it, optionally skipping answers the source was unsure about.

Internally the single adapter is simply the tier named `None`, so both modes
share one code path for loading, training, resetting and saving.

## Concurrency and cancellation

There is one model per process, and its weights are mutable shared state.

- **One lock.** `Runtime` serialises every turn, for every user, through a single
  `asyncio.Lock`. Per-user locks would let one user's load swap the adapter out
  from under another user's training step.
- **Background updates own the lock.** With `async_post_update`, the background
  task holds it until the save completes. The next turn waits.
- **Threads are never abandoned.** Blocking work runs in threads, which Python
  cannot interrupt. `workers.run_to_completion` delays a cancellation until the
  thread is done, so the lock is never released while something still uses the
  model.
- **Stopping early is safe.** If the caller stops iterating, generation is told to
  stop at the next token, the worker is joined, and the half-finished exchange is
  removed from history.
- **Synchronous methods refuse to race.** `reset_user`, `snapshot`, `graduate`
  and others raise if a background update is in flight. Call `flush` first.

Throughput is therefore one turn at a time per process. To serve more, run more
processes, each owning a disjoint set of users.

## Persistence

```
<storage.root>/<user>/
  meta.json               schema version, update count, last loss
  turns.msgpack           full conversation
  replay.msgpack          replay buffer
  adapter/                LoRA weights (single-tier)
  optimizer_state.pt      Adam moments (single-tier)
  adapters/<tier>/        weights + optimizer_state.pt (multi-tier)
  replays/<tier>.msgpack  private replay buffers (multi-tier, if configured)
  snapshots/<name>/       copies made by `snapshot` and `graduate`
  base/                   merged model, after `graduate`
  input_history           prompt history of `unmind chat`
```

- Every file is written to a temporary name and renamed into place. A crash leaves
  the previous version, never a truncated one.
- Weights are written before `meta.json`, so counters never claim updates that the
  weights lack. Files are replaced one by one, so a crash can leave, say, new
  weights with the previous conversation. That is safe to load.
- An unreadable `meta.json`, `turns.msgpack` or `replay.msgpack` is renamed to
  `*.corrupt.<n>` with an error in the log, and that one file starts empty.
- State written by a newer schema is refused, not guessed at.
- `.pt` and `.bin` files are loaded with `weights_only=True`.

## Isolation between users

- User, tier and snapshot names are checked against an allow-list before they
  become paths (`storage.validate_name`).
- Loading a user sets **every** adapter: from disk if saved, otherwise to its
  initial weights. Nothing is left over from the previous user.
- If a load fails, nobody is active, so a half-loaded adapter cannot be saved.
- `AdapterPool` derives collision-free adapter names from user ids.

All users in one state root share a process and a filesystem. That is separation
against mistakes, not a security boundary: see [SECURITY.md](../SECURITY.md).

## Graduation

`graduate` merges a user's adapter into a private copy of the base model and
starts a fresh adapter on top. Because an adapter is only meaningful on the base
it was trained against, the runtime enforces the pairing:

- a runtime on Alice's graduated base refuses to load anyone else;
- a runtime on the original base refuses to load Alice;
- after deleting Alice, that runtime refuses further turns, because the merged
  weights are still in memory.

The CLI picks the right base automatically (`storage.resolve_base_model`).

## Module map

```mermaid
flowchart TD
  cli[cli/] --> runtime
  cli --> suite[eval/suite]
  suite --> benches[eval/*] --> runtime
  runtime --> lifecycle & generation & prompt_window & adapter_stack & storage & train_step & losses & triggers & monitor
  runtime -.optional.-> consolidation & unlearn & fact_synthesis & memory_reader & prompt_rewrite & hypernet
  runtime --> backends[backends/]
  storage --> state --> replay_policy
  adapter_stack --> storage
```

| Module                                            | Responsibility                                                               |
| ------------------------------------------------- | ---------------------------------------------------------------------------- |
| `config.py`                                       | Every setting, with bounds and defaults. The single source of truth.         |
| `runtime.py`                                      | Turn loop, active user, updates.                                             |
| `generation.py`, `prompt_window.py`, `workers.py` | Cancellable streaming; prompt eviction; safe threads.                        |
| `lifecycle.py`                                    | Snapshot, rollback, graduate, export.                                        |
| `consolidation.py`, `unlearn.py`                  | Tier distillation; training away from an exchange.                           |
| `losses.py`, `train_step.py`                      | Batches and the optimizer step (skips non-finite steps).                     |
| `fact_synthesis.py`                               | Message to question/answer pairs.                                            |
| `adapter_stack.py`                                | Multi-tier adapters on one peft model.                                       |
| `storage.py`, `state.py`                          | On-disk layout; in-memory user state.                                        |
| `replay_policy.py`, `triggers.py`, `monitor.py`   | Replay strategies; when to train; health checks.                             |
| `backends/`                                       | Model loading: `hf` (CUDA, MPS, CPU) and `unsloth` (CUDA).                   |
| `adapter_inspect.py`, `adapter_compress.py`       | Offline adapter analysis and SVD compression.                                |
| `adapter_pool.py`                                 | Several users' adapters resident on one model (library use).                 |
| `memory_reader.py`, `prompt_rewrite.py`           | Optional: retrieve replay into the prompt; rewrite the prompt.               |
| `hypernet.py`, `fast_weights.py`                  | Research components. `hypernet` has a runtime hook; `fast_weights` does not. |
| `eval/`                                           | Benchmarks, paired statistics, suite runner.                                 |
| `cli/`, `console.py`                              | Commands, REPL, terminal output.                                             |

Plug-in points (replay policies, backends, benchmarks) are registries; see
[EXTENDING.md](EXTENDING.md).

## Invariants

Changing any of these silently invalidates results or corrupts state. Each has a
test.

1. A prompt over budget is never returned while more than one turn remains.
2. Benchmark rows count only if the fact was absent from the exact prompt sent.
3. The model lock is held whenever weights are read or written.
4. A non-finite loss or gradient never reaches the optimizer.
5. A user is only ever run on the base their adapter was trained on.
6. Loading a user leaves no weights from the previous one.
7. A reply cut off by the length cap is never trained to end there, and an empty
   reply is never trained on.
8. Given the same config and seed, adapter initialisation and replay sampling
   repeat exactly.

## Known limits

- One turn at a time per process; loading a different user reads from disk.
- Recall has been tested on one 1.7B model with short facts and few turns. See
  [RESULTS.md](RESULTS.md) before relying on it.
- `unlearn` reduces the chance of reproducing an exchange. It does not prove
  removal. Only `reset` deletes.
- The conversation file grows without bound.
- The MLX backend is a placeholder that raises an error.

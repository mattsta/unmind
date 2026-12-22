# CLAUDE.md — working in `unmind`

Agent-facing guide for this repo. Read this first; it points to the detailed
docs. Keep it current when you change project-wide facts (status, principles,
doc set).

---

## What this project is (purpose + vision)

**unmind treats continuous test-time training as a first-class inference
primitive.** Each conversational turn becomes a self-supervised SGD step on a
**per-user LoRA adapter**. The base model is frozen; all per-user drift lives in
the adapter, which is portable and introspectable.

**The thesis:** over many turns, a per-user adapter accumulates a compressed,
weight-resident representation of _that user's_ concept space — facts,
vocabulary, voice, entity bindings — that persists after the context window
forgets it.

**End-goal use cases:** personal assistants with durable memory; per-tenant
multi-user serving (one frozen base + N cheap adapters via `AdapterPool`);
privacy-respecting forgetting (`unmind unlearn`); style/voice adaptation; and a
research substrate for objective design and forward-only adaptation.

### History / where we are (the central question, answered)

The project's gating question was _"does per-user LoRA drift actually make a
fact recallable after it leaves the context window?"_ For a long time this was
**untested** — the benchmark measured nothing (the seeded fact never actually
left the prompt). The arc that closed it:

1. **Made the instrument valid** — real prompt-window eviction
   (`cfg.generate.max_prompt_tokens`) + per-probe `fact_in_prompt` /
   `valid_adapter_only` flags + deterministic (greedy) decode.
2. **Measured the null** — plain SFT and NTP recall **0.00** even at ~3e-6
   training loss: the fact lives in the _masked prompt_, never a training
   _target_. The loop adapts behaviour, not memory.
3. **Found the fix** — `cfg.synthesis`: distil each turn into
   `(probe-shaped query → verbatim fact)` SFT pairs so the fact IS the target;
   `cfg.synthesis.pin_replay` rehearses it across turns.
4. **Demonstrated it** — **verbatim adapter-only recall of all 3 facts after
   eviction, Δ +1.000 on SmolLM2-1.7B** (synthesis + rehearsal). Ladder:
   `0.667 artifact → SFT 0.00 → NTP 0.00 → synthesis-once 0.333 →
   synthesis+rehearsal 1.000`.
   Development facts, unseeded.
5. **Next: reliability.** The 3-fact result is a development result; recall is not yet
   dependable.

**The empirical LOG is [`docs/RESULTS.md`](docs/RESULTS.md)** — read it for current
numbers.

---

## How to work in this repo

- **`uv` for everything.** Every Python tool call starts with `uv run`. Never bare
  `python`/`pytest`. Python 3.13.
- **Gates before you call something done:**
  ```bash
  uv run ruff check . && uv run ruff format --check .
  uv run pytest -m "not smoke"                    # under a minute, no model
  uv run pytest -m "smoke and not perf"           # slow; loads SmolLM2-135M
  uv run pytest -m perf                           # timing test; run it ALONE
  ```
- **Reusable infrastructure, never one-offs.** Repeatable operations go in the CLI
  (`unmind bench`), a test, or a module, not in chained shell or inline programs.
- **One model process at a time.** Never run benchmarks or smoke tests concurrently:
  two 1.7B benchmarks at once reached 40 GB RAM plus 50 GB swap. Ask before 1B+ runs.
- **No scheduled CI.** Workflows run on push, pull request or manual start only.
- **Project-local scratch only.** Write under the repo (`.scratch/`, `runs/`,
  `tests/.scratch/`, `examples/.scratch/`), never `/tmp` or `~/.cache`.
- **Docs + tests in lockstep.** A capability ships with its config setting, a test,
  and the relevant docs in the SAME change. `tests/test_cli.py` fails if a command
  is undocumented.

### Design principles (these are load-bearing — honor them)

- **Explicit over implicit / configuration-driven.** New capabilities surface as a
  `cfg.*` field (Pydantic, bounded), NOT a heuristic. Extension points are
  registries (`REPLAY_POLICIES`, `BACKENDS`, `eval.suite.benchmarks`), not if/elif.
- **Visibility over magic.** Every load/save/restore/update is a `TurnEvent` and/or
  a log line. `DriftMonitor` watches adapter health.
- **Forward and correct only.** No compat layers — pre-release, no external users.
- **Embed compensations, don't list blockers.** Build the fix.

### Benchmark validity rules (a number is meaningless without these)

1. Greedy decode and seeded training (`unmind bench` does both).
2. The fact actually left the prompt: only `valid_adapter_only=true` pairs count.
   `prompt_window.fit_prompt` is therefore a _validity_ dependency.
3. Examples, not seeds, are the unit of evidence.
4. Keyword score is canonical; the small LLM judge is advisory and unreliable.

Method: [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md).

---

## Architecture (one-screen map; full detail in docs/ARCHITECTURE.md)

`src/unmind/` — `runtime.py` is the orchestrator (turn loop; one runtime-wide model
lock). `generation.py` / `prompt_window.py` / `workers.py` = cancellable streaming,
eviction, threads that are never abandoned. `lifecycle.py` = snapshot, rollback,
graduate, export. `config.py` = every setting. `state.py` / `storage.py` = user
state + crash-safe persistence. `losses.py` / `train_step.py` / `triggers.py` = the
update. `adapter_stack.py` (multi-tier), `consolidation.py`, `unlearn.py`,
`fact_synthesis.py`, `replay_policy.py`, `monitor.py`, `backends/`, `eval/`
(benchmarks, `stats.py`, `suite.py`), `cli/`.

Easy to break:

- peft's `get/set_peft_model_state_dict` target the adapter named `default` unless
  given `adapter_name`. Always go through `Runtime.adapter_state` /
  `_set_adapter_state`; forgetting this once leaked weights between users.
- `Runtime.turn` must not `yield` inside `finally` or `except`.
- Run blocking model work with `workers.run_to_completion`, not `asyncio.to_thread`.

**CLI:** boolean flags take a value (`--quick true`). Config is `--cfg FILE` plus
`--cfg.<path> VALUE`. Tiers are config-file-only.

---

## Documentation index

| Doc                                                         | Purpose                                                         |
| ----------------------------------------------------------- | --------------------------------------------------------------- |
| [`README.md`](README.md)                                    | Overview, install, quick start, results summary.                |
| [`docs/USAGE.md`](docs/USAGE.md)                            | Guide: first session, configurations, recipes, troubleshooting. |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)              | Design, invariants, module map.                                 |
| [`docs/RUNBOOK.md`](docs/RUNBOOK.md)                        | Operations: setup, monitoring, incidents, validation, release.  |
| [`docs/CLI.md`](docs/CLI.md) / [`docs/API.md`](docs/API.md) | Reference.                                                      |
| [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)                  | Method and how to read a report.                                |
| [`docs/RESULTS.md`](docs/RESULTS.md)                        | **The empirical log.** Evidence in `docs/evidence/`.            |
| [`docs/EXTENDING.md`](docs/EXTENDING.md)                    | Recipes for each plug-in point.                                 |
| [`docs/ROADMAP.md`](docs/ROADMAP.md)                        | Status and open questions.                                      |

## Continuing the research

1. Run the gates. 2. Read RESULTS.md and the open questions in ROADMAP.md.
2. Change one thing, as a config under `configs/`. 4. `uv run unmind bench ...`.
3. Copy the run to `docs/evidence/` and add an honest RESULTS.md entry.

# Changelog

## 0.1.0 (unreleased)

First public version: per-user LoRA adapters trained on every chat turn, with fact
synthesis and rehearsal, replay policies, multi-tier adapters, consolidation,
snapshots, graduation, export, unlearning, async updates, health monitoring, a CLI,
and a benchmark suite.

Problems found and fixed while preparing the release:

**Isolation and data safety**

- Multi-tier: loading a user without a saved tier kept the _previous user's_ weights
  in every tier except `default`. All tiers are now set on every load.
- User, tier and snapshot names were joined to paths unchecked, so
  `reset_user("..")` could delete outside the state root.
- `AdapterPool` gave ids such as `a.b` and `a_b` the same adapter.
- A graduated base could be used to serve other users.
- A failed load could leave a half-loaded adapter that the next save wrote to disk.
- Adapter files are written atomically and read without executing pickled code.

**Reliability**

- A generation error hung the turn for up to 10 minutes.
- Stopping a reply early left generation running after the model lock was released.
- `turn_sync` with async updates cancelled the update.
- A non-finite loss or gradient was applied to the weights and then saved.
- `/rollback` and `/snapshots` ignored multi-tier snapshots.
- `rollback` and `unlearn` ignored `storage.root` from the config.

**Measurement**

- A reply cut off by `max_new_tokens` was trained with an end-of-text token, which
  taught the model to stop mid-sentence.
- `neg_control` and `gen_eval` scored alternative spellings of an answer as if all
  were required, so a correct answer could score 0.33 or 0.5.
- Averages included rows in which the fact was still in the prompt.
- Adapter initialisation was unseeded, so runs could not be repeated.
- NTP training truncated long conversations at the wrong end, dropping the newest
  turn.

**Interface**

- `unmind bench` replaces the five benchmark commands and the runner script. Runs
  get their own directory with provenance and paired statistics.
- New commands: `doctor`, `users`, `reset`.
- Commands exit non-zero on failure, and JSON output is clean.
- Core dependencies are declared; `unsloth` moved to the `cuda` extra.
- Hub uploads are private by default.

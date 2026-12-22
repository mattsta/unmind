# Command-line reference

`uv run unmind <command> --help` prints the same information.

**Conventions**

- Configuration: `--cfg FILE`, `--cfg.<path> VALUE`, or both; later flags win.
  `--print_config` shows the merged result and exits.
- Boolean flags take a value: `--quick true`.
- `--json_out true` prints one JSON document on stdout. Everything else goes to
  stderr, so piping to `jq` is safe.
- Exit status: 0 success, 1 failure, 2 invalid arguments.
- Commands that load a model find state through `--cfg.storage.root`. Commands
  that only read files take `--state_root`. Both default to `./.unmind_state`.

| Command                                                                              | Purpose                                   | Loads model |
| ------------------------------------------------------------------------------------ | ----------------------------------------- | ----------- |
| [`chat`](#unmind-chat)                                                               | Talk, training as you go                  | yes         |
| [`bench`](#unmind-bench)                                                             | Measure training on vs off                | yes         |
| [`doctor`](#unmind-doctor)                                                           | Check the machine and config              | no          |
| [`users`](#unmind-users), [`stats`](#unmind-stats)                                   | List users; one user's counters           | no          |
| [`inspect`](#unmind-inspect), [`diff`](#unmind-diff), [`compress`](#unmind-compress) | Analyse or shrink saved adapters          | no          |
| [`snapshot`](#unmind-snapshot), [`rollback`](#unmind-rollback)                       | Save and restore adapters                 | yes         |
| [`consolidate`](#unmind-consolidate)                                                 | Distil one tier into another              | yes         |
| [`graduate`](#unmind-graduate), [`merge`](#unmind-merge)                             | Merge into a private base; export a model | yes         |
| [`unlearn`](#unmind-unlearn)                                                         | Train away from one exchange              | yes         |
| [`reset`](#unmind-reset)                                                             | Delete a user                             | no          |

## unmind chat

`unmind chat --user NAME [--cfg ...]`

Creates the user on first use. Slash commands:

| Command                          | Effect                                           |
| -------------------------------- | ------------------------------------------------ |
| `/help`                          | List commands                                    |
| `/info`, `/stats`                | Configuration and state; counters                |
| `/history [N]`                   | Last N turns                                     |
| `/replay`                        | Replay entries with their numbers                |
| `/pin <seq>...`, `/pin last <n>` | Protect entries from eviction                    |
| `/unpin <seq>...`, `/unpin all`  | Undo                                             |
| `/pre on\|off`, `/post on\|off`  | Update before / after each reply                 |
| `/unlearn last`                  | Train away from the last exchange                |
| `/consolidate <src> <dst> [n]`   | Distil between tiers                             |
| `/snapshot <name>`, `/snapshots` | Save; list                                       |
| `/rollback <name> [tier]`        | Restore a snapshot                               |
| `/clear`                         | Delete conversation and replay, keep the adapter |
| `/graduate [tier]`               | Merge into a private base                        |
| `/reset`                         | Delete everything for this user                  |
| `/quit`                          | Exit (also ctrl-d)                               |

Destructive commands describe what will happen and need a typed `yes`. Input
starting with `/` is never sent to the model. Ctrl-C during a reply stops it and
discards that exchange.

## unmind bench

`unmind bench [--cfg ...] [options]`. See [BENCHMARKS.md](BENCHMARKS.md).

| Option               | Default         | Meaning                                                          |
| -------------------- | --------------- | ---------------------------------------------------------------- |
| `--benchmarks`       | `all`           | Comma-separated: `recall,hard_recall,neg_control,gen_eval,style` |
| `--seeds`            | 1               | Training runs per example                                        |
| `--quick`            | false           | Pipeline check only; the numbers are not results                 |
| `--examples_limit`   | all             | First N examples of each                                         |
| `--max_filler_turns` | 14              | Most turns used to push a fact out of the prompt                 |
| `--filler_turns`     | 12              | `gen_eval`: training turns before re-testing                     |
| `--rounds`           | 3               | `style`: passes over the priming prompts                         |
| `--judge_model`      | none            | Extra advisory grading                                           |
| `--name`, `--out`    | `bench`, `runs` | Label and parent directory                                       |
| `--keep_state`       | false           | Keep the benchmark users' adapters                               |

## unmind doctor

`unmind doctor [--cfg ...] [--json_out true]`. Exits 1 if a check fails.

## unmind users

`unmind users [--state_root DIR] [--json_out true]`

## unmind stats

`unmind stats --user NAME [--state_root DIR]`. Always JSON.

## unmind inspect

`unmind inspect --user NAME [--tier T] [--top_layers 8] [--top_singular 4]`

Per-layer norms and singular values. For a multi-tier user without `--tier`, lists
the tiers.

## unmind diff

`unmind diff --user_a A --user_b B [--tier T] [--top_layers 8]`

Per-layer distance and cosine similarity. Both users need the same layout.

## unmind compress

`unmind compress --user NAME --rank R [--tier T] [--output DIR]`

Writes a lower-rank copy of the adapter by SVD and reports the error. The original
is not changed.

## unmind snapshot

`unmind snapshot --user NAME --name LABEL [--cfg ...]`. Refuses an existing label.

## unmind rollback

`unmind rollback --user NAME [--snapshot LABEL] [--tier T] [--cfg ...]`

Without `--snapshot`, lists them without loading a model.

## unmind consolidate

`unmind consolidate --user NAME --src_tier A --dst_tier B --cfg FILE`

Options: `--n_samples 8`, `--max_new_tokens 128`, `--confidence_threshold X`
(discard teacher replies above X nats/token). Needs a multi-tier config.

## unmind graduate

`unmind graduate --user NAME [--mode collapse|single] [--tier T] [--cfg ...]`

## unmind merge

`unmind merge --user NAME --output DIR [--tier T|all] [--push_to_hub OWNER/REPO]
[--hub_private false] [--cfg ...]`

Hub repositories are private unless `--hub_private false`.

## unmind unlearn

`unmind unlearn --user NAME --user_message TEXT --assistant_message TEXT [--cfg ...]`

Options: `--tier`, `--n_ascent_steps 4`, `--n_rehearsal_steps 4`, `--force true`.
Exits 1, changing nothing, if the exchange is not found. Not verified deletion.

## unmind reset

`unmind reset --user NAME [--yes true] [--state_root DIR]`

Permanently deletes the user's directory. Asks for the user id unless `--yes true`.

## Configuration reference

Defined with bounds and comments in
[`src/unmind/config.py`](../src/unmind/config.py). Most used:

| Key                                           | Default                         | Meaning                                   |
| --------------------------------------------- | ------------------------------- | ----------------------------------------- |
| `model.name`                                  | `unsloth/Llama-3.2-1B-Instruct` | Hugging Face id or local path             |
| `model.max_seq_length`                        | 4096                            | Training and prompt length limit          |
| `model.load_in_4bit`                          | true                            | CUDA only                                 |
| `backend.kind` / `backend.device`             | `auto`                          | `hf`, `unsloth` / `cuda`, `mps`, `cpu`    |
| `lora.r` / `lora.lora_alpha`                  | 16 / 32                         | Adapter capacity and scale                |
| `lora.random_state`                           | 3407                            | Adapter initialisation seed               |
| `lora.tiers`, `lora.primary_tier`             | none, `default`                 | Multi-tier (file only)                    |
| `train.loss`                                  | `sft`                           | or `ntp`                                  |
| `train.learning_rate`                         | 1e-4                            |                                           |
| `train.max_steps_per_update`                  | 4                               | SGD steps per turn                        |
| `train.async_post_update`                     | false                           | Train after replying                      |
| `trigger.pre` / `trigger.post`                | `never` / `always`              | also `every_n`, `surprise`, `confidence`  |
| `generate.max_new_tokens`                     | 512                             |                                           |
| `generate.max_prompt_tokens`                  | derived                         | Older turns are dropped beyond this       |
| `generate.memory_top_k`                       | 0                               | Put the best replay matches in the prompt |
| `synthesis.enabled`                           | false                           | Train question → fact pairs               |
| `synthesis.pin_replay`                        | false                           | Keep rehearsing them                      |
| `replay.policy` / `mix_ratio` / `buffer_size` | `fifo` / 0.25 / 32              |                                           |
| `replay.seed`                                 | none                            | Set for reproducible sampling             |
| `monitor.nan_policy`                          | `warn`                          | or `halt`                                 |
| `storage.root`                                | `./.unmind_state`               |                                           |
| `telemetry.event_log_path`                    | none                            | JSONL event log                           |

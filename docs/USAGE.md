# Usage guide

How to run unmind and get useful behaviour out of it. For every flag see
[CLI.md](CLI.md); for Python see [API.md](API.md); for operating it over time see
[RUNBOOK.md](RUNBOOK.md).

- [Install](#install)
- [First session](#first-session)
- [Choose a configuration](#choose-a-configuration)
- [Recipes](#recipes)
- [Reading the output](#reading-the-output)
- [Tuning](#tuning)
- [Troubleshooting](#troubleshooting)

## Install

Requires Python 3.13 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync                  # Apple Silicon, CPU, or plain CUDA
uv sync --extra cuda     # NVIDIA: adds unsloth, 4-bit loading, 8-bit Adam
uv run unmind doctor --cfg configs/recall.yaml
```

`doctor` checks the accelerator, backend, model cache and disk without loading a
model. Fix anything marked `FAIL`; `warn` lines explain what will differ.

## First session

Start with a tiny model to see the loop work (a 270 MB download):

```bash
uv run unmind chat --user demo \
    --cfg.model.name HuggingFaceTB/SmolLM2-135M-Instruct \
    --cfg.model.load_in_4bit false --cfg.train.optimizer adamw
```

Send a few messages. After each reply you will see a `post-update` line with a
loss: the adapter just trained. Leave with ctrl-d, then look at what was saved:

```bash
uv run unmind users
uv run unmind stats   --user demo
uv run unmind inspect --user demo     # which layers changed most
```

Run the same `chat` command again and the session resumes, adapter included.

A 135M model shows the mechanics, not the memory. For that:

```bash
uv run unmind chat --user me --cfg configs/recall.yaml
```

Tell it something specific ("my project passcode is 7341-9082"), talk about other
things for several turns, then ask. This config keeps only 256 prompt tokens, so
the fact soon leaves the context and the answer has to come from the adapter.

## Choose a configuration

Configuration is a YAML file, dotted flags, or both. Later flags win:

```bash
uv run unmind chat --user me --cfg configs/recall.yaml --cfg.train.learning_rate 1e-4
uv run unmind chat --user me --cfg configs/recall.yaml --print_config   # show the result
```

| You want                                         | Use                    |
| ------------------------------------------------ | ---------------------- |
| Facts remembered after they leave the context    | `configs/recall.yaml`  |
| A scratch adapter per session plus a durable one | `configs/tiered.yaml`  |
| Behaviour and tone to adapt, not facts           | the defaults           |
| To reproduce the development experiments         | `configs/experiments/` |

Use the **same LoRA shape and base model** for a user every time. A different rank
or target modules is refused with an explanation. A different base model only
warns, and gives poor output.

To make a custom file, copy a shipped one. Boolean flags take a value
(`--cfg.synthesis.enabled true`). `lora.tiers` can only be set in a file.

## Recipes

### Remember facts

The three settings that matter, already in `configs/recall.yaml`:

```yaml
synthesis: { enabled: true, pin_replay: true, require_async: false }
replay: { policy: importance, mix_ratio: 0.5 }
train: { learning_rate: 2.0e-4, max_steps_per_update: 4 }
```

State one fact per message, in plain words. For real use raise
`model.max_seq_length` and `generate.max_prompt_tokens`; the shipped values are
small on purpose, to test memory rather than context.

### Reply first, train afterwards

```bash
--cfg.train.async_post_update true --cfg.synthesis.require_async true
```

The reply returns immediately and training uses the time you spend typing. The
next message waits if training has not finished.

### Avoid training on doubtful replies

```bash
--cfg.trigger.post confidence --cfg.trigger.confidence_threshold 1.0
```

Trains only when the reply's surprise was at most 1.0 nats/token. `surprise` is
the opposite: train only on unexpected turns.

### Try something risky, then undo it

```bash
uv run unmind snapshot --user me --name before --cfg configs/recall.yaml
# ... experiment ...
uv run unmind rollback --user me                         # list snapshots
uv run unmind rollback --user me --snapshot before --cfg configs/recall.yaml
```

Rollback restores the adapter. Conversation and replay stay as they are.

### Separate session and long-term memory

```bash
uv run unmind chat --user me --cfg configs/tiered.yaml
uv run unmind consolidate --user me --src_tier session --dst_tier default \
    --cfg configs/tiered.yaml
```

In Python, choose the tier per turn with `rt.turn(..., target_tier="session")`.
In `chat`, updates go to `primary_tier`. The `session` tier is erased whenever the
user is loaded, so consolidate from **inside** the session that trained it
(`/consolidate session default`), or in the same process.

### Take the result elsewhere

```bash
uv run unmind merge --user me --output ./my-model --cfg configs/recall.yaml
```

Writes a standard Hugging Face model with the adapter merged in. Add
`--push_to_hub owner/name` to upload it. Repositories are created private unless
you pass `--hub_private false`; merged weights can repeat what you told the model.

### Make learning permanent

`unmind graduate --user me` merges the adapter into a private base and starts a
fresh adapter. Use it when a long-lived adapter has stabilised. It costs a full
model on disk per user, and the user can no longer share a process with others.

### Forget something

| Goal                                            | Command                             | Guarantee                  |
| ----------------------------------------------- | ----------------------------------- | -------------------------- |
| Start a new conversation, keep what was learned | `/clear`                            | history and replay deleted |
| Make one exchange less likely to resurface      | `unmind unlearn` or `/unlearn last` | none; best effort          |
| Erase a person                                  | `unmind reset --user x`             | their directory is deleted |

`unlearn` needs the exact text of both messages. It leaves the conversation text
on disk, and does not remove question/answer pairs that synthesis derived from the
exchange. For a deletion request use `reset`.

## Reading the output

```
  · user state           0ms
  · generating    prompt=64 tokens
model > ...
  · generate         1.20s · 48 tok · 40.0 tok/s · ppl=1.45
  · post-update      2.10s · loss=0.3120
  · saved            0.35s
```

- **loss** is measured before the last optimizer step of this update. It falls on
  familiar topics and jumps on new ones. A very low loss does **not** mean a fact
  will be recalled: see [what is trained](ARCHITECTURE.md#what-is-trained-and-why-it-matters).
- **ppl** is the model's perplexity on its own reply. 1 is certainty.
- **monitor** lines are health alerts; see the [runbook](RUNBOOK.md#monitoring).

For a permanent record set `--cfg.telemetry.event_log_path events.jsonl`. It
includes message text unless `--cfg.telemetry.include_response_text false`.

## Tuning

Change one thing at a time and measure it with `unmind bench` rather than by feel.

| Symptom                        | Try                                                                                                                                    |
| ------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------- |
| Facts not recalled             | Confirm `synthesis.enabled` and `pin_replay`, and `replay.policy: importance`. Then raise `max_steps_per_update`. Then a larger model. |
| Facts mixed up with each other | More rehearsal: higher `mix_ratio` or `replay_weight`; larger `buffer_size`.                                                           |
| Repetitive or degraded replies | Lower `learning_rate` or steps. Roll back, or `/clear` if the conversation itself is stuck.                                            |
| Turns too slow                 | `async_post_update`, fewer steps, smaller `max_seq_length`.                                                                            |
| Out of memory                  | Smaller `max_seq_length`, lower rank, smaller model; on CUDA `load_in_4bit` with `lora.qlora`.                                         |

## Troubleshooting

**`saved adapter is incompatible with the live LoRAConfig`.** This user was trained
with a different rank or modules. Use the original config, or another `--user`.

**`has a graduated base; their adapter is only valid on it`.** Python only: create
the runtime with `storage.resolve_base_model(...)` as the model name.

**`cfg.synthesis.enabled requires cfg.train.async_post_update=True`.** Synthesis
adds a generation to each turn. Accept the delay with
`--cfg.synthesis.require_async false`, or enable async updates.

**`load_in_4bit ignored on device=mps`.** Expected off CUDA. Set
`model.load_in_4bit: false` to silence it.

**401 or gated-repo errors.** Accept the model's licence on Hugging Face and set
`HF_TOKEN`. The SmolLM2 models used here are not gated.

**It "remembers" right after I tell it.** The fact is still in the prompt. Watch
the `prompt=` count, or lower `generate.max_prompt_tokens`.

**Benchmark says `no valid pairs`.** The fact never left the prompt, so nothing was
measured. Raise `--max_filler_turns` or lower `--cfg.generate.max_prompt_tokens`.

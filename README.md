# unmind

**A chat model that keeps learning from you, in its weights.**

unmind gives each user a small LoRA adapter on top of a frozen language model and
trains it a little after every reply. What you tell it can outlive the context
window, because it is stored in the adapter instead of the prompt.

```bash
uv sync
uv run unmind chat --user me --cfg configs/recall.yaml
```

> **Status: research software, alpha.** Facts can be stored and recalled
> from the adapter, but not dependably yet. Reliability is the current focus.

## How it works

1. You send a message; the base model plus _your_ adapter replies.
2. The model turns your message into question/answer pairs ("What is my passcode?" →
   "7341-9082") and trains the adapter on them, mixed with rehearsal of earlier ones.
3. Your adapter, optimizer state and history are saved to your own directory.

Step 2 is the key. Simply training on the conversation, the obvious approach,
reached near-zero loss and recalled **nothing**: the model learned to repeat its own
replies, not your facts. [ARCHITECTURE.md](docs/ARCHITECTURE.md) explains why.

## Results

In development experiments on a 1.7B model, with each fact verifiably gone from the
prompt, only question-and-answer training brought facts back word for word, and rehearsing
those pairs helped further. Ordinary fine-tuning on the same turns recalled none.

Recall is not dependable yet, and the model learns false statements the same way it
learns true ones. [RESULTS.md](docs/RESULTS.md) has the experiments and the reasoning;
[ROADMAP.md](docs/ROADMAP.md) lists what comes next.

## Install

Python 3.13 and [uv](https://docs.astral.sh/uv/).

| Hardware                                 | Command                |
| ---------------------------------------- | ---------------------- |
| Apple Silicon, CPU                       | `uv sync`              |
| NVIDIA (adds unsloth, 4-bit, 8-bit Adam) | `uv sync --extra cuda` |

```bash
uv run unmind doctor --cfg configs/recall.yaml   # checks the machine, loads nothing
```

Development and testing so far have been on Apple Silicon. The CUDA path is
implemented but not covered by the automated tests.

## Use it

**Command line**

```bash
uv run unmind chat --user me --cfg configs/recall.yaml        # /help inside
uv run unmind users                                           # who has state
uv run unmind snapshot --user me --name before --cfg configs/recall.yaml
uv run unmind merge --user me --output ./my-model --cfg configs/recall.yaml
uv run unmind reset --user me                                 # delete everything
```

**Python**

```python
import yaml
from unmind import Runtime, UnmindConfig

rt = Runtime(UnmindConfig.model_validate(yaml.safe_load(open("configs/recall.yaml"))))
print(rt.turn_sync("me", "My project passcode is 7341-9082."))
rt.close()
```

Fact memory is **off in the library defaults**; `configs/recall.yaml` turns it on.

**Measure it yourself**

```bash
uv run unmind bench --benchmarks hard_recall --cfg configs/recall.yaml
```

This compares training on and off, discards any case where the fact was still in the
prompt, and writes a report with every response.

## What else is in the box

- **Replay policies** (FIFO, reservoir, importance, recency) and pinning
- **Multi-tier adapters**: a per-session tier plus a durable one, with distillation
  between them
- **Snapshots, rollback, graduation** into a private base, **export** to a standard
  Hugging Face model
- **Unlearning** by gradient ascent (best effort, not deletion)
- **Background training**, health alerts, JSONL event log
- **Offline tools** to inspect, compare and compress adapters

## Limits

- One turn at a time per process, and training adds seconds to each turn.
- It learns falsehoods as readily as facts.
- Your data is stored unencrypted, and adapters can reproduce it. See
  [SECURITY.md](SECURITY.md).

## Documentation

|                                                                                               |                                                            |
| --------------------------------------------------------------------------------------------- | ---------------------------------------------------------- |
| [Usage guide](docs/USAGE.md)                                                                  | First session, choosing a config, recipes, troubleshooting |
| [Architecture](docs/ARCHITECTURE.md)                                                          | How it works, invariants, module map                       |
| [Runbook](docs/RUNBOOK.md)                                                                    | Deploying, monitoring, incidents, validation               |
| [CLI](docs/CLI.md) · [Python API](docs/API.md)                                                | Reference                                                  |
| [Benchmark method](docs/BENCHMARKS.md) · [Results log](docs/RESULTS.md)                       | Evidence and how to read it                                |
| [Extending](docs/EXTENDING.md) · [Contributing](CONTRIBUTING.md) · [Roadmap](docs/ROADMAP.md) | Development                                                |
| [Examples](examples/README.md)                                                                | Runnable scripts                                           |

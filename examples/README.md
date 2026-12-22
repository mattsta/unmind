# Examples

Runnable scripts for the Python API. Each writes only to `examples/.scratch/` and
uses SmolLM2-135M, which shows the mechanics rather than good answers.

```bash
uv run python examples/single_tier_chat.py
```

| Script                    | Shows                                                        |
| ------------------------- | ------------------------------------------------------------ |
| `single_tier_chat.py`     | One user, one adapter, state restored between runs           |
| `multi_tier_chat.py`      | Two tiers with different ranks and learning rates            |
| `consolidate_tiers.py`    | Distilling one tier into another                             |
| `fact_synthesis_demo.py`  | Turning a message into question/answer training pairs        |
| `unlearn_demo.py`         | Training away from an exchange, with losses before and after |
| `drift_monitor_demo.py`   | Health alerts, triggered on purpose with tiny thresholds     |
| `multi_tenant_pool.py`    | `AdapterPool` with eviction and reload                       |
| `custom_replay_policy.py` | Registering a replay policy (no model needed)                |
| `hypernet_demo.py`        | Forward-only adaptation with an untrained hypernetwork       |

New examples: keep state under `examples/.scratch/`, close the `Runtime` in a
`finally`, and add a row above.

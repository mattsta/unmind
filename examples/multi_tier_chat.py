"""Multi-tier programmatic example.

Run from the project root with:

    uv run python examples/multi_tier_chat.py

Demonstrates:

  - Configuring `cfg.lora.tiers` to enable hierarchical mode.
  - Per-tier `train` overrides: ephemeral runs with a higher LR +
    fewer steps per turn; default inherits the global `cfg.train`.
  - Routing per-turn updates to specific tiers via `target_tier=`.
  - Per-tier `update_count` / weight isolation: training the `ephemeral`
    tier doesn't disturb the `default` tier's weights.
  - Stats reporting per-tier optimizer + adapter sizes.

State persists under `./examples/.scratch/multi_tier/`. Wipe that dir to
start clean. The example never touches paths outside the project root.
"""

from __future__ import annotations

import asyncio
import shutil
from pathlib import Path

from unmind import Runtime
from unmind.config import (
    LoRAConfig,
    LoRATierConfig,
    ModelConfig,
    StorageConfig,
    TierTrainOverrideConfig,
    TrainStepConfig,
    UnmindConfig,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
STATE_ROOT = PROJECT_ROOT / "examples" / ".scratch" / "multi_tier"


async def main() -> None:
    if STATE_ROOT.exists():
        shutil.rmtree(STATE_ROOT)
    STATE_ROOT.mkdir(parents=True, exist_ok=True)

    cfg = UnmindConfig(
        model=ModelConfig(
            name="HuggingFaceTB/SmolLM2-135M-Instruct",
            load_in_4bit=False,
            max_seq_length=1024,
        ),
        lora=LoRAConfig(
            # Two tiers for the example: a `default` (peft's first-adapter
            # name; the safest primary) and an `ephemeral` per-conversation
            # tier with higher rank for fast drift. The ephemeral tier also
            # uses a per-tier `train` override — higher LR + fewer
            # steps so it absorbs short-term context aggressively without
            # disturbing the slower-moving `default` tier.
            tiers={
                "default": LoRATierConfig(r=16, lora_alpha=32),
                "ephemeral": LoRATierConfig(
                    r=64,
                    lora_alpha=128,
                    train=TierTrainOverrideConfig(
                        learning_rate=5e-4,
                        max_steps_per_update=2,
                    ),
                    # This tier auto-resets on every load_user, so each
                    # CLI invocation starts with a fresh ephemeral adapter.
                    # The "default" tier persists across sessions as usual.
                    auto_reset_on_load=True,
                ),
            },
            primary_tier="default",
        ),
        train=TrainStepConfig(
            optimizer="adamw",
            learning_rate=1e-4,
            max_steps_per_update=1,  # default tier inherits this
        ),
        storage=StorageConfig(root=str(STATE_ROOT)),
    )

    rt = Runtime(cfg)
    user = "tiered_demo"
    try:
        assert rt.is_tiered, "expected tiered runtime"
        print(f"tiered runtime — attached: {rt.stack.attached_tiers}")
        print(f"primary tier: {cfg.lora.primary_tier}")
        # Surface the resolved per-tier training config so the user can see
        # exactly what each tier will use (visibility principle).
        rt.load_user(user)
        for tname in rt.stack.attached_tiers:
            t = rt.train_config_for(tname)
            print(
                f"  tier {tname:9s}  lr={t.learning_rate:.1e}  "
                f"steps_per_update={t.max_steps_per_update}  "
                f"weight_decay={t.weight_decay}"
            )
        print()

        # Turn 1 — default tier (primary). update_count goes to 1.
        print("--- turn 1: implicit primary (default) ---")
        await rt.collect(user, "Hi! Remember that my favourite colour is teal.")
        print_tier_stats(rt, user)

        # Turn 2 — explicit ephemeral. ephemeral's update_count is per-tier.
        print("\n--- turn 2: explicit ephemeral ---")
        await rt.collect(
            user,
            "Style note: be terse and use short sentences.",
            target_tier="ephemeral",
        )
        print_tier_stats(rt, user)

        # Turn 3 — back to default. The ephemeral tier's drift sits on top.
        print("\n--- turn 3: implicit primary (default) ---")
        await rt.collect(user, "What's my favourite colour?")
        print_tier_stats(rt, user)

        # On-disk: per-tier adapter dirs + optimizer state.
        print("\non-disk layout:")
        for child in sorted((STATE_ROOT / user / "adapters").iterdir()):
            files = sorted(p.name for p in child.iterdir())
            print(f"  adapters/{child.name}/  files: {files}")
    finally:
        rt.close()


def print_tier_stats(rt: Runtime, user: str) -> None:
    s = rt.stats(user)
    print(
        f"  loaded={s['loaded']}  tiered={s['tiered']}  "
        f"update_count={s['update_count']}  last_loss={s.get('last_loss')}"
    )
    for tier_name, info in s["tiers"].items():
        size_mb = info["optimizer_state_bytes"] / (1024 * 1024)
        print(
            f"  tier {tier_name:9s} params={info['param_count']:>10,d}  "
            f"adapter={info['adapter_present']}  "
            f"opt_state_present={info['optimizer_state_present']} "
            f"({size_mb:.1f}MB)"
        )


if __name__ == "__main__":
    asyncio.run(main())

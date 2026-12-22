"""Minimal single-tier programmatic example.

Run from the project root with:

    uv run python examples/single_tier_chat.py

Drives a few turns against `Runtime`, prints the streaming events, and shows
the final stats so you can see update_count and last_loss progress.

State persists under `./examples/.scratch/state/`. Wipe that dir to start
clean. The example never touches paths outside the project root.
"""

from __future__ import annotations

import asyncio
import shutil
from pathlib import Path

from unmind import Runtime
from unmind.config import (
    ModelConfig,
    StorageConfig,
    TrainStepConfig,
    UnmindConfig,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
STATE_ROOT = PROJECT_ROOT / "examples" / ".scratch" / "single_tier"


async def main() -> None:
    # Wipe per-run so the example is reproducible.
    if STATE_ROOT.exists():
        shutil.rmtree(STATE_ROOT)
    STATE_ROOT.mkdir(parents=True, exist_ok=True)

    cfg = UnmindConfig(
        model=ModelConfig(
            name="HuggingFaceTB/SmolLM2-135M-Instruct",
            load_in_4bit=False,
            max_seq_length=1024,
        ),
        train=TrainStepConfig(
            optimizer="adamw",  # AdamW8bit is CUDA-only; this example runs anywhere
            max_steps_per_update=1,
        ),
        storage=StorageConfig(root=str(STATE_ROOT)),
    )

    rt = Runtime(cfg)
    user = "demo"
    try:
        # Eager load — surfaces any restored state cleanly.
        state = rt.load_user(user)
        print(f"loaded {len(state.turns)} prior turns, update_count={state.update_count}")

        prompts = [
            "Hi! Remember that my favourite colour is teal.",
            "What's the capital of France?",
            "What did I tell you my favourite colour was?",
        ]

        for prompt in prompts:
            print(f"\nyou > {prompt}")
            print("model > ", end="", flush=True)
            async for ev in rt.turn(user, prompt):
                if ev.stage == "generate" and ev.kind == "token":
                    print(ev.text or "", end="", flush=True)
                elif ev.stage == "post_update" and ev.kind == "complete":
                    print(
                        f"\n  [post_update {ev.duration_ms / 1000:.1f}s loss={ev.loss:.4f}]", end=""
                    )
                elif ev.stage == "save" and ev.kind == "complete":
                    print()  # newline at end of turn

        stats = rt.stats(user)
        print("\nfinal stats:")
        for k, v in stats.items():
            if isinstance(v, float):
                print(f"  {k}: {v:.4f}")
            else:
                print(f"  {k}: {v}")
    finally:
        rt.close()


if __name__ == "__main__":
    asyncio.run(main())

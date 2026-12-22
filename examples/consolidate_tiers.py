"""Tier-to-tier distillation example.

Run from the project root with:

    uv run python examples/consolidate_tiers.py

Drives the full sleep-cycle distillation flow:

  1. Configures a multi-tier runtime (default + ephemeral).
  2. Drives several real conversational turns into the `ephemeral` tier
     so it accumulates per-conversation drift AND populates the user's
     replay buffer.
  3. Snapshots the pre-distillation state of both tiers.
  4. Calls `rt.consolidate(...)` to distill ephemeral -> default.
  5. Prints a side-by-side weight-norm summary so you can see ephemeral
     stayed put while default moved.

State persists under `./examples/.scratch/consolidate/`. Wipe that dir to
start clean. The example never touches paths outside the project root.
"""

from __future__ import annotations

import asyncio
import shutil
from pathlib import Path

import torch

from unmind import Runtime
from unmind.config import (
    LoRAConfig,
    LoRATierConfig,
    ModelConfig,
    StorageConfig,
    TrainStepConfig,
    UnmindConfig,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
STATE_ROOT = PROJECT_ROOT / "examples" / ".scratch" / "consolidate"


def first_lora_b_norm(rt: Runtime, tier: str) -> float:
    """Frobenius norm of one lora_B weight matrix in `tier`. Picks the first
    one we find — sufficient as a "did this tier change" signal."""
    for name, p in rt.model.named_parameters():
        if f".{tier}." in name and ".lora_B." in name:
            return float(p.detach().to(torch.float32).norm().item())
    return 0.0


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
            tiers={
                "default": LoRATierConfig(r=16, lora_alpha=32),
                "ephemeral": LoRATierConfig(r=64, lora_alpha=128),
            },
            primary_tier="default",
        ),
        train=TrainStepConfig(
            optimizer="adamw",
            max_steps_per_update=1,
        ),
        storage=StorageConfig(root=str(STATE_ROOT)),
    )

    rt = Runtime(cfg)
    user = "consolidate_demo"
    try:
        # 1. Load user (creates fresh state dir).
        rt.load_user(user)
        print(f"tiered runtime — attached: {rt.stack.attached_tiers}")

        # 2. Drive a few turns into ephemeral so it drifts and the replay
        #    buffer fills up.
        prompts = [
            "What is photosynthesis? One sentence.",
            "Name one primary color.",
            "What is the capital of Japan?",
            "How many letters are in the English alphabet?",
        ]
        for p in prompts:
            await rt.collect(user, p, target_tier="ephemeral")

        eph_pre = first_lora_b_norm(rt, "ephemeral")
        def_pre = first_lora_b_norm(rt, "default")
        print()
        print("--- before consolidation ---")
        print(f"  ephemeral lora_B norm: {eph_pre:.4f} (drift accumulated)")
        print(f"  default   lora_B norm: {def_pre:.4f} (still zero-init)")

        # 3. Consolidate ephemeral -> default. The src tier is the teacher;
        #    the dst tier learns to mimic it on representative inputs.
        print()
        print("--- consolidating ephemeral -> default ---")
        summary = rt.consolidate(
            user,
            src_tier="ephemeral",
            dst_tier="default",
            n_samples=3,
            max_new_tokens=48,
        )
        print(f"  n_samples used: {summary['n_samples']}")
        print(f"  generation:    {summary['generation_ms'] / 1000:.1f}s")
        print(f"  training:      {summary['training_ms'] / 1000:.1f}s")
        print(f"  final loss:    {summary['final_loss']:.4f}")
        for prompt, response in zip(
            summary["teacher_prompts"], summary["teacher_responses"], strict=True
        ):
            print(f"  teacher: {prompt!r}")
            print(f"           -> {response!r}")

        eph_post = first_lora_b_norm(rt, "ephemeral")
        def_post = first_lora_b_norm(rt, "default")
        print()
        print("--- after consolidation ---")
        print(
            f"  ephemeral lora_B norm: {eph_post:.4f} (unchanged: {abs(eph_post - eph_pre) < 1e-6})"
        )
        print(f"  default   lora_B norm: {def_post:.4f} (now non-zero: {def_post > 0})")
    finally:
        rt.close()


if __name__ == "__main__":
    asyncio.run(main())

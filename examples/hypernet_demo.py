"""Forward-only adaptation via the Hypernet runtime seam (C1).

Run from the project root with:

    uv run python examples/hypernet_demo.py

Demonstrates `cfg.hypernet`: instead of per-turn SGD, the runtime summarises
the history, a `Hypernet` PREDICTS a LoRA delta, and the runtime blends it onto
the active adapter — NO backprop (`cfg.trigger.post=never`). The adapter still
drifts turn-over-turn; the drift comes from forward passes, not gradient steps.

A freshly-built Hypernet is zero-initialised (predicts zeros → no-op), so to
make the mechanism *visible* we randomise its output layer here. In a real
deployment those weights come from TRAINING the hypernet on (summary,
SGD-derived-delta) pairs harvested from normal runs — that training is the
research task this seam unblocks.

State persists under `./examples/.scratch/hypernet/`.
"""

from __future__ import annotations

import asyncio
import shutil
from pathlib import Path

import torch

from unmind import Runtime
from unmind.config import (
    HypernetConfig,
    ModelConfig,
    StorageConfig,
    TrainStepConfig,
    TriggerConfig,
    UnmindConfig,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
STATE_ROOT = PROJECT_ROOT / "examples" / ".scratch" / "hypernet"


async def main() -> None:
    if STATE_ROOT.exists():
        shutil.rmtree(STATE_ROOT)
    STATE_ROOT.mkdir(parents=True, exist_ok=True)

    cfg = UnmindConfig(
        model=ModelConfig(
            name="HuggingFaceTB/SmolLM2-135M-Instruct", load_in_4bit=False, max_seq_length=1024
        ),
        train=TrainStepConfig(optimizer="adamw", max_steps_per_update=1),
        # NO per-turn SGD — the hypernet is the only adaptation signal.
        trigger=TriggerConfig(pre="never", post="never"),
        hypernet=HypernetConfig(enabled=True, target_layer="q_proj", alpha=0.5),
        storage=StorageConfig(root=str(STATE_ROOT)),
    )
    cfg.generate.max_new_tokens = 16

    rt = Runtime(cfg)
    user = "hn_demo"
    try:
        # Make the (otherwise zero-init → no-op) hypernet predict non-zero
        # deltas so the mechanism is visible. NORMALLY these weights are TRAINED.
        with torch.no_grad():
            rt._hypernet.net[-1].weight.normal_(0.0, 0.01)
        print(
            f"hypernet built: {rt._hypernet.num_parameters():,} params, "
            f"target={cfg.hypernet.target_layer}, alpha={cfg.hypernet.alpha}\n"
        )

        norm_before = rt._active_adapter_norm()
        print(f"adapter Frobenius norm (pristine): {norm_before:.4f}")

        blended_events = 0
        for prompt in ["Tell me about lakes.", "What's a good hobby?", "Describe a city."]:
            print(f"\nyou > {prompt}")
            print("model > ", end="", flush=True)
            async for ev in rt.turn(user, prompt):
                if ev.stage == "generate" and ev.kind == "token":
                    print(ev.text or "", end="", flush=True)
                elif ev.stage == "hypernet" and ev.kind == "complete":
                    blended_events += 1
                    print(
                        f"\n  [hypernet: blended {ev.info['blended_pairs']} q_proj pair(s) "
                        f"· |Δ|={ev.info['delta_norm']:.3f}]"
                    )
                elif ev.stage == "save" and ev.kind == "complete":
                    print()

        norm_after = rt._active_adapter_norm()
        stats = rt.stats(user)
        print(f"\nadapter Frobenius norm (after 3 forward-only blends): {norm_after:.4f}")
        print(f"update_count (SGD steps): {stats['update_count']}  (expected 0 — no backprop)")

        assert blended_events == 3, blended_events
        assert stats["update_count"] == 0, "no SGD should have run (trigger.post=never)"
        assert norm_after > norm_before, "forward-only blends should have drifted the adapter"
        print(
            "\nThe adapter drifted with ZERO gradient steps — the Hypernet seam turns a "
            "forward summary into a weight delta. Train the hypernet on real SGD deltas "
            "and this becomes a cheaper alternative to per-turn SGD."
        )
    finally:
        rt.close()


if __name__ == "__main__":
    asyncio.run(main())

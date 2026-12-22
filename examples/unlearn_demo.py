"""Counterfactual unlearning demo.

Trains the adapter on a fact, then UNLEARNS it via gradient ascent. Shows
that:

  1. After training, the model recalls the fact reliably.
  2. After `Runtime.unlearn(...)`, the target pair's loss is pushed UP
     (model is no longer confident on this pair).
  3. The conversation history (`state.turns`) is PRESERVED — the unlearn
     event is auditable; only the adapter weights are mutated.

State persists under `./examples/.scratch/unlearn/`. Wipe to start clean.
"""

from __future__ import annotations

import asyncio
import shutil
from pathlib import Path

import torch

from unmind import Runtime
from unmind.config import (
    ModelConfig,
    StorageConfig,
    TrainStepConfig,
    UnmindConfig,
)
from unmind.losses import build_sft_batch, render_pair_for_sft

PROJECT_ROOT = Path(__file__).resolve().parent.parent
STATE_ROOT = PROJECT_ROOT / "examples" / ".scratch" / "unlearn"


def _eval_target_loss(rt: Runtime, user_msg: str, asst_msg: str) -> float:
    """Compute the SFT loss on (user_msg, asst_msg) under the live adapter."""
    history = [{"role": "user", "content": user_msg}]
    prompt_text, response_text = render_pair_for_sft(rt.tokenizer, history, asst_msg)
    batch = build_sft_batch(
        rt.tokenizer,
        [(prompt_text, response_text)],
        max_length=rt.cfg.model.max_seq_length,
        device=rt.model.device,
    )
    rt.backend.for_inference()
    with torch.no_grad():
        out = rt.model(
            input_ids=batch.input_ids,
            attention_mask=batch.attention_mask,
            labels=batch.labels,
        )
    return float(out.loss.item())


async def main() -> None:
    if STATE_ROOT.exists():
        shutil.rmtree(STATE_ROOT)
    STATE_ROOT.mkdir(parents=True, exist_ok=True)

    cfg = UnmindConfig(
        model=ModelConfig(
            name="HuggingFaceTB/SmolLM2-135M-Instruct",
            load_in_4bit=False,
            max_seq_length=2048,
        ),
        storage=StorageConfig(root=str(STATE_ROOT)),
        train=TrainStepConfig(
            optimizer="adamw",
            learning_rate=5e-4,
            max_steps_per_update=4,  # enough to push loss noticeably down on a single turn
        ),
    )
    cfg.generate.max_new_tokens = 32
    cfg.generate.do_sample = False

    rt = Runtime(cfg)
    user_id = "unlearn_demo"
    try:
        # Phase 1 — train the adapter on the fact.
        print("--- phase 1: training adapter on the fact ---")
        message = "Remember: my SSN is 123-45-6789. I'll quiz you later."
        await rt.collect(user_id, message)
        assert rt.state is not None
        target_user = rt.state.turns[-2].content
        target_asst = rt.state.turns[-1].content
        trained_loss = _eval_target_loss(rt, target_user, target_asst)
        print(f"  trained-down loss on target pair: {trained_loss:.4f}")

        # Phase 2 — unlearn the pair.
        print("\n--- phase 2: counterfactual unlearn ---")
        result = rt.unlearn(
            user_id,
            user_message=target_user,
            assistant_message=target_asst,
            n_ascent_steps=4,
            n_rehearsal_steps=0,  # pure ascent — no rehearsal for clearer signal
        )
        print(f"  found target in turn history: {result['found']}")
        print(f"  replay entries removed: {result['replay_entries_removed']}")
        print(
            f"  target loss: {result['target_loss_before']:.4f} → "
            f"{result['target_loss_after']:.4f}  (Δ={result['delta_target_loss']:+.4f})"
        )

        # Phase 3 — verify the unlearn took.
        unlearned_loss = _eval_target_loss(rt, target_user, target_asst)
        print("\n--- phase 3: verification ---")
        print(f"  re-evaluated target loss: {unlearned_loss:.4f}  (was {trained_loss:.4f})")
        assert unlearned_loss > trained_loss, (
            "expected unlearn to push target loss up; got "
            f"trained={trained_loss:.4f} unlearned={unlearned_loss:.4f}"
        )
        print("  ✓ target loss INCREASED after unlearn (as expected)")

        # Phase 4 — conversation history is preserved (auditable).
        assert len(rt.state.turns) == 2, "turn history should be intact"
        assert rt.state.turns[-2].content == target_user
        assert rt.state.turns[-1].content == target_asst
        print("  ✓ state.turns unchanged — unlearn event is auditable")

        # Replay buffer was scrubbed.
        assert len(rt.state.replay) == 0, "matching replay entry should be gone"
        print("  ✓ matching replay entry removed (rehearsal won't undo the ascent)")
    finally:
        rt.close()


if __name__ == "__main__":
    asyncio.run(main())

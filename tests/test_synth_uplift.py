"""Smoke tests for the recall-uplift levers (need a real tokenizer/model).

Covers: fit_prompt_fast == exact-loop equivalence (validity-critical — an
under-count would re-admit an evicted fact), verbatim-snap synthesis producing
literal targets, and pin_replay admitting (query->fact) pairs to the buffer.
Model-free parser/snap/config behaviour lives in tests/test_audit_fixes.py.
"""

from __future__ import annotations

import pytest

from unmind.config import (
    FactSynthesisConfig,
    GenerateConfig,
    ModelConfig,
    ReplayConfig,
    StorageConfig,
    TrainStepConfig,
    UnmindConfig,
)
from unmind.runtime import Runtime

pytestmark = pytest.mark.smoke

SMOKE_MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"


def _cfg(scratch_dir, **over):
    base = UnmindConfig(
        model=ModelConfig(name=SMOKE_MODEL, load_in_4bit=False, max_seq_length=512),
        train=TrainStepConfig(optimizer="adamw", max_steps_per_update=1),
        storage=StorageConfig(root=str(scratch_dir / "state")),
    )
    for k, v in over.items():
        setattr(base, k, v)
    return base


def test_fit_prompt_fast_matches_exact(scratch_dir):
    """The O(N) fast eviction path must select the SAME surviving prompt as the
    exact per-eviction loop — never under-evict (which would re-admit a fact)."""
    rt = Runtime(_cfg(scratch_dir, generate=GenerateConfig(max_prompt_tokens=80)))
    try:
        # A long history that overflows the 80-token prompt window.
        msgs = []
        for i in range(20):
            msgs.append(
                {"role": "user", "content": f"this is filler user turn number {i} with words"}
            )
            msgs.append({"role": "assistant", "content": f"acknowledged turn {i} understood"})
        msgs.append({"role": "user", "content": "the final probe question goes here"})

        rt.cfg.generate.fit_prompt_fast = True
        text_fast, n_fast, ev_fast = rt.fit_prompt(msgs)
        rt.cfg.generate.fit_prompt_fast = False
        text_exact, n_exact, ev_exact = rt.fit_prompt(msgs)

        budget = rt.prompt_budget()
        assert n_fast <= budget and n_exact <= budget  # both respect the budget
        assert ev_fast == ev_exact, (ev_fast, ev_exact)  # identical eviction count
        assert text_fast == text_exact  # identical surviving prompt
    finally:
        rt.close()


async def test_synthesis_verbatim_targets(scratch_dir, fresh_user_id):
    """With verbatim_answers, synthesized pairs train the user's LITERAL span
    (or the content-free fallback) — never a paraphrase."""
    cfg = _cfg(
        scratch_dir,
        synthesis=FactSynthesisConfig(
            enabled=True, require_async=False, verbatim_answers=True, fallback_on_empty=True
        ),
    )
    cfg.generate.max_new_tokens = 8
    rt = Runtime(cfg)
    try:
        msg = "My project entry passcode is 7341-9082."
        async for _ in rt.turn(fresh_user_id, msg):
            pass
        raw = rt.state.diag.synth_pairs
        assert raw, "synthesis produced no pairs (expected at least the fallback)"
        # every synthesized answer is a verbatim substring of the user message
        for _q, a in raw:
            assert a.lower() in msg.lower(), f"answer {a!r} is not a verbatim span of the user msg"
    finally:
        rt.close()


async def test_pin_replay_admits_synth_to_buffer(scratch_dir, fresh_user_id):
    """pin_replay admits (query->fact) pairs to the replay buffer so they
    rehearse on later turns."""
    cfg = _cfg(
        scratch_dir,
        synthesis=FactSynthesisConfig(
            enabled=True,
            require_async=False,
            verbatim_answers=True,
            pin_replay=True,
            replay_weight=4.0,
        ),
        replay=ReplayConfig(policy="importance", buffer_size=32),
    )
    cfg.generate.max_new_tokens = 8
    rt = Runtime(cfg)
    try:
        async for _ in rt.turn(fresh_user_id, "My project entry passcode is 7341-9082."):
            pass
        entries = rt.state.replay.entries()
        # the buffer should contain a synth fact entry (assistant content = the verbatim fact)
        facts = [e.pair.assistant_turn.content for e in entries]
        assert any("7341-9082" in f for f in facts), facts
        # and at least one entry carries the elevated synth replay_weight
        assert any(e.weight == 4.0 for e in entries), [e.weight for e in entries]
    finally:
        rt.close()


def test_require_async_guard_raises(scratch_dir):
    """synthesis.enabled with require_async (default) but no async_post_update
    must raise at construction (latency invariant; mirrors the hypernet guard)."""
    cfg = _cfg(
        scratch_dir,
        synthesis=FactSynthesisConfig(enabled=True, require_async=True),
    )
    # async_post_update defaults False -> guard fires.
    with pytest.raises(ValueError, match="async_post_update"):
        Runtime(cfg)

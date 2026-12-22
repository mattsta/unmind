"""Pure-python tests for consolidation module shape.

The end-to-end algorithm is exercised by a smoke test in test_smoke.py.
This file covers: dataclass invariants, summary/detailed dict format,
and the validation guards (single-tier rejection, same src/dst, missing
tiers) — all of which can be verified without a model.
"""

from __future__ import annotations

import inspect

import pytest

from unmind.consolidation import (
    ConsolidationConfig,
    ConsolidationResult,
    consolidate,
)


def test_consolidation_config_defaults():
    cfg = ConsolidationConfig()
    assert cfg.n_samples == 8
    assert cfg.max_new_tokens == 128
    assert cfg.do_sample is False  # deterministic teacher by default


def test_consolidation_result_summary_drops_large_fields():
    result = ConsolidationResult(
        user_id="u",
        src_tier="ephemeral",
        dst_tier="default",
        n_samples=2,
        samples_filtered=0,
        teacher_prompts=["p1", "p2"],
        teacher_responses=["r1", "r2"],
        teacher_surprises=[0.5, 0.7],
        losses=[1.0, 0.5],
        final_loss=0.5,
        generation_ms=100.0,
        training_ms=200.0,
    )
    s = result.summary()
    assert s["n_samples"] == 2
    assert s["samples_filtered"] == 0
    assert s["n_losses"] == 2
    assert s["final_loss"] == 0.5
    assert s["mean_teacher_surprise"] == pytest.approx(0.6)
    assert "teacher_prompts" not in s  # large fields dropped from summary
    assert "teacher_responses" not in s


def test_consolidation_result_detailed_truncates_responses():
    long_response = "x" * 500
    result = ConsolidationResult(
        user_id="u",
        src_tier="a",
        dst_tier="b",
        n_samples=1,
        samples_filtered=2,
        teacher_prompts=["p"],
        teacher_responses=[long_response],
        teacher_surprises=[1.2],
        losses=[0.5],
        final_loss=0.5,
        generation_ms=10.0,
        training_ms=20.0,
    )
    d = result.detailed(response_chars=50)
    assert len(d["teacher_responses"][0]) == 50 + 3  # 50 + "..."
    assert d["teacher_prompts"] == ["p"]
    assert d["losses"] == [0.5]
    assert d["teacher_surprises"] == [1.2]
    assert d["samples_filtered"] == 2


def test_consolidation_config_confidence_threshold_default_none():
    """Default behaviour is no filtering."""
    cfg = ConsolidationConfig()
    assert cfg.confidence_threshold is None


def test_consolidation_config_confidence_threshold_can_be_set():
    cfg = ConsolidationConfig(confidence_threshold=1.5)
    assert cfg.confidence_threshold == 1.5


def test_consolidate_signature_matches_runtime_call_site():
    """Lock in the function signature — runtime.consolidate calls into this
    by keyword and the names must match."""
    sig = inspect.signature(consolidate)
    params = sig.parameters
    assert "rt" in params
    assert "user_id" in params
    assert "src_tier" in params
    assert "dst_tier" in params
    assert "config" in params
    # Tier args should be keyword-only.
    assert params["src_tier"].kind == inspect.Parameter.KEYWORD_ONLY
    assert params["dst_tier"].kind == inspect.Parameter.KEYWORD_ONLY


def test_consolidate_single_tier_runtime_raises():
    """Single-tier runtime → raise. We synthesize a minimal stand-in for the
    runtime so the check fires before any model touching."""

    class _StubRuntime:
        is_tiered = False
        _stack = None

    with pytest.raises(ValueError, match=r"multi-tier"):
        consolidate(
            _StubRuntime(),  # type: ignore[arg-type]
            "u",
            src_tier="a",
            dst_tier="b",
        )


class _StubStack:
    """Minimal stand-in for AdapterStack used by the consolidate validation
    tests. attached_tiers is set per-instance to avoid mutable class
    attribute warnings."""

    def __init__(self, attached_tiers: list[str]) -> None:
        self.attached_tiers = list(attached_tiers)

    def set_inference_active(self, *_):
        pass

    def train_tier(self, *_):
        pass


class _StubRuntime:
    is_tiered = True

    def __init__(self, stack: _StubStack) -> None:
        self.stack = stack


def test_consolidate_same_tier_raises():
    rt = _StubRuntime(_StubStack(["a", "b"]))
    with pytest.raises(ValueError, match=r"must differ"):
        consolidate(rt, "u", src_tier="a", dst_tier="a")  # type: ignore[arg-type]


def test_consolidate_missing_tier_raises():
    rt = _StubRuntime(_StubStack(["default"]))
    with pytest.raises(ValueError, match=r"not attached"):
        consolidate(rt, "u", src_tier="default", dst_tier="ephemeral")  # type: ignore[arg-type]

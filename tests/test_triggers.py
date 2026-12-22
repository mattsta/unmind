"""Tests for update-policy triggers, including the Confidence verifier gate."""

from __future__ import annotations

import pytest

from unmind.config import TriggerConfig
from unmind.state import ReplayBuffer, UserState
from unmind.triggers import Confidence, EveryN, Surprise, always, from_config, never


def _state(update_count: int = 0) -> UserState:
    return UserState(
        user_id="u",
        replay=ReplayBuffer(8),
        update_count=update_count,
    )


def test_always_always_fires():
    assert always(_state()) is True
    assert always(_state(), surprise=0.0) is True
    assert always(_state(), surprise=10.0) is True


def test_never_never_fires():
    assert never(_state()) is False
    assert never(_state(), surprise=0.0) is False


def test_every_n():
    trig = EveryN(n=3)
    # update_count starts at 0 → 0 % 3 == 0 → fires
    assert trig(_state(update_count=0)) is True
    assert trig(_state(update_count=1)) is False
    assert trig(_state(update_count=2)) is False
    assert trig(_state(update_count=3)) is True
    assert trig(_state(update_count=6)) is True


def test_surprise_threshold():
    trig = Surprise(threshold=1.5)
    # No surprise → never fires (we don't know yet)
    assert trig(_state(), surprise=None) is False
    # Below threshold → no fire
    assert trig(_state(), surprise=1.0) is False
    # At threshold → fires (>=)
    assert trig(_state(), surprise=1.5) is True
    # Above → fires
    assert trig(_state(), surprise=3.0) is True


def test_confidence_threshold_inverse_of_surprise():
    """Confidence is the dual: fires when surprise <= threshold (low surprise =
    confident output, safe to consolidate)."""
    trig = Confidence(threshold=1.0)
    assert trig(_state(), surprise=None) is False  # unknown → safe default = no fire
    assert trig(_state(), surprise=0.5) is True  # confident
    assert trig(_state(), surprise=1.0) is True  # at threshold
    assert trig(_state(), surprise=1.5) is False  # uncertain → don't reinforce


def test_confidence_and_surprise_are_complementary_at_boundary():
    """At exactly the threshold, both fire (both use <= or >=). Below, only
    Confidence fires. Above, only Surprise fires. They overlap at the
    threshold itself but disagree everywhere else."""
    threshold = 1.5
    surp = Surprise(threshold=threshold)
    conf = Confidence(threshold=threshold)

    # Below threshold: only Confidence fires.
    assert surp(_state(), surprise=0.5) is False
    assert conf(_state(), surprise=0.5) is True

    # Above threshold: only Surprise fires.
    assert surp(_state(), surprise=3.0) is True
    assert conf(_state(), surprise=3.0) is False


def test_from_config_post_confidence():
    cfg = TriggerConfig(post="confidence", confidence_threshold=0.8)
    trig = from_config(cfg, "post")
    assert isinstance(trig, Confidence)
    assert trig.threshold == 0.8
    # And it actually fires correctly
    assert trig(_state(), surprise=0.5) is True
    assert trig(_state(), surprise=1.0) is False


def test_from_config_pre_surprise():
    cfg = TriggerConfig(pre="surprise", surprise_threshold=2.0)
    trig = from_config(cfg, "pre")
    assert isinstance(trig, Surprise)
    assert trig.threshold == 2.0


def test_from_config_invalid_mode():
    with pytest.raises(ValueError, match="must be 'pre' or 'post'"):
        from_config(TriggerConfig(), "middle")


def test_confidence_threshold_default_in_config():
    """The new TriggerConfig.confidence_threshold should have a sensible default."""
    cfg = TriggerConfig()
    assert cfg.confidence_threshold > 0
    assert cfg.confidence_threshold < 5  # nats/token sanity bound

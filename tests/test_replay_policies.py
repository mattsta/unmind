"""Pure-python tests for replay-buffer eviction + sampling policies.

No model load. Each policy is exercised with a small toy stream so its
behaviour is deterministic with a seeded RNG.
"""

from __future__ import annotations

import random

import pytest

from unmind.replay_policy import (
    REPLAY_POLICIES,
    FIFOPolicy,
    ImportancePolicy,
    PolicyRegistry,
    RecencyPolicy,
    ReplayPolicy,
    ReservoirPolicy,
    make_policy,
)
from unmind.state import ReplayBuffer, Turn

# ---------- helpers ----------


def _t(name: str) -> Turn:
    """Tiny helper: make a Turn with role=user and `name` as content. We use
    user-only turns here because the policies don't care about role; the
    buffer just sees opaque pairs."""
    return Turn(role="user", content=name)


def _add_n(buf: ReplayBuffer, n: int, *, weight_fn=None) -> list[int]:
    """Add `n` synthetic turns; return their assigned `seq` values."""
    seqs = []
    for i in range(n):
        w = weight_fn(i) if weight_fn is not None else 1.0
        e = buf.add(_t(f"u{i}"), _t(f"a{i}"), weight=w)
        seqs.append(e.seq)
    return seqs


# ---------- factory ----------


def test_make_policy_returns_protocol_implementations():
    assert isinstance(make_policy("fifo"), ReplayPolicy)
    assert isinstance(make_policy("reservoir"), ReplayPolicy)
    assert isinstance(make_policy("importance"), ReplayPolicy)


def test_make_policy_unknown_raises():
    with pytest.raises(ValueError, match="unknown replay policy"):
        make_policy("totally-made-up")


def test_importance_temperature_passes_through():
    p = make_policy("importance", importance_temperature=2.5)
    assert isinstance(p, ImportancePolicy)
    assert p.temperature == 2.5


def test_importance_negative_temperature_raises():
    with pytest.raises(ValueError, match=">= 0"):
        ImportancePolicy(temperature=-0.1)


# ---------- FIFO ----------


def test_fifo_eviction_drops_oldest():
    buf = ReplayBuffer(3, policy=FIFOPolicy(), rng=random.Random(0))
    seqs = _add_n(buf, 5)
    # After 5 admissions to a size-3 buffer, only the last 3 survive.
    surviving = [e.seq for e in buf.entries()]
    assert surviving == seqs[-3:]


def test_fifo_pin_protects_against_eviction():
    buf = ReplayBuffer(3, policy=FIFOPolicy(), rng=random.Random(0))
    seqs = _add_n(buf, 3)  # buffer is exactly full
    assert buf.pin(seqs[0])  # pin the oldest
    _add_n(buf, 1)  # would normally evict seqs[0]; pin should save it
    surviving = sorted(e.seq for e in buf.entries())
    assert seqs[0] in surviving  # pinned survived
    # The next-oldest non-pinned (seqs[1]) was evicted instead.
    assert seqs[1] not in surviving


def test_fifo_refuses_when_all_pinned(caplog):
    import logging

    caplog.set_level(logging.WARNING)
    buf = ReplayBuffer(2, policy=FIFOPolicy(), rng=random.Random(0))
    seqs = _add_n(buf, 2)
    for s in seqs:
        assert buf.pin(s)
    # Buffer full, every slot pinned → next admit is refused.
    _add_n(buf, 1)
    assert len(buf) == 2
    assert {e.seq for e in buf.entries()} == set(seqs)
    assert any("pinned" in r.getMessage() for r in caplog.records)


# ---------- Reservoir ----------


def test_reservoir_under_capacity_just_appends():
    buf = ReplayBuffer(5, policy=ReservoirPolicy(), rng=random.Random(0))
    seqs = _add_n(buf, 3)
    assert [e.seq for e in buf.entries()] == seqs


def test_reservoir_uniform_inclusion_probability():
    """Algorithm-R property: with seed 0, every admitted item should appear
    in some buffer state when we run many trials. We don't verify the formal
    1/seen probability — that's `random.randint`'s contract — but we DO
    verify reservoir mixes early items (FIFO never would)."""
    buf = ReplayBuffer(2, policy=ReservoirPolicy(), rng=random.Random(123))
    _add_n(buf, 30)
    # If FIFO, only seqs 28, 29 would survive. Reservoir should sometimes
    # retain earlier seqs.
    surviving = sorted(e.seq for e in buf.entries())
    assert surviving != [28, 29], (
        f"reservoir didn't mix early items — got {surviving} (looks FIFO-ish)"
    )


def test_reservoir_pin_protects():
    buf = ReplayBuffer(2, policy=ReservoirPolicy(), rng=random.Random(7))
    seqs = _add_n(buf, 2)
    assert buf.pin(seqs[0])
    pinned_seq = seqs[0]
    _add_n(buf, 100)  # high churn
    surviving = {e.seq for e in buf.entries()}
    assert pinned_seq in surviving  # pinned survived 100 admissions


# ---------- Importance ----------


def test_importance_evicts_lowest_weight():
    buf = ReplayBuffer(3, policy=ImportancePolicy(), rng=random.Random(0))
    # Admit in order: high (10.0), mid (5.0), low (1.0). Buffer full.
    weights = [10.0, 5.0, 1.0]
    seqs = []
    for i, w in enumerate(weights):
        e = buf.add(_t(f"u{i}"), _t(f"a{i}"), weight=w)
        seqs.append(e.seq)
    # Add a higher-than-low entry; should evict the seq with weight 1.0.
    buf.add(_t("new"), _t("new"), weight=3.0)
    surviving = sorted(e.seq for e in buf.entries())
    assert seqs[2] not in surviving  # the weight=1.0 entry was evicted
    assert seqs[0] in surviving and seqs[1] in surviving


def test_importance_pin_overrides_low_weight():
    buf = ReplayBuffer(3, policy=ImportancePolicy(), rng=random.Random(0))
    # Pin the lowest-weight entry; it should survive eviction.
    e_low = buf.add(_t("low"), _t("low"), weight=0.01)
    buf.add(_t("med"), _t("med"), weight=5.0)
    buf.add(_t("hi"), _t("hi"), weight=10.0)
    assert buf.pin(e_low.seq)
    # Add another entry — would evict the low-weight one, but pin protects.
    buf.add(_t("new"), _t("new"), weight=2.0)
    surviving = {e.seq for e in buf.entries()}
    assert e_low.seq in surviving


def test_importance_sampling_biases_toward_high_weight():
    """Approximate test: with sharp temperature, top-weight entries should
    be sampled disproportionately often vs uniform."""
    buf = ReplayBuffer(10, policy=ImportancePolicy(temperature=4.0), rng=random.Random(42))
    # 10 entries — first 2 with high weight, rest low.
    high_seqs = []
    for i in range(2):
        e = buf.add(_t(f"hi{i}"), _t(f"hi{i}"), weight=100.0)
        high_seqs.append(e.seq)
    for i in range(8):
        buf.add(_t(f"lo{i}"), _t(f"lo{i}"), weight=0.01)

    # Sample k=2 a bunch of times; high-weight seqs should dominate.
    high_set = set(high_seqs)
    high_hits = 0
    trials = 200
    for _ in range(trials):
        sampled = buf.sample_entries(2)
        high_hits += sum(1 for e in sampled if e.seq in high_set)
    # Uniform would be ~ trials*2*(2/10) = 80. Sharp importance should hit
    # both high seqs nearly every trial → ~400. Allow generous slack.
    assert high_hits > 200, (
        f"importance sampling failed to bias toward high weight: {high_hits}/{trials * 2}"
    )


def test_importance_temperature_zero_is_uniform():
    p = ImportancePolicy(temperature=0.0)
    buf = ReplayBuffer(5, policy=p, rng=random.Random(0))
    weights = [100.0, 100.0, 0.001, 0.001, 0.001]
    for i, w in enumerate(weights):
        buf.add(_t(f"x{i}"), _t(f"x{i}"), weight=w)
    # With temperature=0, all entries have effective weight 1; sampling is
    # uniform. We can't easily assert a probability — but the call path
    # should at least not crash.
    samp = buf.sample_entries(3)
    assert len(samp) == 3


# ---------- pin/unpin API ----------


def test_pin_recent_pins_last_n():
    buf = ReplayBuffer(5, policy=FIFOPolicy(), rng=random.Random(0))
    seqs = _add_n(buf, 5)
    pinned = buf.pin_recent(2)
    assert pinned == seqs[-2:]
    assert all(e.pinned for e in buf.entries() if e.seq in pinned)


def test_unpin_seq_clears_flag():
    buf = ReplayBuffer(5, policy=FIFOPolicy(), rng=random.Random(0))
    seqs = _add_n(buf, 3)
    buf.pin(seqs[0])
    assert buf.unpin(seqs[0])
    assert not any(e.pinned for e in buf.entries())


def test_unpin_all_resets_every_pin():
    buf = ReplayBuffer(5, policy=FIFOPolicy(), rng=random.Random(0))
    _add_n(buf, 4)
    buf.pin_recent(4)
    n = buf.unpin_all()
    assert n == 4
    assert not any(e.pinned for e in buf.entries())


def test_pin_unknown_seq_returns_false():
    buf = ReplayBuffer(5, policy=FIFOPolicy(), rng=random.Random(0))
    _add_n(buf, 2)
    assert not buf.pin(999)
    assert not buf.unpin(999)


# ---------- restore_entries ----------


def test_restore_entries_renumbers_seq_and_preserves_pin():
    from unmind.state import ReplayEntry, TurnPair

    buf = ReplayBuffer(3, policy=FIFOPolicy(), rng=random.Random(0))
    fixed = [
        ReplayEntry(
            pair=TurnPair(_t(f"u{i}"), _t(f"a{i}")),
            weight=float(i),
            pinned=(i == 1),
            seq=999 - i,  # bogus old seqs to verify renumbering
        )
        for i in range(3)
    ]
    buf.restore_entries(fixed)
    es = buf.entries()
    assert [e.seq for e in es] == [0, 1, 2]
    assert es[1].pinned and not es[0].pinned and not es[2].pinned
    # Subsequent admit gets seq=3.
    e = buf.add(_t("new"), _t("new"))
    assert e.seq == 3


# ---------- buffer-level invariants ----------


def test_clear_resets_seen_and_seq():
    buf = ReplayBuffer(5, policy=FIFOPolicy(), rng=random.Random(0))
    _add_n(buf, 3)
    buf.clear()
    e = buf.add(_t("first"), _t("first"))
    assert e.seq == 0


def test_set_policy_hot_swaps():
    buf = ReplayBuffer(5, policy=FIFOPolicy(), rng=random.Random(0))
    assert buf.policy_name == "fifo"
    buf.set_policy(ReservoirPolicy())
    assert buf.policy_name == "reservoir"


# ---------- RecencyPolicy ----------


def test_recency_evicts_oldest_unpinned_and_samples_recent():
    buf = ReplayBuffer(3, policy=RecencyPolicy(), rng=random.Random(0))
    for i in range(5):
        buf.add(_t(f"u{i}"), _t(f"a{i}"))
    contents = [e.pair.user_turn.content for e in buf.entries()]
    assert contents == ["u2", "u3", "u4"]  # oldest evicted
    # sample(2) returns the two most-recent.
    sampled = buf.sample(2)
    assert [p.user_turn.content for p in sampled] == ["u3", "u4"]


def test_recency_respects_pins():
    buf = ReplayBuffer(3, policy=RecencyPolicy(), rng=random.Random(0))
    buf.add(_t("keep"), _t("a"), pinned=True)
    for i in range(4):
        buf.add(_t(f"u{i}"), _t(f"a{i}"))
    contents = {e.pair.user_turn.content for e in buf.entries()}
    assert "keep" in contents  # pinned oldest survived


# ---------- PolicyRegistry ----------


def test_registry_has_builtins():
    assert set(REPLAY_POLICIES.names()) >= {"fifo", "reservoir", "importance", "recency"}
    assert "fifo" in REPLAY_POLICIES


def test_registry_create_matches_make_policy():
    assert isinstance(REPLAY_POLICIES.create("recency"), RecencyPolicy)
    assert isinstance(make_policy("importance", importance_temperature=2.0), ImportancePolicy)
    assert make_policy("importance", importance_temperature=2.0).temperature == 2.0


def test_registry_unknown_raises():
    with pytest.raises(ValueError, match="unknown replay policy"):
        REPLAY_POLICIES.create("nope")


def test_registry_register_custom_then_make():
    reg = PolicyRegistry()
    reg.register("custom", lambda **_: FIFOPolicy())
    assert reg.names() == ["custom"]
    assert isinstance(reg.create("custom"), FIFOPolicy)

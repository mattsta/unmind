"""Pure-python tests for the unlearn module shape.

The end-to-end loss-trajectory behaviour lives in the smoke suite if/when
needed. Here we exercise the dataclass shapes, validation, and the
replay-cleaning logic that doesn't require a live model.
"""

from __future__ import annotations

import inspect

from unmind.state import ReplayBuffer, ReplayEntry, Turn, TurnPair, UserState
from unmind.unlearn import (
    UnlearnConfig,
    UnlearnResult,
    _find_and_remove_matching_turns,
    unlearn,
)


def test_unlearn_config_defaults():
    cfg = UnlearnConfig()
    assert cfg.n_ascent_steps == 4
    assert cfg.n_rehearsal_steps == 4
    assert cfg.rehearsal_n_samples == 8
    assert cfg.max_target_loss == 8.0


def test_unlearn_result_summary_shape():
    r = UnlearnResult(
        user_id="u",
        found=True,
        target_loss_before=1.5,
        target_loss_after=4.0,
        rehearsal_loss_before=2.0,
        rehearsal_loss_after=1.8,
        ascent_steps_taken=4,
        rehearsal_steps_taken=4,
        target_user_message="hi",
        target_assistant_message="bye",
        replay_entries_removed=1,
        duration_ms=12.0,
    )
    s = r.summary()
    assert s["found"] is True
    assert s["delta_target_loss"] == 2.5  # 4.0 - 1.5
    assert s["replay_entries_removed"] == 1


def test_unlearn_result_summary_handles_none_losses():
    """If no rehearsal happens, fields are None; summary doesn't crash."""
    r = UnlearnResult(
        user_id="u",
        found=False,
        target_loss_before=None,
        target_loss_after=None,
        rehearsal_loss_before=None,
        rehearsal_loss_after=None,
        ascent_steps_taken=0,
        rehearsal_steps_taken=0,
        target_user_message="x",
        target_assistant_message="y",
        replay_entries_removed=0,
        duration_ms=0.0,
    )
    s = r.summary()
    assert s["delta_target_loss"] is None


def test_find_and_remove_matching_turns_locates_and_cleans_replay():
    state = UserState(
        user_id="u",
        turns=[
            Turn(role="user", content="forget this"),
            Turn(role="assistant", content="ok forgot"),
            Turn(role="user", content="keep this"),
            Turn(role="assistant", content="kept"),
        ],
        replay=ReplayBuffer(8),
    )
    state.replay.add(state.turns[0], state.turns[1])  # the unlearn target
    state.replay.add(state.turns[2], state.turns[3])  # unrelated, should survive

    found, removed = _find_and_remove_matching_turns(state, "forget this", "ok forgot")
    assert found is True
    assert removed == 1
    assert len(state.replay) == 1
    surviving = state.replay.entries()[0]
    assert surviving.pair.user_turn.content == "keep this"


def test_find_and_remove_matching_turns_when_target_absent():
    state = UserState(
        user_id="u",
        turns=[
            Turn(role="user", content="something"),
            Turn(role="assistant", content="response"),
        ],
        replay=ReplayBuffer(4),
    )
    state.replay.add(state.turns[0], state.turns[1])

    found, removed = _find_and_remove_matching_turns(state, "different", "asst")
    assert found is False
    assert removed == 0
    assert len(state.replay) == 1


def test_find_cleans_per_tier_buffers_too():
    """Per-tier replay must also be scrubbed of the target pair."""
    state = UserState(
        user_id="u",
        turns=[
            Turn(role="user", content="x"),
            Turn(role="assistant", content="y"),
        ],
        replay=ReplayBuffer(4),
    )
    state.tier_replays["ephemeral"] = ReplayBuffer(4)
    pair = TurnPair(state.turns[0], state.turns[1])
    state.tier_replays["ephemeral"].restore_entries(
        [ReplayEntry(pair=pair, weight=1.0, pinned=False, seq=0)]
    )

    _, removed = _find_and_remove_matching_turns(state, "x", "y")
    # Replay buffers across BOTH global and ephemeral get scrubbed.
    assert removed == 1
    assert len(state.tier_replays["ephemeral"]) == 0


def test_unlearn_signature_keyword_only_args():
    sig = inspect.signature(unlearn)
    params = sig.parameters
    assert "user_message" in params
    assert "assistant_message" in params
    # Both should be keyword-only.
    assert params["user_message"].kind == inspect.Parameter.KEYWORD_ONLY
    assert params["assistant_message"].kind == inspect.Parameter.KEYWORD_ONLY

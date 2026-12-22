"""Pure-python tests for the JSONL telemetry writer.

No model load — exercises emit() / close() / file format. Verifies that token
events are dropped, complete events carry the right fields, and turn-complete
records embed the user_message + assistant_response when state is supplied.
"""

from __future__ import annotations

import json
from pathlib import Path

from unmind.events import TurnEvent
from unmind.state import ReplayBuffer, Turn, UserState
from unmind.telemetry import JSONLTelemetry


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def test_emit_writes_one_record_per_event(scratch_dir: Path) -> None:
    log = scratch_dir / "events.jsonl"
    tel = JSONLTelemetry(log)
    try:
        tel.emit(TurnEvent(stage="user_load", kind="start"), user_id="u")
        tel.emit(
            TurnEvent(stage="user_load", kind="complete", duration_ms=12.5),
            user_id="u",
        )
    finally:
        tel.close()

    recs = _read_jsonl(log)
    assert len(recs) == 2
    assert recs[0]["stage"] == "user_load"
    assert recs[0]["kind"] == "start"
    assert recs[1]["duration_ms"] == 12.5


def test_emit_skips_token_events(scratch_dir: Path) -> None:
    log = scratch_dir / "events.jsonl"
    tel = JSONLTelemetry(log)
    try:
        for chunk in ["hel", "lo", " ", "world"]:
            tel.emit(
                TurnEvent(stage="generate", kind="token", text=chunk),
                user_id="u",
            )
        tel.emit(
            TurnEvent(stage="generate", kind="complete", tokens=4, surprise=0.5),
            user_id="u",
        )
    finally:
        tel.close()

    recs = _read_jsonl(log)
    assert len(recs) == 1, "token events should be dropped, only generate.complete kept"
    assert recs[0]["stage"] == "generate"
    assert recs[0]["kind"] == "complete"
    assert recs[0]["tokens"] == 4
    assert recs[0]["surprise"] == 0.5


def test_emit_carries_loss_and_tokens(scratch_dir: Path) -> None:
    log = scratch_dir / "events.jsonl"
    tel = JSONLTelemetry(log)
    try:
        tel.emit(
            TurnEvent(
                stage="post_update",
                kind="complete",
                loss=0.937,
                duration_ms=1234.0,
            ),
            user_id="alice",
        )
    finally:
        tel.close()

    recs = _read_jsonl(log)
    assert recs[0]["loss"] == 0.937
    assert recs[0]["duration_ms"] == 1234.0
    assert recs[0]["user_id"] == "alice"


def test_turn_complete_includes_message_pair(scratch_dir: Path) -> None:
    """At turn.complete, the writer should snapshot the just-spoken pair."""
    log = scratch_dir / "events.jsonl"
    state = UserState(
        user_id="u",
        turns=[
            Turn(role="user", content="what is 2+2?"),
            Turn(role="assistant", content="4"),
        ],
        replay=ReplayBuffer(8),
        update_count=5,
        last_loss=0.123,
    )
    tel = JSONLTelemetry(log, include_response_text=True)
    try:
        tel.emit(TurnEvent(stage="turn", kind="complete"), user_id="u", state=state)
    finally:
        tel.close()

    rec = _read_jsonl(log)[0]
    assert rec["user_message"] == "what is 2+2?"
    assert rec["assistant_response"] == "4"
    assert rec["update_count_after"] == 5
    assert rec["last_loss_after"] == 0.123


def test_turn_complete_omits_pair_when_disabled(scratch_dir: Path) -> None:
    log = scratch_dir / "events.jsonl"
    state = UserState(
        user_id="u",
        turns=[Turn(role="user", content="hi"), Turn(role="assistant", content="hello")],
        replay=ReplayBuffer(8),
    )
    tel = JSONLTelemetry(log, include_response_text=False)
    try:
        tel.emit(TurnEvent(stage="turn", kind="complete"), user_id="u", state=state)
    finally:
        tel.close()

    rec = _read_jsonl(log)[0]
    assert "user_message" not in rec
    assert "assistant_response" not in rec


def test_session_id_and_seq(scratch_dir: Path) -> None:
    """session_id must be stable per Telemetry instance; seq must increment."""
    log = scratch_dir / "events.jsonl"
    tel = JSONLTelemetry(log)
    try:
        for _ in range(3):
            tel.emit(TurnEvent(stage="save", kind="complete"), user_id="u")
    finally:
        tel.close()

    recs = _read_jsonl(log)
    session_ids = {r["session_id"] for r in recs}
    assert len(session_ids) == 1, "single session → single session_id"
    seqs = [r["seq"] for r in recs]
    assert seqs == [0, 1, 2]


def test_append_mode_across_sessions(scratch_dir: Path) -> None:
    """Two writers to the same path should produce independent session_ids
    and the file should accumulate (not truncate)."""
    log = scratch_dir / "events.jsonl"

    t1 = JSONLTelemetry(log)
    try:
        t1.emit(TurnEvent(stage="save", kind="complete"), user_id="u")
    finally:
        t1.close()

    t2 = JSONLTelemetry(log)
    try:
        t2.emit(TurnEvent(stage="save", kind="complete"), user_id="u")
    finally:
        t2.close()

    recs = _read_jsonl(log)
    assert len(recs) == 2
    assert recs[0]["session_id"] != recs[1]["session_id"]


def test_close_is_idempotent(scratch_dir: Path) -> None:
    log = scratch_dir / "events.jsonl"
    tel = JSONLTelemetry(log)
    tel.close()
    tel.close()  # must not raise
    # After close, emit() is a no-op (no AttributeError, no crash)
    tel.emit(TurnEvent(stage="save", kind="complete"), user_id="u")
    assert log.read_text() == ""

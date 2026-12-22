"""Per-turn JSONL event-log writer.

Appends one JSON object per TurnEvent (except generate.token, which would
explode log size for negligible analytical value). Each record carries enough
context to rebuild a session's per-turn timing, loss, perplexity, and final
text content offline — useful for benchmark analysis, regression tracking,
and post-hoc replay.

File format: newline-delimited JSON. Append-only. Multiple Runtime sessions
sharing a path will accumulate. Records embed `session_id` and `seq` so a
downstream tool can split them.
"""

from __future__ import annotations

import json
import os
import time
import uuid
from pathlib import Path
from typing import Any, TextIO

from .events import TurnEvent
from .state import UserState


class JSONLTelemetry:
    """Append-only JSONL writer for TurnEvent streams.

    Idempotent close. Safe to instantiate even if the path's parent doesn't
    exist (it's created). One open file handle per Runtime instance — no
    per-turn open/close churn.
    """

    def __init__(self, path: str | Path, *, include_response_text: bool = True) -> None:
        self.path = Path(path).expanduser().resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Held open across many emit() calls — context-manager use would require
        # one open/close per write, which is wasteful for a hot streaming log.
        self._fp: TextIO | None = self.path.open("a", buffering=1, encoding="utf-8")
        self.session_id = uuid.uuid4().hex[:12]
        self.include_response_text = include_response_text
        self._seq = 0

    def emit(
        self,
        ev: TurnEvent,
        *,
        user_id: str,
        state: UserState | None = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        """Write one record for `ev`. Skips generate.token to keep the log lean."""
        if self._fp is None:
            return
        if ev.stage == "generate" and ev.kind == "token":
            return
        rec: dict[str, Any] = {
            "ts": time.time(),
            "session_id": self.session_id,
            "seq": self._seq,
            "user_id": user_id,
            "stage": ev.stage,
            "kind": ev.kind,
        }
        if ev.duration_ms is not None:
            rec["duration_ms"] = ev.duration_ms
        if ev.loss is not None:
            rec["loss"] = ev.loss
        if ev.surprise is not None:
            rec["surprise"] = ev.surprise
        if ev.tokens is not None:
            rec["tokens"] = ev.tokens
        if ev.info:
            rec["info"] = ev.info

        # On turn.complete include the just-completed (user, assistant) pair so
        # downstream tools have the full conversation without re-executing.
        if (
            self.include_response_text
            and ev.stage == "turn"
            and ev.kind == "complete"
            and state is not None
            and len(state.turns) >= 2
            and state.turns[-1].role == "assistant"
            and state.turns[-2].role == "user"
        ):
            rec["user_message"] = state.turns[-2].content
            rec["assistant_response"] = state.turns[-1].content
            rec["update_count_after"] = state.update_count
            rec["last_loss_after"] = state.last_loss

        if extra:
            rec.update(extra)

        self._fp.write(json.dumps(rec, ensure_ascii=False) + "\n")
        self._seq += 1

    def close(self) -> None:
        if self._fp is not None:
            try:
                self._fp.flush()
                os.fsync(self._fp.fileno())
            except OSError:
                pass
            self._fp.close()
            self._fp = None

    def __enter__(self) -> JSONLTelemetry:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

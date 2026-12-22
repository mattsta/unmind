"""Typed events emitted by `Runtime.turn`.

The runtime yields these as an async generator so callers can render progress,
stream tokens, or aggregate timings. Every stage emits at least `start` and
`complete`; `generate` additionally emits `token` events for each decoded chunk.

Stage timeline of a single turn:

    user_load   start → complete            (state + adapter loaded)
    pre_update  start → complete            (only if trigger fires)
    generate    start → token* → complete   (streaming)
    post_update start → complete            (only if trigger fires)
    save        start → complete
    turn        complete                    (terminator)
"""

from dataclasses import dataclass, field
from typing import Any, Literal

Stage = Literal[
    "user_load",
    "pre_update",
    "generate",
    "post_update",
    "save",
    "turn",
    "monitor",
    "hypernet",
]
# `queued` — async post-update was scheduled; not awaited inline.
# `rewrite` — internal prompt-rewrite pass within `generate`; telemetry
# only, never yielded to the caller's async-for loop.
# `alert` — a DriftMonitor health alert emitted after an update (D-tier).
# `aborted` — the turn failed or the caller stopped early. Telemetry only.
Kind = Literal["start", "token", "complete", "queued", "rewrite", "alert", "aborted"]


@dataclass(slots=True)
class TurnEvent:
    """One step of progress within a turn.

    Fields are populated based on stage/kind; consumers should match on
    `(stage, kind)` and read the relevant fields.
    """

    stage: Stage
    kind: Kind
    text: str | None = None
    loss: float | None = None
    surprise: float | None = None
    duration_ms: float | None = None
    tokens: int | None = None
    info: dict[str, Any] = field(default_factory=dict)

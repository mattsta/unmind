"""User state: turns, replay buffer, counters.

Pure data — no model or torch dependencies. This module is the contract for what
gets persisted per user.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from .monitor import DriftAlert
    from .replay_policy import ReplayPolicy

Role = Literal["user", "assistant"]


@dataclass(slots=True)
class Turn:
    role: Role
    content: str
    # False when a reply was cut off by `max_new_tokens`. Training must then not
    # add an end-of-text token, or the model learns to stop mid-sentence.
    complete: bool = True

    def to_message(self) -> dict[str, str]:
        return {"role": self.role, "content": self.content}


@dataclass(slots=True)
class TurnPair:
    user_turn: Turn
    assistant_turn: Turn


@dataclass(slots=True)
class ReplayEntry:
    """One pair plus replay-policy metadata.

    - `weight`: importance signal used by `ImportancePolicy` for retention
      and weighted sampling. Default 1.0 means "treat all entries equally"
      (effectively a no-op for FIFO / reservoir).
    - `pinned`: when True, no policy will evict this entry. Manual curation
      knob for "this turn matters; never forget it."
    - `seq`: monotonic admission counter assigned by the buffer at add-time.
      Used for tie-breaking in `ImportancePolicy` and as a stable identifier
      for pin/unpin operations.
    """

    pair: TurnPair
    weight: float = 1.0
    pinned: bool = False
    seq: int = 0


class ReplayBuffer:
    """Bounded buffer of (user, assistant) pairs sampled into update batches.

    Eviction + sampling behaviour delegates to a `ReplayPolicy`:

      - Default policy is FIFO.
      - Reservoir + Importance policies are opt-in via `cfg.replay.policy`.

    `add(user_turn, assistant_turn, weight=...)` admits a pair. `seq` is
    assigned automatically; `seen` is incremented (used for reservoir).
    `pin(seq)` / `unpin(seq)` operate on the monotonic counter so they're
    stable across reorderings.
    """

    def __init__(
        self,
        size: int,
        policy: ReplayPolicy | None = None,
        *,
        rng: random.Random | None = None,
    ):
        from .replay_policy import FIFOPolicy

        self.size = size
        self._entries: list[ReplayEntry] = []
        self._seen: int = 0  # monotonic count of all admissions across lifetime
        self._next_seq: int = 0
        self._policy: ReplayPolicy = policy if policy is not None else FIFOPolicy()
        self._rng: random.Random = rng if rng is not None else random.Random()

    @property
    def policy(self) -> ReplayPolicy:
        return self._policy

    @property
    def policy_name(self) -> str:
        return self._policy.name

    def set_policy(self, policy: ReplayPolicy) -> None:
        """Hot-swap the policy. Existing entries remain; future admit/sample uses `policy`."""
        self._policy = policy

    def add(
        self,
        user_turn: Turn,
        assistant_turn: Turn,
        *,
        weight: float = 1.0,
        pinned: bool = False,
    ) -> ReplayEntry:
        self._seen += 1
        entry = ReplayEntry(
            pair=TurnPair(user_turn, assistant_turn),
            weight=weight,
            pinned=pinned,
            seq=self._next_seq,
        )
        self._next_seq += 1
        self._policy.admit(
            self._entries,
            entry,
            max_size=self.size,
            seen=self._seen,
            rng=self._rng,
        )
        return entry

    def sample(self, k: int, rng: random.Random | None = None) -> list[TurnPair]:
        """Return up to `k` pairs without replacement, per the active policy.

        Returns a list of
        `TurnPair` (the policy's full `ReplayEntry` objects are flattened).
        Use `sample_entries()` if you need access to weight / pinned / seq.
        """
        return [e.pair for e in self.sample_entries(k, rng=rng)]

    def sample_entries(
        self,
        k: int,
        rng: random.Random | None = None,
    ) -> list[ReplayEntry]:
        return self._policy.sample(self._entries, k, rng=(rng or self._rng))

    def as_list(self) -> list[TurnPair]:
        return [e.pair for e in self._entries]

    def entries(self) -> list[ReplayEntry]:
        """Read-only view of all retained entries (in insertion order)."""
        return list(self._entries)

    def pin(self, seq: int) -> bool:
        """Pin the entry with this `seq`. Returns True if found, False otherwise."""
        for e in self._entries:
            if e.seq == seq:
                e.pinned = True
                return True
        return False

    def unpin(self, seq: int) -> bool:
        for e in self._entries:
            if e.seq == seq:
                e.pinned = False
                return True
        return False

    def pin_recent(self, last_n: int) -> list[int]:
        """Pin the most-recently-added `last_n` entries. Returns their seqs."""
        if last_n <= 0:
            return []
        slice_ = self._entries[-last_n:]
        out = []
        for e in slice_:
            e.pinned = True
            out.append(e.seq)
        return out

    def unpin_all(self) -> int:
        """Clear pin flag on every entry. Returns count of entries unpinned."""
        n = 0
        for e in self._entries:
            if e.pinned:
                e.pinned = False
                n += 1
        return n

    def clear(self) -> None:
        self._entries.clear()
        # Reset both `seen` and `seq`: this is "wipe the buffer" — a full
        # reset, used by graduate / reset_user. Pin/unpin info goes too.
        self._seen = 0
        self._next_seq = 0

    def restore_entries(self, entries: list[ReplayEntry]) -> None:
        """Repopulate from disk WITHOUT going through `policy.admit`.

        Used by `storage.load_state`: persisted entries should land in the
        buffer as-is (preserving order and pin flags) rather than re-running
        eviction logic. Re-numbers `seq` densely 0..N-1 so subsequent in-memory
        `pin(seq)` calls have a clean address space.
        """
        self._entries = []
        for i, e in enumerate(entries):
            self._entries.append(ReplayEntry(pair=e.pair, weight=e.weight, pinned=e.pinned, seq=i))
        self._seen = len(self._entries)
        self._next_seq = self._seen

    def __len__(self) -> int:
        return len(self._entries)


@dataclass(slots=True)
class TurnDiagnostics:
    """Transient facts about the latest turn. In-memory only; never persisted."""

    prompt_text: str = ""  # exact prompt sent to the model (after eviction)
    surprise: float | None = None  # mean nats/token of the generated response
    batch_mix: dict[str, Any] = field(default_factory=dict)  # composition of the last update
    alerts: list[DriftAlert] = field(default_factory=list)
    synth_pairs: list[tuple[str, str]] = field(default_factory=list)  # (query, fact)
    synth_ms: float = 0.0


@dataclass
class UserState:
    user_id: str
    turns: list[Turn] = field(default_factory=list)
    replay: ReplayBuffer = field(default_factory=lambda: ReplayBuffer(32))
    # Per-tier replay buffers. Populated only for tiers configured with
    # `cfg.lora.tiers.<name>.replay = ReplayConfig(...)`. Tiers without a
    # per-tier replay config draw from the global `replay` buffer above —
    # Multi-tier mode without overrides leaves
    # this dict empty.
    tier_replays: dict[str, ReplayBuffer] = field(default_factory=dict)
    update_count: int = 0
    last_loss: float | None = None
    diag: TurnDiagnostics = field(default_factory=TurnDiagnostics)

    def messages(self) -> list[dict[str, str]]:
        return [t.to_message() for t in self.turns]

    def append_turn(self, role: Role, content: str, *, complete: bool = True) -> Turn:
        t = Turn(role=role, content=content, complete=complete)
        self.turns.append(t)
        return t

    def last_pair(self) -> TurnPair | None:
        if len(self.turns) < 2:
            return None
        a, b = self.turns[-2], self.turns[-1]
        if a.role == "user" and b.role == "assistant":
            return TurnPair(a, b)
        return None

    def replay_for(self, tier: str | None) -> ReplayBuffer:
        """Return the buffer that owns post-update entries / sampling for `tier`.

        If `tier` is None, or the tier has no per-tier override configured,
        returns the global `replay` buffer. Otherwise returns the tier's
        private buffer from `tier_replays`. Defining this on UserState keeps
        the routing rule in one place — runtime + storage + CLI all dispatch
        through the same lookup.
        """
        if tier is not None and tier in self.tier_replays:
            return self.tier_replays[tier]
        return self.replay

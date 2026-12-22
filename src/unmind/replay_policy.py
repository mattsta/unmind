"""Replay-buffer eviction + sampling policies.

A `ReplayPolicy` decides:

  - **admit**: when a new entry arrives, keep / drop / replace which existing
    entry, respecting `max_size` and any `pinned` entries.
  - **sample**: when training needs `k` replay entries, pick which ones.

Three first-party policies, all deterministic when handed a seeded `rng`:

  - `FIFOPolicy` (default) — append-and-evict-front skipping
    pinned slots; uniform random sample.
  - `ReservoirPolicy` — uniform sample over the entire stream of admitted
    pairs (Vitter's algorithm-R variant), so long-running sessions don't
    forget early conversational anchors. Skips pinned slots on eviction.
  - `ImportancePolicy` — bias toward high-`weight` entries. Eviction drops
    the lowest-weight non-pinned slot (ties broken by oldest `seq`); sampling
    uses the A-Res weighted-without-replacement algorithm with a temperature
    knob (1.0 = linear; >1 sharpens; <1 flattens toward uniform).

Pinning is orthogonal to the policy: any entry with `pinned=True` is
exempt from eviction by every policy. If the buffer is full and *every*
slot is pinned, new admissions are silently refused (logged), preserving
manual curation.

This module has zero dependencies beyond stdlib + project state types so
it can be reused independently (e.g. per-tier replay buffers).
"""

from __future__ import annotations

import logging
import random
from collections.abc import Callable
from typing import Protocol, runtime_checkable

from .state import ReplayEntry

log = logging.getLogger(__name__)


@runtime_checkable
class ReplayPolicy(Protocol):
    """Eviction + sampling strategy for `ReplayBuffer`."""

    name: str

    def admit(
        self,
        entries: list[ReplayEntry],
        new: ReplayEntry,
        *,
        max_size: int,
        seen: int,
        rng: random.Random,
    ) -> None:
        """Mutate `entries` in-place to admit `new`, respecting `max_size`.

        `seen` is the count of items the buffer has admitted across its full
        lifetime (1-indexed for the current `new`). Reservoir sampling needs
        this to compute the replacement probability `max_size / seen`.
        """

    def sample(
        self,
        entries: list[ReplayEntry],
        k: int,
        *,
        rng: random.Random,
    ) -> list[ReplayEntry]:
        """Return up to `k` entries (without replacement). Empty if `entries` empty."""


class FIFOPolicy:
    """Append-and-evict-front."""

    name = "fifo"

    def admit(
        self,
        entries: list[ReplayEntry],
        new: ReplayEntry,
        *,
        max_size: int,
        seen: int,
        rng: random.Random,
    ) -> None:
        if len(entries) >= max_size:
            evict_idx = _first_unpinned(entries)
            if evict_idx is None:
                # All slots are pinned — refuse rather than violate a pin.
                log.warning(
                    "fifo: refusing new replay entry — all %d slots pinned",
                    max_size,
                )
                return
            entries.pop(evict_idx)
        entries.append(new)

    def sample(
        self,
        entries: list[ReplayEntry],
        k: int,
        *,
        rng: random.Random,
    ) -> list[ReplayEntry]:
        if not entries or k <= 0:
            return []
        return rng.sample(entries, min(k, len(entries)))


class ReservoirPolicy:
    """Algorithm-R: uniform random sample over the full admission stream.

    With `seen` admitted across the buffer's lifetime, every admitted item
    has the same probability `max_size / seen` of being currently retained.
    Crucial property for long sessions: early-conversation context survives
    long after a FIFO buffer would have evicted it.
    """

    name = "reservoir"

    def admit(
        self,
        entries: list[ReplayEntry],
        new: ReplayEntry,
        *,
        max_size: int,
        seen: int,
        rng: random.Random,
    ) -> None:
        if len(entries) < max_size:
            entries.append(new)
            return
        # `seen` includes `new`. Pick j ∈ [0, seen-1]; if j < max_size, replace.
        j = rng.randint(0, seen - 1)
        if j >= max_size:
            return  # skip — `new` doesn't make the cut this round
        if entries[j].pinned:
            # Try to find a non-pinned slot to replace instead; if every slot
            # is pinned, the entry simply doesn't enter (consistent with the
            # FIFO refusal policy above).
            unpinned = [i for i, e in enumerate(entries) if not e.pinned]
            if not unpinned:
                log.warning(
                    "reservoir: refusing new replay entry — all %d slots pinned",
                    max_size,
                )
                return
            j = rng.choice(unpinned)
        entries[j] = new

    def sample(
        self,
        entries: list[ReplayEntry],
        k: int,
        *,
        rng: random.Random,
    ) -> list[ReplayEntry]:
        if not entries or k <= 0:
            return []
        return rng.sample(entries, min(k, len(entries)))


class ImportancePolicy:
    """Weighted retention + weighted sampling using a temperature knob.

    - Eviction drops the lowest-weight non-pinned slot (ties: oldest `seq`).
    - Sampling uses Efraimidis-Spirakis A-Res: for each entry draw
      `u ~ U(0,1)` and key `u^(1/w^temperature)`; take the top-k by key.
      Equivalent to weighted random sample without replacement.

    `temperature=1.0` (default) gives linear weighting. Larger values sharpen
    toward "always pick the highest-weight entries"; smaller (< 1) flatten
    toward uniform. `temperature=0` collapses to uniform sampling.
    """

    name = "importance"

    def __init__(self, temperature: float = 1.0):
        if temperature < 0:
            raise ValueError(f"temperature must be >= 0, got {temperature}")
        self.temperature = temperature

    def admit(
        self,
        entries: list[ReplayEntry],
        new: ReplayEntry,
        *,
        max_size: int,
        seen: int,
        rng: random.Random,
    ) -> None:
        if len(entries) < max_size:
            entries.append(new)
            return
        # Buffer is full — find the lowest-weight non-pinned slot. Ties
        # broken by smallest `seq` (oldest entry).
        worst_idx: int | None = None
        worst_key: tuple[float, int] | None = None
        for i, e in enumerate(entries):
            if e.pinned:
                continue
            key = (e.weight, e.seq)
            if worst_key is None or key < worst_key:
                worst_key = key
                worst_idx = i
        if worst_idx is None or worst_key is None:
            log.warning(
                "importance: refusing new replay entry — all %d slots pinned",
                max_size,
            )
            return
        # Now compare `new` against the worst-existing — if `new` is worse,
        # it's refused (preserves the high-weight cohort).
        if (new.weight, new.seq) < worst_key:
            return
        entries.pop(worst_idx)
        entries.append(new)

    def sample(
        self,
        entries: list[ReplayEntry],
        k: int,
        *,
        rng: random.Random,
    ) -> list[ReplayEntry]:
        if not entries or k <= 0:
            return []
        if self.temperature == 0.0:
            # Degenerate: uniform.
            return rng.sample(entries, min(k, len(entries)))
        eps = 1e-12
        keyed: list[tuple[float, ReplayEntry]] = []
        for e in entries:
            w = max(e.weight, eps) ** self.temperature
            u = rng.random()
            # Guard against u == 0 producing log(0). rng.random() returns
            # [0.0, 1.0); the ~probability of exact 0 is negligible but cheap to clamp.
            u = max(u, eps)
            keyed.append((u ** (1.0 / w), e))
        keyed.sort(key=lambda t: t[0], reverse=True)
        return [e for _, e in keyed[: min(k, len(entries))]]


class RecencyPolicy:
    """Evict the OLDEST non-pinned entry; sample the most-recent `k`.

    A deterministic recency bias: unlike FIFO (which also evicts oldest but
    samples uniformly), this draws the freshest entries for replay, so the
    rehearsal mix tracks the recent conversation rather than the whole buffer.
    Useful when the most recent turns are the most relevant to keep anchored.
    """

    name = "recency"

    def admit(
        self,
        entries: list[ReplayEntry],
        new: ReplayEntry,
        *,
        max_size: int,
        seen: int,
        rng: random.Random,
    ) -> None:
        if len(entries) >= max_size:
            evict_idx = _first_unpinned(entries)
            if evict_idx is None:
                log.warning(
                    "recency: refusing new replay entry — all %d slots pinned",
                    max_size,
                )
                return
            entries.pop(evict_idx)
        entries.append(new)

    def sample(
        self,
        entries: list[ReplayEntry],
        k: int,
        *,
        rng: random.Random,
    ) -> list[ReplayEntry]:
        if not entries or k <= 0:
            return []
        return entries[-min(k, len(entries)) :]


def _first_unpinned(entries: list[ReplayEntry]) -> int | None:
    for i, e in enumerate(entries):
        if not e.pinned:
            return i
    return None


class PolicyRegistry:
    """Plugin point for replay policies (self-managing extension seam).

    A new eviction/sampling strategy is added by calling
    `REPLAY_POLICIES.register("my_policy", MyPolicyFactory)` at import time —
    no edits to a dispatcher, the runtime, or a closed config `Literal`. The
    registry is the single source of truth for both construction (`create`)
    and config validation (`names`), and self-documents what's available.

    A factory is any callable accepting `**kwargs` (currently
    `importance_temperature`) and returning a `ReplayPolicy`. Factories ignore
    kwargs they don't need.
    """

    def __init__(self) -> None:
        self._factories: dict[str, Callable[..., ReplayPolicy]] = {}

    def register(self, name: str, factory: Callable[..., ReplayPolicy]) -> None:
        self._factories[name] = factory

    def create(self, name: str, **kwargs) -> ReplayPolicy:
        factory = self._factories.get(name)
        if factory is None:
            raise ValueError(f"unknown replay policy {name!r}; registered: {self.names()}")
        return factory(**kwargs)

    def names(self) -> list[str]:
        return sorted(self._factories)

    def __contains__(self, name: str) -> bool:
        return name in self._factories


# Module-level registry, pre-loaded with the first-party policies. Import-time
# registration means `import unmind.replay_policy` is enough to make a policy
# discoverable; third parties register their own before constructing a Runtime.
REPLAY_POLICIES = PolicyRegistry()
REPLAY_POLICIES.register("fifo", lambda **_: FIFOPolicy())
REPLAY_POLICIES.register("reservoir", lambda **_: ReservoirPolicy())
REPLAY_POLICIES.register(
    "importance",
    lambda *, importance_temperature=1.0, **_: ImportancePolicy(temperature=importance_temperature),
)
REPLAY_POLICIES.register("recency", lambda **_: RecencyPolicy())


def make_policy(name: str, *, importance_temperature: float = 1.0) -> ReplayPolicy:
    """Build a policy by name via `REPLAY_POLICIES` — used by storage/Runtime
    when reading `cfg.replay.policy`.

    `importance_temperature` only affects `ImportancePolicy`; other factories
    ignore it. Delegates to the registry so a newly-registered policy is
    constructible here with no edit to this function.
    """
    return REPLAY_POLICIES.create(name, importance_temperature=importance_temperature)

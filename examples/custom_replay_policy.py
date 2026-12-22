"""Custom replay policy via the PolicyRegistry plugin point (D3).

Run from the project root with:

    uv run python examples/custom_replay_policy.py

No model required — this demonstrates the *seam*: you register a policy with
`REPLAY_POLICIES.register(...)` and it is immediately (a) constructible by
`make_policy`, (b) valid for `cfg.replay.policy` (the field validator reads the
registry), and (c) usable by `ReplayBuffer` — with no edit to any dispatcher or
config `Literal`.

Here we add a "keep-longest" policy that retains the entries with the longest
assistant responses (a toy heuristic) and shows it driving a buffer.
"""

from __future__ import annotations

import random

from unmind import REPLAY_POLICIES, ReplayConfig, make_policy
from unmind.state import ReplayBuffer, ReplayEntry, Turn

# ---- 1. Define a policy (just needs name + admit + sample) ----


class KeepLongestPolicy:
    """Evict the entry whose assistant response is SHORTEST (non-pinned);
    sample uniformly. A toy 'keep the meatiest turns' heuristic."""

    name = "keep_longest"

    def admit(self, entries, new, *, max_size, seen, rng):
        if len(entries) < max_size:
            entries.append(new)
            return
        candidates = [
            (len(e.pair.assistant_turn.content), i) for i, e in enumerate(entries) if not e.pinned
        ]
        if not candidates:
            return  # all pinned — refuse
        _, shortest_idx = min(candidates)
        # Only displace if `new` is longer than the shortest kept entry.
        if len(new.pair.assistant_turn.content) <= min(c[0] for c in candidates):
            return
        entries.pop(shortest_idx)
        entries.append(new)

    def sample(self, entries, k, *, rng):
        if not entries or k <= 0:
            return []
        return rng.sample(entries, min(k, len(entries)))


# ---- 2. Register it (one line — no dispatcher edit) ----

REPLAY_POLICIES.register("keep_longest", lambda **_: KeepLongestPolicy())


def _entry(seq: int, response: str) -> ReplayEntry:
    from unmind.state import TurnPair

    return ReplayEntry(
        pair=TurnPair(Turn("user", f"q{seq}"), Turn("assistant", response)),
        seq=seq,
    )


def main() -> None:
    print("registered policies:", REPLAY_POLICIES.names())

    # (a) constructible by make_policy / the registry:
    policy = make_policy("keep_longest")
    print("make_policy('keep_longest') ->", type(policy).__name__)

    # (b) valid for cfg.replay.policy — the field validator reads the registry:
    cfg = ReplayConfig(policy="keep_longest", buffer_size=3)
    print(f"ReplayConfig validated OK (policy={cfg.policy!r}, buffer_size={cfg.buffer_size})")

    # (c) usable by a ReplayBuffer:
    buf = ReplayBuffer(3, policy=policy, rng=random.Random(0))
    responses = [
        "short",
        "a much longer answer here",
        "mid length",
        "x",
        "the longest answer of them all",
    ]
    for i, r in enumerate(responses):
        buf.add(Turn("user", f"q{i}"), Turn("assistant", r))
    kept = sorted((len(e.pair.assistant_turn.content) for e in buf.entries()), reverse=True)
    print(f"buffer kept the {len(buf)} longest responses (lengths): {kept}")
    print(
        "\nThe registry is the single source of truth for construction AND "
        "config validation — adding a policy never touches the runtime."
    )


if __name__ == "__main__":
    main()

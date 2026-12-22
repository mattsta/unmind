"""Counterfactual unlearning — undo a turn's effect.

The forward TTT loop adapts the adapter to the user. When a specific
turn's content needs to be **forgotten** (privacy request, accidentally
trained-on hallucination, retracted preference), we run the inverse: a
small number of gradient-ASCENT steps on the target pair's loss, paired
with rehearsal-descent on the rest of the replay buffer to preserve
unrelated capability.

Algorithm (per `unlearn`):

  1. Locate the target pair in `state.turns` by exact content match. If
     found, also remove every matching entry from the replay buffer so
     subsequent rehearsal can't undo our ascent.
  2. Build an SFT batch from the (prompt, response) pair.
  3. Run `n_ascent_steps` of gradient ascent on it. Each step uses the
     existing optimizer with negated-loss backward — `step_ascent`.
  4. (Optional) Run `n_rehearsal_steps` of gradient DESCENT on a sample
     from the cleaned replay buffer to compensate for collateral drift.
  5. Persist via the runtime's normal save path (caller's choice).

Returns a `UnlearnResult` with target loss before/after, rehearsal loss
before/after (when applicable), and the actual content that was undone.

SOLID notes — this module mirrors `consolidation.py`:

  - Free function `unlearn(rt, user_id, ...)` taking the Runtime; no
    subclassing, no wrapper class. Trivially testable in isolation.
  - No I/O beyond what the runtime already does. Persistence is the
    caller's responsibility (Runtime.unlearn wraps + persists).
  - Pure dataclass results — JSON-friendly, no torch / peft handles.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from .losses import build_sft_batch, render_pair_for_sft
from .train_step import step, step_ascent

if TYPE_CHECKING:
    from .runtime import Runtime
    from .state import UserState


@dataclass
class UnlearnConfig:
    """Knobs for one unlearn run.

    Defaults aim for "noticeable forgetting without nuking general
    capability":
      - 4 ascent steps is small enough to control with grad_clip yet
        large enough to push target loss visibly.
      - 4 rehearsal steps mixes the surviving replay buffer at descent
        to restore unrelated content.
      - `max_target_loss` is an early-stop: once target loss exceeds it,
        ascent stops (avoids NaN runaway in extreme cases).
    """

    n_ascent_steps: int = 4
    n_rehearsal_steps: int = 4
    rehearsal_n_samples: int = 8
    max_target_loss: float | None = 8.0  # nats — well past "uncertain"
    # Safety: when the target pair is found in NEITHER turn history NOR any
    # replay buffer, unlearn short-circuits without mutating weights (a typo
    # or stale string must not silently degrade a healthy adapter). Set
    # force=True to ascend anyway on an unmatched pair (rare; testing only).
    force: bool = False


@dataclass
class UnlearnResult:
    user_id: str
    found: bool  # whether the target pair was located in state.turns
    target_loss_before: float | None
    target_loss_after: float | None
    rehearsal_loss_before: float | None
    rehearsal_loss_after: float | None
    ascent_steps_taken: int
    rehearsal_steps_taken: int
    target_user_message: str
    target_assistant_message: str
    replay_entries_removed: int
    duration_ms: float

    def summary(self) -> dict[str, Any]:
        return {
            "user_id": self.user_id,
            "found": self.found,
            "target_loss_before": self.target_loss_before,
            "target_loss_after": self.target_loss_after,
            "delta_target_loss": (
                self.target_loss_after - self.target_loss_before
                if self.target_loss_before is not None and self.target_loss_after is not None
                else None
            ),
            "rehearsal_loss_before": self.rehearsal_loss_before,
            "rehearsal_loss_after": self.rehearsal_loss_after,
            "ascent_steps_taken": self.ascent_steps_taken,
            "rehearsal_steps_taken": self.rehearsal_steps_taken,
            "replay_entries_removed": self.replay_entries_removed,
            "duration_ms": self.duration_ms,
        }


def _find_and_remove_matching_turns(
    state: UserState,
    user_message: str,
    assistant_message: str,
) -> tuple[bool, int]:
    """Locate the target (user, assistant) pair in state.turns; clean replay.

    Returns `(found_in_turns, replay_entries_removed)`. Removes ALL replay
    entries matching the target pair so a rehearsal pass can't undo our
    ascent. We don't mutate `state.turns` — keeping the conversation
    history intact preserves auditability ("here's what was unlearned").
    """
    found_turns = False
    for i in range(len(state.turns) - 1):
        if (
            state.turns[i].role == "user"
            and state.turns[i].content == user_message
            and state.turns[i + 1].role == "assistant"
            and state.turns[i + 1].content == assistant_message
        ):
            found_turns = True
            break

    # Remove all matching entries from every buffer (global + per-tier).
    removed = 0
    for buf in [state.replay, *state.tier_replays.values()]:
        kept = [
            e
            for e in buf.entries()
            if not (
                e.pair.user_turn.content == user_message
                and e.pair.assistant_turn.content == assistant_message
            )
        ]
        if len(kept) < len(buf):
            removed += len(buf) - len(kept)
            buf.restore_entries(kept)

    return found_turns, removed


def unlearn(
    rt: Runtime,
    user_id: str,
    *,
    user_message: str,
    assistant_message: str,
    target_tier: str | None = None,
    config: UnlearnConfig | None = None,
) -> UnlearnResult:
    """Counterfactually unlearn a specific (user_message, assistant_message) pair.

    Steps:
      1. Locate the pair in `state.turns` (auditable — turn history is
         preserved). Remove it from every replay buffer to prevent
         rehearsal from undoing the ascent.
      2. Run `n_ascent_steps` gradient-ASCENT updates on the pair.
      3. Run `n_rehearsal_steps` gradient-descent updates on a sample
         from the now-cleaned replay buffer to restore unrelated content.
      4. Persist via the runtime's normal save path (caller-supplied).

    `target_tier` (multi-tier mode only): which tier's adapter the
    ascent / rehearsal write to. Defaults to `cfg.lora.primary_tier`
    when None.

    Returns a `UnlearnResult` with loss diagnostics.
    """
    cfg = config or UnlearnConfig()
    rt.load_user(user_id)
    state = rt.state
    assert state is not None

    found_in_turns, replay_removed = _find_and_remove_matching_turns(
        state, user_message, assistant_message
    )

    # Safety short-circuit: if the pair matched nothing — not in
    # turn history and not in any replay buffer — ascending would degrade the
    # adapter on a pair it was never trained on (e.g. a typo). Refuse unless
    # explicitly forced. No weights are touched, so the caller's save is a
    # no-op on weights.
    if not found_in_turns and replay_removed == 0 and not cfg.force:
        return UnlearnResult(
            user_id=user_id,
            found=False,
            target_loss_before=None,
            target_loss_after=None,
            rehearsal_loss_before=None,
            rehearsal_loss_after=None,
            ascent_steps_taken=0,
            rehearsal_steps_taken=0,
            target_user_message=user_message,
            target_assistant_message=assistant_message,
            replay_entries_removed=0,
            duration_ms=0.0,
        )

    # Build the target SFT batch.
    history = [{"role": "user", "content": user_message}]
    # Target exactly what was trained: a cut-off reply was trained without EOS.
    complete = not any(t.content == assistant_message and not t.complete for t in state.turns)
    target_batch = build_sft_batch(
        rt.tokenizer,
        [render_pair_for_sft(rt.tokenizer, history, assistant_message, complete=complete)],
        max_length=rt.cfg.model.max_seq_length,
        device=rt.model.device,
    )

    # Pick the optimizer + train cfg per tier (multi-tier-aware).
    tier = rt.resolve_tier(target_tier)
    optimizer = rt.activate_for_training(tier)
    train_cfg = rt.train_config_for(tier)

    rt.backend.for_training()

    t0 = time.perf_counter()

    # Gradient-ASCENT on the target pair. n_ascent_steps<=0 takes ZERO steps
    #: the first step is no longer an unconditional "diagnostic"
    # mutation, so a 0-step request leaves weights untouched.
    target_loss_before: float | None = None
    target_loss_after: float | None = None
    ascent_steps = 0
    while ascent_steps < cfg.n_ascent_steps:
        # Early-stop if target loss exceeds threshold.
        if (
            cfg.max_target_loss is not None
            and target_loss_after is not None
            and target_loss_after >= cfg.max_target_loss
        ):
            break
        loss = step_ascent(rt.model, optimizer, target_batch, train_cfg.grad_clip)
        if target_loss_before is None:
            target_loss_before = loss
        target_loss_after = loss
        ascent_steps += 1

    # Rehearsal: descent on the cleaned replay buffer to restore capability.
    rehearsal_loss_before = None
    rehearsal_loss_after = None
    rehearsal_steps_taken = 0
    if cfg.n_rehearsal_steps > 0 and cfg.rehearsal_n_samples > 0:
        replay_buf = state.replay_for(tier)
        n = min(cfg.rehearsal_n_samples, len(replay_buf))
        if n > 0:
            sampled = replay_buf.sample(n)
            pairs = []
            for tp in sampled:
                history = [{"role": "user", "content": tp.user_turn.content}]
                p, r = render_pair_for_sft(
                    rt.tokenizer,
                    history,
                    tp.assistant_turn.content,
                    complete=tp.assistant_turn.complete,
                )
                pairs.append((p, r))
            rehearsal_batch = build_sft_batch(
                rt.tokenizer,
                pairs,
                max_length=rt.cfg.model.max_seq_length,
                device=rt.model.device,
            )
            for i in range(cfg.n_rehearsal_steps):
                loss = step(rt.model, optimizer, rehearsal_batch, train_cfg.grad_clip)
                if i == 0:
                    rehearsal_loss_before = loss
                rehearsal_loss_after = loss
                rehearsal_steps_taken += 1

    rt.activate_all()

    return UnlearnResult(
        user_id=user_id,
        found=found_in_turns,
        target_loss_before=target_loss_before,
        target_loss_after=target_loss_after,
        rehearsal_loss_before=rehearsal_loss_before,
        rehearsal_loss_after=rehearsal_loss_after,
        ascent_steps_taken=ascent_steps,
        rehearsal_steps_taken=rehearsal_steps_taken,
        target_user_message=user_message,
        target_assistant_message=assistant_message,
        replay_entries_removed=replay_removed,
        duration_ms=(time.perf_counter() - t0) * 1000,
    )

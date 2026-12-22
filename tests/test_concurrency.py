"""Cross-user async-safety harness (proves the Runtime-wide model lock).

This is the reusable verification for the global model lock: with
`cfg.train.async_post_update=True`, a background post-update for user A holds
the single `Runtime._model_lock` through to its save, so a concurrently-issued
turn for user B cannot swap the active adapter / state out from under A. Without
the lock, A's update could land in B's directory (lost update + cross-tenant
contamination).

We interleave turns for two users on ONE Runtime via `asyncio.gather`, then
reload each user's state from disk and assert no contamination: each user's
persisted turns are exactly the messages they sent, and each `update_count`
matches their own turn count.

Smoke-marked (loads SmolLM2-135M). Run with `uv run pytest tests/test_concurrency.py`.
"""

from __future__ import annotations

import asyncio

import pytest

from unmind.config import ModelConfig, StorageConfig, TrainStepConfig, UnmindConfig
from unmind.runtime import Runtime

pytestmark = pytest.mark.smoke

SMOKE_MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"


async def _drive(rt: Runtime, user: str, messages: list[str]) -> None:
    """Run `messages` as sequential turns for `user`, draining each fully."""
    for msg in messages:
        async for _ in rt.turn(user, msg):
            pass


async def test_interleaved_users_do_not_contaminate(scratch_dir):
    """Two users, async post-update on, turns interleaved via gather. The
    global model lock must serialize all model access so neither user's
    updates leak into the other's on-disk state."""
    state_root = scratch_dir / "state"
    cfg = UnmindConfig(
        model=ModelConfig(name=SMOKE_MODEL, load_in_4bit=False, max_seq_length=512),
        train=TrainStepConfig(
            optimizer="adamw",
            max_steps_per_update=1,
            async_post_update=True,  # the dangerous mode
        ),
        storage=StorageConfig(root=str(state_root)),
    )
    cfg.generate.max_new_tokens = 8
    cfg.generate.do_sample = False

    alice_msgs = ["alice fact one", "alice fact two", "alice fact three"]
    bob_msgs = ["bob fact one", "bob fact two", "bob fact three"]

    rt = Runtime(cfg)
    try:
        # Interleave both users' turn streams concurrently on the one Runtime.
        await asyncio.gather(
            _drive(rt, "alice", alice_msgs),
            _drive(rt, "bob", bob_msgs),
        )
        await rt.aclose()
    finally:
        rt.close()

    # Reload each user from a fresh Runtime — verify clean separation on disk.
    verifier = Runtime(
        UnmindConfig(
            model=ModelConfig(name=SMOKE_MODEL, load_in_4bit=False, max_seq_length=512),
            storage=StorageConfig(root=str(state_root)),
            train=TrainStepConfig(optimizer="adamw"),
        )
    )
    try:
        a = verifier.load_user("alice")
        a_user_turns = [t.content for t in a.turns if t.role == "user"]
        assert a_user_turns == alice_msgs, f"alice contaminated: {a_user_turns}"
        assert a.update_count == len(alice_msgs), a.update_count
        # No bob content anywhere in alice's state.
        assert not any("bob" in t.content for t in a.turns), "bob content leaked into alice"

        b = verifier.load_user("bob")
        b_user_turns = [t.content for t in b.turns if t.role == "user"]
        assert b_user_turns == bob_msgs, f"bob contaminated: {b_user_turns}"
        assert b.update_count == len(bob_msgs), b.update_count
        assert not any("alice" in t.content for t in b.turns), "alice content leaked into bob"
    finally:
        verifier.close()


async def test_sync_mutation_guarded_against_pending_post(scratch_dir):
    """A destructive sync mutation (reset_user) must refuse while a background
    post-update is still in flight, rather than corrupting it."""
    state_root = scratch_dir / "state"
    cfg = UnmindConfig(
        model=ModelConfig(name=SMOKE_MODEL, load_in_4bit=False, max_seq_length=512),
        train=TrainStepConfig(optimizer="adamw", max_steps_per_update=1, async_post_update=True),
        storage=StorageConfig(root=str(state_root)),
    )
    cfg.generate.max_new_tokens = 8
    cfg.generate.do_sample = False

    rt = Runtime(cfg)
    try:
        # Fire a turn but DON'T await the background post-update.
        async for _ in rt.turn("u", "remember this"):
            pass
        if rt._pending_post_task is not None and not rt._pending_post_task.done():
            with pytest.raises(RuntimeError, match="background post-update"):
                rt.reset_user("u")
        # After draining, the mutation is allowed.
        await rt.aclose()
        rt2 = Runtime(cfg)
        try:
            rt2.reset_user("u")  # no pending task → allowed
        finally:
            rt2.close()
    finally:
        rt.close()

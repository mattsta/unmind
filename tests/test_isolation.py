"""Regression tests for user isolation and interrupted turns (loads SmolLM2-135M)."""

from __future__ import annotations

import pytest
import torch

from unmind.config import (
    LoRAConfig,
    LoRATierConfig,
    ModelConfig,
    StorageConfig,
    TrainStepConfig,
    UnmindConfig,
)
from unmind.runtime import Runtime

pytestmark = pytest.mark.smoke

MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"


def _cfg(scratch_dir, **over) -> UnmindConfig:
    cfg = UnmindConfig(
        model=ModelConfig(name=MODEL, load_in_4bit=False, max_seq_length=512),
        train=over.pop("train", TrainStepConfig(optimizer="adamw", max_steps_per_update=1)),
        storage=StorageConfig(root=str(scratch_dir / "state")),
        **over,
    )
    cfg.generate.max_new_tokens = 8
    cfg.generate.do_sample = False
    return cfg


def _tensors(rt: Runtime, *parts: str) -> list[torch.Tensor]:
    return [
        p.detach().float().cpu().clone()
        for n, p in rt.model.named_parameters()
        if all(s in n for s in parts)
    ]


async def test_new_user_never_inherits_another_users_tier(scratch_dir):
    cfg = _cfg(
        scratch_dir,
        lora=LoRAConfig(
            tiers={"default": LoRATierConfig(r=16), "warm": LoRATierConfig(r=8)},
            primary_tier="default",
        ),
    )
    rt = Runtime(cfg)
    try:
        initial = _tensors(rt, ".warm.")
        await rt.collect("alice", "my secret is 7341", target_tier="warm")
        assert any(t.any() for t in _tensors(rt, ".warm.", "lora_B")), "alice did not train"
        rt.load_user("bob")
        for now, start in zip(_tensors(rt, ".warm."), initial, strict=True):
            assert torch.equal(now, start), "bob got alice's warm-tier weights"
    finally:
        rt.close()


async def test_disconnect_mid_response_is_clean(scratch_dir):
    cfg = _cfg(scratch_dir)
    cfg.generate.max_new_tokens = 200
    rt = Runtime(cfg)
    try:
        events = rt.turn("u", "Tell me a long story.")
        async for ev in events:
            if ev.kind == "token":
                break
        await events.aclose()
        assert rt.load_user("u").turns == []  # no message without a reply
        rt.cfg.generate.max_new_tokens = 8
        assert await rt.collect("u", "Say hi.")
    finally:
        rt.close()


async def test_failed_generation_raises_and_keeps_history_clean(scratch_dir, monkeypatch):
    rt = Runtime(_cfg(scratch_dir))
    try:

        def boom(**_):
            raise RuntimeError("out of memory")

        with monkeypatch.context() as m:
            m.setattr(rt.model, "generate", boom)
            with pytest.raises(RuntimeError, match="out of memory"):
                await rt.collect("u", "hello")
        assert rt.load_user("u").turns == []
        assert await rt.collect("u", "hello")
    finally:
        rt.close()


def test_turn_sync_does_not_lose_the_async_update(scratch_dir):
    cfg = _cfg(
        scratch_dir,
        train=TrainStepConfig(optimizer="adamw", max_steps_per_update=1, async_post_update=True),
    )
    rt = Runtime(cfg)
    try:
        rt.turn_sync("u", "remember this")
    finally:
        rt.close()
    reopened = Runtime(cfg)
    try:
        assert reopened.load_user("u").update_count == 1
    finally:
        reopened.close()


def test_adapter_init_follows_random_state(scratch_dir):
    def init(seed: int) -> list[torch.Tensor]:
        rt = Runtime(_cfg(scratch_dir, lora=LoRAConfig(random_state=seed)))
        try:
            return _tensors(rt, "lora_A")
        finally:
            rt.close()

    first, again, other = init(1), init(1), init(2)
    assert all(torch.equal(a, b) for a, b in zip(first, again, strict=True))
    assert not all(torch.equal(a, b) for a, b in zip(first, other, strict=True))


async def test_graduated_base_serves_only_its_owner(scratch_dir):
    cfg = _cfg(scratch_dir)
    rt = Runtime(cfg)
    try:
        await rt.collect("alice", "my secret is 7341")
        rt.graduate("alice")
        with pytest.raises(RuntimeError, match="graduated base"):
            rt.load_user("bob")
        rt.reset_user("alice")
        with pytest.raises(RuntimeError, match="Restart"):
            rt.load_user("alice")
    finally:
        rt.close()


async def test_truncated_replies_are_marked_and_empty_ones_not_trained(scratch_dir, monkeypatch):
    rt = Runtime(_cfg(scratch_dir))
    try:
        rt.cfg.generate.max_new_tokens = 3
        await rt.collect("u", "Explain photosynthesis in detail.")
        assert rt.state.turns[-1].complete is False
        rt.cfg.generate.max_new_tokens = 200
        await rt.collect("u", "Reply with just the word yes.")
        assert rt.state.turns[-1].complete is True

        updates, entries = rt.state.update_count, len(rt.state.replay)
        monkeypatch.setattr("unmind.generation.StreamingGeneration.response", "")
        await rt.collect("u", "Say something.")
        assert (rt.state.update_count, len(rt.state.replay)) == (updates, entries)
    finally:
        rt.close()

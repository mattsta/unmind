"""Regression tests for data-safety and correctness bugs (no model load)."""

from __future__ import annotations

import asyncio
import math
import os
import pickle
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from unmind import storage
from unmind.config import ReplayConfig, TrainStepConfig
from unmind.generation import StreamingGeneration, mean_surprise
from unmind.losses import TrainBatch, build_ntp_batch, build_sft_batch, render_pair_for_sft
from unmind.prompt_window import fit_prompt
from unmind.train_step import make_optimizer, update
from unmind.workers import run_to_completion

# ---------- names that become paths ----------


@pytest.mark.parametrize(
    "bad", ["", ".", "..", "../x", "a/b", "a\\b", "/abs", ".hidden", "a\0b", "a\n", "x" * 129]
)
def test_unsafe_names_rejected_everywhere(tmp_path, bad):
    for build in (
        lambda: storage.user_dir(tmp_path, bad),
        lambda: storage.snapshot_dir(tmp_path, "u", bad),
        lambda: storage.tier_adapter_path(tmp_path, "u", bad),
        lambda: storage.tier_replay_path(tmp_path, "u", bad),
    ):
        with pytest.raises(ValueError, match="invalid"):
            build()


@pytest.mark.parametrize("good", ["alice", "a.b-c_d", "user@example.com", "_x", "7"])
def test_ordinary_names_accepted(tmp_path, good):
    assert storage.user_dir(tmp_path, good) == tmp_path / good


# ---------- adapter files ----------


class _FakePeft:
    def __init__(self, payload: bytes, fail: bool = False, nest: str | None = None):
        self.payload, self.fail, self.nest = payload, fail, nest

    def save_pretrained(self, path, selected_adapters=None):
        out = Path(path) / self.nest if self.nest else Path(path)
        out.mkdir(parents=True, exist_ok=True)
        (out / "adapter_model.safetensors").write_bytes(self.payload)
        if self.fail:
            raise OSError("disk full")
        (out / "adapter_config.json").write_text("{}")


def test_failed_save_keeps_previous_adapter(tmp_path):
    target = tmp_path / "adapter"
    storage.write_adapter_dir(target, _FakePeft(b"good"))
    with pytest.raises(OSError, match="disk full"):
        storage.write_adapter_dir(target, _FakePeft(b"trunc", fail=True))
    assert (target / "adapter_model.safetensors").read_bytes() == b"good"
    assert [p.name for p in tmp_path.iterdir()] == ["adapter"]  # no staging leftovers


def test_nested_save_is_flattened_and_keeps_siblings(tmp_path):
    target = tmp_path / "warm"
    target.mkdir()
    (target / "optimizer_state.pt").write_bytes(b"adam")
    storage.write_adapter_dir(target, _FakePeft(b"w", nest="warm"), adapter_name="warm")
    assert sorted(p.name for p in target.iterdir()) == [
        "adapter_config.json",
        "adapter_model.safetensors",
        "optimizer_state.pt",
    ]


class _Exploit:
    def __reduce__(self):
        return (os.mkdir, ("PWNED",))


def test_pickled_adapter_cannot_execute_code(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    torch.save({"w": _Exploit()}, tmp_path / "adapter_model.bin")
    with pytest.raises(pickle.UnpicklingError):
        storage.load_adapter_weights(tmp_path)
    assert not (tmp_path / "PWNED").exists()


def test_list_snapshots_includes_tiered(tmp_path):
    for sub in ("one/adapter", "two/adapters/warm", "two/adapters/cold"):
        d = tmp_path / "u" / "snapshots" / sub
        d.mkdir(parents=True)
        (d / "adapter_config.json").write_text("{}")
    found = {s["name"]: s for s in storage.list_snapshots(tmp_path, "u")}
    assert found["one"]["layout"] == "legacy"
    assert found["two"]["tiers"] == ["cold", "warm"]


# ---------- training ----------


class _Tiny(torch.nn.Module):
    def __init__(self, poison: float | None = None):
        super().__init__()
        self.w = torch.nn.Parameter(torch.ones(2))
        self.poison = poison

    def forward(self, input_ids, attention_mask, labels):
        loss = (self.w**2).sum()
        return SimpleNamespace(loss=loss * self.poison if self.poison is not None else loss)


@pytest.mark.parametrize("poison", [math.nan, math.inf])
def test_non_finite_step_leaves_weights_untouched(poison):
    model = _Tiny(poison)
    cfg = TrainStepConfig(optimizer="adamw", max_steps_per_update=3)
    losses = update(model, make_optimizer(model, cfg), TrainBatch(None, None, None), cfg)
    assert len(losses) == 1 and not math.isfinite(losses[0])
    assert torch.equal(model.w.detach(), torch.ones(2))


@pytest.mark.parametrize("grad_clip", [0.0, 1.0])
def test_finite_step_trains(grad_clip):
    model = _Tiny()
    cfg = TrainStepConfig(
        optimizer="adamw", max_steps_per_update=3, learning_rate=0.1, grad_clip=grad_clip
    )
    losses = update(model, make_optimizer(model, cfg), TrainBatch(None, None, None), cfg)
    assert losses == sorted(losses, reverse=True) and losses[0] > losses[-1]


class _CharTokenizer:
    """One token per character; chat template is `<role>content` per message."""

    pad_token_id = 0
    eos_token_id = 1
    eos_token = "\x01"

    def __call__(self, text, **_):
        return {"input_ids": [ord(c) for c in text]}

    def apply_chat_template(self, messages, **_):
        return "".join(f"<{m['role'][0]}>{m['content']}" for m in messages)


def test_sft_masks_prompt_and_trains_response():
    b = build_sft_batch(_CharTokenizer(), [("ask", "yes\x01"), ("q", "no\x01")], 99, "cpu")
    assert b.labels[0].tolist() == [-100] * 3 + [ord(c) for c in "yes\x01"]
    assert b.labels[1].tolist() == [-100, ord("n"), ord("o"), 1, -100, -100, -100]
    assert b.attention_mask[1].tolist() == [1, 1, 1, 1, 0, 0, 0]


def test_only_finished_replies_are_trained_to_end():
    """Ending a cut-off reply with EOS teaches the model to stop mid-sentence."""
    tok, history = _CharTokenizer(), [{"role": "user", "content": "hi"}]
    assert render_pair_for_sft(tok, history, "done") == ("<u>hi", "done\x01")
    assert render_pair_for_sft(tok, history, "cut o", complete=False) == ("<u>hi", "cut o")


def test_truncation_flag_survives_save_and_load(tmp_path):
    state = storage.load_state(tmp_path, "u", ReplayConfig())
    user = state.append_turn("user", "q")
    reply = state.append_turn("assistant", "cut o", complete=False)
    state.replay.add(user, reply)
    storage.save_state(tmp_path, state)
    back = storage.load_state(tmp_path, "u", ReplayConfig())
    assert [t.complete for t in back.turns] == [True, False]
    assert back.replay.as_list()[0].assistant_turn.complete is False


@pytest.mark.parametrize("build", ["sft", "ntp"])
def test_truncation_keeps_the_newest_tokens(build):
    tok = _CharTokenizer()
    if build == "sft":
        b = build_sft_batch(tok, [("old old old ", "fact\x01")], 5, "cpu")
    else:
        b = build_ntp_batch(tok, ["old old old fact\x01"], 5, "cpu")
    assert "".join(map(chr, b.input_ids[0].tolist())) == "fact\x01"


# ---------- prompt window ----------


@pytest.mark.parametrize("fast", [True, False])
def test_fit_prompt_evicts_oldest_keeps_system_and_last(fast):
    msgs = [{"role": "system", "content": "S"}] + [
        {"role": "user", "content": f"turn{i}"} for i in range(5)
    ]
    out = fit_prompt(_CharTokenizer(), msgs, budget=20, fast=fast)
    assert out.text == "<s>S<u>turn3<u>turn4" and out.tokens == 20 and out.evicted_turns == 3
    # A last turn that alone exceeds the budget is kept, not dropped.
    assert fit_prompt(_CharTokenizer(), msgs, budget=1, fast=fast).text == "<s>S<u>turn4"


# ---------- worker threads ----------


async def test_cancellation_waits_for_the_worker():
    started, finished = threading.Event(), threading.Event()

    def work():
        started.set()
        time.sleep(0.2)
        finished.set()

    task = asyncio.create_task(run_to_completion(work))
    await asyncio.to_thread(started.wait)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert finished.is_set()


async def test_worker_result_and_error_propagate():
    assert await run_to_completion(lambda a, b=0: a + b, 1, b=2) == 3
    with pytest.raises(ZeroDivisionError):
        await run_to_completion(lambda: 1 / 0)


class _StreamTokenizer:
    def decode(self, ids, **_):
        return "".join("w " for _ in ids)


class _FakeLM:
    """`generate` that emits a token every 10ms until told to stop."""

    def __init__(self, error: Exception | None = None):
        self.error, self.emitted = error, 0

    def generate(self, input_ids, streamer, stopping_criteria, **_):
        if self.error:
            raise self.error
        streamer.put(input_ids)
        for _ in range(500):
            if stopping_criteria(input_ids, None).all():
                break
            streamer.put(torch.tensor([5]))
            self.emitted += 1
            time.sleep(0.01)
        streamer.end()
        return SimpleNamespace(sequences=input_ids, logits=())


def _stream(lm):
    ids = torch.tensor([[1, 2]])
    return StreamingGeneration(
        lm, _StreamTokenizer(), {"input_ids": ids, "attention_mask": torch.ones_like(ids)}
    )


async def test_generation_error_surfaces_instead_of_hanging():
    gen = _stream(_FakeLM(RuntimeError("out of memory")))
    with pytest.raises(RuntimeError, match="out of memory"):
        async with asyncio.timeout(5):
            async for _ in gen.chunks():
                pass


async def test_early_stop_ends_the_worker():
    lm = _FakeLM()
    gen = _stream(lm)
    async for _ in gen.chunks():
        break
    await gen.aclose()
    count = lm.emitted
    assert count < 500
    await asyncio.sleep(0.05)
    assert lm.emitted == count  # really stopped, not just abandoned


def test_mean_surprise_is_nats_per_token():
    uniform = (torch.zeros(1, 4), torch.zeros(1, 4))
    assert mean_surprise(uniform, torch.tensor([0, 3])) == pytest.approx(math.log(4))
    assert mean_surprise((), torch.tensor([])) == 0.0

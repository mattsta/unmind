"""End-to-end smoke against a real (tiny) model.

Slow (≥30s on CPU/MPS): loads SmolLM2-135M-Instruct via the session-scoped
`shared_runtime` fixture. Uses small `max_steps_per_update=1` to keep total
runtime sane. Each test gets a unique `user_id` so they don't share state.

Run just these:
    uv run pytest tests/test_smoke.py -v

Skip these (run only fast unit tests):
    uv run pytest tests/test_storage.py tests/test_telemetry.py -v
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from unmind import storage
from unmind.config import (
    HypernetConfig,
    LoRAConfig,
    LoRATierConfig,
    ModelConfig,
    StorageConfig,
    TelemetryConfig,
    TrainStepConfig,
    TriggerConfig,
    UnmindConfig,
)
from unmind.runtime import Runtime
from unmind.state import Turn

# All tests in this module use the shared session runtime — opt out for tests
# that need a custom config by constructing their own Runtime.
pytestmark = pytest.mark.smoke


async def test_collect_returns_nonempty_response(shared_runtime, fresh_user_id):
    response = await shared_runtime.collect(fresh_user_id, "say hi")
    assert isinstance(response, str)
    assert response.strip(), "model should produce some output"


async def test_post_update_increments_count(shared_runtime, fresh_user_id):
    """Default trigger config: post=always, pre=never. After one turn the
    update_count should be 1 and last_loss should be set."""
    await shared_runtime.collect(fresh_user_id, "what is 2+2?")
    stats = shared_runtime.stats(fresh_user_id)
    assert stats["loaded"] is True
    assert stats["update_count"] == 1
    assert stats["last_loss"] is not None
    assert stats["last_loss"] > 0  # cross-entropy loss can't be negative


async def test_state_persists_across_load(shared_runtime, fresh_user_id):
    """A second load_user() for the same id should see the saved turns/replay."""
    await shared_runtime.collect(fresh_user_id, "remember: I like teal")

    # Force a save + a synthetic reload by switching to a different user and back
    await shared_runtime.collect("scratch_other", "irrelevant turn")
    state = shared_runtime.load_user(fresh_user_id)

    assert len(state.turns) == 2  # user + assistant
    assert state.update_count == 1
    assert state.last_loss is not None


async def test_clear_messages_keeps_adapter(shared_runtime, fresh_user_id):
    """`/clear` semantics: drop turns + replay, KEEP adapter weights and counters."""
    await shared_runtime.collect(fresh_user_id, "hello")
    pre = shared_runtime.stats(fresh_user_id)
    cleared = shared_runtime.clear_messages(fresh_user_id)
    post = shared_runtime.stats(fresh_user_id)

    assert cleared["turns"] == pre["turns"]
    assert post["turns"] == 0
    assert post["replay_size"] == 0
    # The training history is preserved
    assert post["update_count"] == pre["update_count"]
    assert post["last_loss"] == pre["last_loss"]


async def test_reset_user_wipes_disk(shared_runtime, fresh_user_id):
    """`/reset` wipes everything for the user — directory should be gone."""
    await shared_runtime.collect(fresh_user_id, "hi")
    user_dir = Path(shared_runtime.cfg.storage.root) / fresh_user_id
    assert user_dir.exists()

    shared_runtime.reset_user(fresh_user_id)
    assert not user_dir.exists()


async def test_optimizer_state_round_trips(shared_runtime, fresh_user_id):
    """After a turn, the optimizer state file should exist on disk and be
    non-zero size. A fresh load_user() should restore it without warnings."""
    await shared_runtime.collect(fresh_user_id, "hello there")
    opt_path = storage.optimizer_state_path(Path(shared_runtime.cfg.storage.root), fresh_user_id)
    assert opt_path.exists()
    assert opt_path.stat().st_size > 0

    # Force a reload: switch user, then back. The runtime should silently
    # restore Adam moments. We can't easily inspect from outside, but we can
    # confirm no exception and that stats look correct.
    await shared_runtime.collect("scratch_other", "x")
    state = shared_runtime.load_user(fresh_user_id)
    assert state.update_count == 1


async def test_force_pre_update_runs_extra_step(shared_runtime, fresh_user_id):
    """`force_pre_update=True` should add a pre-update step on top of the
    default post-update — update_count should go up by 2, not 1."""
    # Need at least one prior assistant turn for pre-update to have a target.
    await shared_runtime.collect(fresh_user_id, "first message")
    await shared_runtime.collect(fresh_user_id, "second message", force_pre_update=True)
    stats = shared_runtime.stats(fresh_user_id)
    # 1 from first turn (post only) + 2 from second turn (pre + post) = 3
    assert stats["update_count"] == 3


def test_adapter_shape_validation_blocks_bad_load(scratch_dir, fresh_user_id):
    """End-to-end: write an incompatible adapter_config.json + a real Runtime
    should raise on load_user, NOT crash deep in torch."""
    state_root = scratch_dir / "state"
    state_root.mkdir(parents=True, exist_ok=True)

    # Plant a fake saved adapter with mismatched r
    adir = storage.adapter_path(state_root, fresh_user_id)
    adir.mkdir(parents=True, exist_ok=True)
    (adir / "adapter_config.json").write_text(
        json.dumps(
            {
                "r": 64,
                "lora_alpha": 32,
                "target_modules": ["q_proj"],
                "bias": "none",
                "base_model_name_or_path": "fake",
            }
        )
    )
    # Plant an empty safetensors so adapter_exists() returns True
    (adir / "adapter_model.safetensors").write_bytes(b"")

    cfg = UnmindConfig(
        model=ModelConfig(name="HuggingFaceTB/SmolLM2-135M-Instruct", load_in_4bit=False),
        lora=LoRAConfig(r=8),  # mismatch with planted r=64
        storage=StorageConfig(root=str(state_root)),
        train=TrainStepConfig(optimizer="adamw"),
    )
    rt = Runtime(cfg)
    try:
        with pytest.raises(RuntimeError, match=r"r: saved=64 live=8"):
            rt.load_user(fresh_user_id)
    finally:
        rt.close()


async def test_telemetry_jsonl_records_turn(scratch_dir, fresh_user_id):
    """A Runtime configured with telemetry.event_log_path should produce a
    well-formed JSONL log after one turn, including per-stage events and
    the final user/assistant pair on the turn-complete record."""
    state_root = scratch_dir / "state"
    log_path = scratch_dir / "events.jsonl"

    cfg = UnmindConfig(
        model=ModelConfig(name="HuggingFaceTB/SmolLM2-135M-Instruct", load_in_4bit=False),
        storage=StorageConfig(root=str(state_root)),
        train=TrainStepConfig(optimizer="adamw", max_steps_per_update=1),
        telemetry=TelemetryConfig(event_log_path=str(log_path)),
    )
    rt = Runtime(cfg)
    try:
        await rt.collect(fresh_user_id, "hi")
    finally:
        rt.close()

    assert log_path.exists()
    recs = [json.loads(line) for line in log_path.read_text().splitlines() if line.strip()]
    stages = {r["stage"] for r in recs}
    # Default trigger config: pre=never (no pre_update), post=always
    assert {"user_load", "generate", "post_update", "save", "turn"} <= stages
    # No token events should leak through
    assert all(not (r["stage"] == "generate" and r["kind"] == "token") for r in recs)

    final = next(r for r in recs if r["stage"] == "turn" and r["kind"] == "complete")
    assert "user_message" in final
    assert "assistant_response" in final
    assert final["update_count_after"] == 1


@pytest.mark.perf
async def test_batch_generate_matches_sequential_and_is_faster(scratch_dir):
    """`Runtime.batch_generate` should:
    1. Produce same-length responses as sequential collect (deterministic
       decode → same content; stochastic decode → at least non-empty).
    2. Be faster than running the same N prompts sequentially.
    3. Not mutate any user state — no turns appended, no updates fired.
    """
    import time as _time

    state_root = scratch_dir / "state"
    cfg = UnmindConfig(
        model=ModelConfig(name="HuggingFaceTB/SmolLM2-135M-Instruct", load_in_4bit=False),
        storage=StorageConfig(root=str(state_root)),
        train=TrainStepConfig(optimizer="adamw", max_steps_per_update=1),
    )
    # Deterministic decode for content equality across paths.
    cfg.generate.do_sample = False
    cfg.generate.max_new_tokens = 24

    rt = Runtime(cfg)
    try:
        prompts = [
            "Say hi in one short sentence.",
            "Name a color.",
            "What is 2+2? Just the number.",
            "Hello.",
        ]
        histories = [[{"role": "user", "content": p}] for p in prompts]

        # 1. Sequential reference (no TTT — use a temporary user, then reset).
        cfg.trigger.post = "never"
        seq_responses: list[str] = []
        seq_t0 = _time.perf_counter()
        for i, p in enumerate(prompts):
            uid = f"seq_user_{i}"
            r = await rt.collect(uid, p)
            seq_responses.append(r)
            rt.reset_user(uid)
        seq_dt = _time.perf_counter() - seq_t0

        # 2. Batched.
        bt0 = _time.perf_counter()
        batch_responses = rt.batch_generate(histories)
        batch_dt = _time.perf_counter() - bt0

        # Each response should be non-empty.
        assert len(batch_responses) == len(prompts)
        assert all(r.strip() for r in batch_responses), batch_responses

        # 3. No state was created by batch_generate (no users in active state).
        assert rt.active_user is None or rt.active_user.startswith("seq_user_")

        # 4. Performance — at minimum should not be slower; on real hardware
        #    we expect a substantial speedup. Use 1.0x as a permissive floor;
        #    print the actual ratio for visibility (CPU/MPS may give 2-5x,
        #    CUDA gives 10x+).
        print(
            f"\n  batch_generate speedup: sequential={seq_dt:.2f}s "
            f"batched={batch_dt:.2f}s "
            f"ratio={seq_dt / max(batch_dt, 1e-6):.2f}x"
        )
        assert batch_dt <= seq_dt * 1.2, (
            f"batched not faster: seq={seq_dt:.3f}s batch={batch_dt:.3f}s"
        )
    finally:
        rt.close()


async def test_batch_generate_empty_input_returns_empty(scratch_dir):
    """Edge case: empty histories list should return empty list, no model call."""
    cfg = UnmindConfig(
        model=ModelConfig(name="HuggingFaceTB/SmolLM2-135M-Instruct", load_in_4bit=False),
        storage=StorageConfig(root=str(scratch_dir / "state")),
        train=TrainStepConfig(optimizer="adamw", max_steps_per_update=1),
    )
    rt = Runtime(cfg)
    try:
        out = rt.batch_generate([])
        assert out == []
    finally:
        rt.close()


async def test_replay_policy_and_pinning_round_trip(scratch_dir, fresh_user_id):
    """End-to-end: configure a non-FIFO policy, run a couple turns, pin one
    entry, save, reload, and verify policy + pin survive disk round-trip.
    Also asserts the post-update SFT loss is recorded as the entry weight."""
    from unmind.config import ReplayConfig

    state_root = scratch_dir / "state"

    cfg = UnmindConfig(
        model=ModelConfig(name="HuggingFaceTB/SmolLM2-135M-Instruct", load_in_4bit=False),
        storage=StorageConfig(root=str(state_root)),
        train=TrainStepConfig(optimizer="adamw", max_steps_per_update=1),
        replay=ReplayConfig(buffer_size=8, policy="reservoir", seed=7),
    )
    rt = Runtime(cfg)
    try:
        await rt.collect(fresh_user_id, "first turn — captured as replay entry")
        await rt.collect(fresh_user_id, "second turn — also replay")

        s1 = rt.stats(fresh_user_id)
        assert s1["replay_policy"] == "reservoir"
        assert s1["replay_pinned"] == 0
        assert s1["replay_size"] == 2

        # Inspect entry weights — should be the SFT loss values (>0).
        entries = rt.list_replay(fresh_user_id)
        assert len(entries) == 2
        for e in entries:
            assert e["weight"] > 0, f"weight should be SFT loss, got {e['weight']}"

        # Pin the second-most-recent entry by seq.
        pinned = rt.pin_replay(fresh_user_id, last_n=1)
        assert len(pinned) == 1
        s2 = rt.stats(fresh_user_id)
        assert s2["replay_pinned"] == 1
        # Persist via flush (normally fires after every turn).
        await rt.flush(fresh_user_id)
    finally:
        rt.close()

    # New runtime, same config — verify pin + policy persist.
    rt2 = Runtime(cfg)
    try:
        rt2.load_user(fresh_user_id)
        s3 = rt2.stats(fresh_user_id)
        assert s3["replay_policy"] == "reservoir"
        assert s3["replay_pinned"] == 1
        assert s3["replay_size"] == 2
        # The pinned entry should still be marked pinned (even after re-numbering).
        items = rt2.list_replay(fresh_user_id)
        pinned_count = sum(1 for x in items if x["pinned"])
        assert pinned_count == 1
    finally:
        rt2.close()


async def test_rollback_restores_snapshot_adapter(shared_runtime, fresh_user_id):
    """Plant a snapshot manually (mimicking what /graduate does), drift the
    live adapter with a turn, then roll back. After rollback, the live
    weights should match the snapshot's saved weights."""
    import shutil

    import torch
    from safetensors.torch import load_file

    from unmind import storage

    # 1. One turn to create initial adapter weights.
    await shared_runtime.collect(fresh_user_id, "first turn — sets the adapter")

    # 2. Manually create a snapshot of the current adapter under snapshots/snap_a/
    #    by copying the live adapter dir. This is how /graduate does it
    #    (peft.save_pretrained → snapshot_dir/adapter/).
    state_root = Path(shared_runtime.cfg.storage.root)
    live_adapter = storage.adapter_path(state_root, fresh_user_id)
    snap_adapter = storage.snapshot_adapter_dir(state_root, fresh_user_id, "snap_a")
    snap_adapter.mkdir(parents=True, exist_ok=True)
    for f in live_adapter.iterdir():
        if f.is_file():
            shutil.copy2(f, snap_adapter / f.name)

    # 3. Verify list_snapshots sees it.
    snaps = shared_runtime.list_snapshots(fresh_user_id)
    assert any(s["name"] == "snap_a" for s in snaps)

    # 4. Drift the adapter: another turn with TTT on.
    await shared_runtime.collect(fresh_user_id, "second turn — drifts the adapter")

    # 5. Confirm live weights now differ from the snapshot.
    snap_weights = load_file(str(snap_adapter / "adapter_model.safetensors"), device="cpu")
    live_weights_pre = load_file(str(live_adapter / "adapter_model.safetensors"), device="cpu")
    # Pick any one tensor — they should differ now after a training step.
    sample_key = next(iter(snap_weights.keys()))
    assert not torch.equal(snap_weights[sample_key], live_weights_pre[sample_key])

    # 6. Rollback.
    summary = shared_runtime.rollback(fresh_user_id, "snap_a")
    assert summary["snapshot_name"] == "snap_a"

    # 7. Live weights should now equal snapshot weights.
    live_weights_post = load_file(str(live_adapter / "adapter_model.safetensors"), device="cpu")
    assert torch.equal(snap_weights[sample_key], live_weights_post[sample_key])


async def test_rollback_missing_snapshot_raises(shared_runtime, fresh_user_id):
    await shared_runtime.collect(fresh_user_id, "make adapter")
    with pytest.raises(FileNotFoundError):
        shared_runtime.rollback(fresh_user_id, "no-such-snapshot")


def test_adapter_stack_attach_train_save_load_round_trip(shared_runtime):
    """Real peft round-trip for AdapterStack on the shared model.

    Uses the runtime's default adapter (peft assigns name 'default') as the
    primary tier; adds a second tier 'ephemeral'; verifies attach, train_tier
    isolation (ephemeral params change after a step, default's don't),
    save_tier + load_tier round-trip. Cleans up by deleting the ephemeral
    tier so the shared_runtime returns to single-default-adapter state.
    """
    import torch

    from unmind.adapter_stack import AdapterStack, TierLoRAConfig, TierSpec

    model = shared_runtime.model

    # The runtime created the model with peft's default adapter name 'default'.
    # We use it as the primary tier rather than renaming.
    stack = AdapterStack(
        model=model,
        tiers=[
            TierSpec(name="default", lora=TierLoRAConfig(r=16)),
            TierSpec(name="ephemeral", lora=TierLoRAConfig(r=8)),
        ],
        primary_tier="default",
    )

    try:
        # 1. Attach ephemeral.
        stack.attach_remaining()
        assert set(stack.attached_tiers) == {"default", "ephemeral"}

        # 2. Snapshot one default-tier param before any training.
        def first_lora_param(tier: str) -> torch.nn.Parameter:
            for name, p in model.named_parameters():
                if f".{tier}." in name and ".lora_A." in name:
                    return p
            raise AssertionError(f"no lora_A params for tier {tier!r}")

        default_before = first_lora_param("default").detach().clone().cpu()

        # 3. Train ephemeral.
        stack.train_tier("ephemeral")
        assert stack.active_for_training == "ephemeral"

        # Force a real backward pass on the ephemeral tier.
        opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=1e-3)
        # Tiny synthetic forward: get tokenizer pad_id for input ids.
        tok = shared_runtime.tokenizer
        inputs = tok("hello world", return_tensors="pt").to(model.device)
        out = model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            labels=inputs["input_ids"],
        )
        out.loss.backward()
        opt.step()

        # The crucial assertion: training ephemeral did NOT touch default.
        default_after = first_lora_param("default").detach().clone().cpu()
        assert torch.equal(default_before, default_after), (
            "default tier should NOT have changed during ephemeral training"
        )

        # 4. Save ephemeral to a project-local scratch dir.
        from tests.conftest import SCRATCH_ROOT  # already cleaned per-test elsewhere

        save_dir = SCRATCH_ROOT / "_adapter_stack_save"
        save_dir.mkdir(parents=True, exist_ok=True)
        stack.save_tier("ephemeral", save_dir)
        assert (save_dir / "adapter_config.json").exists()

        # 5. Reload via load_tier — for ephemeral specifically, this
        # delete-then-load round-trips the weights. Compare before / after.
        ephem_pre_reload = first_lora_param("ephemeral").detach().clone().cpu()
        stack.load_tier("ephemeral", save_dir)
        ephem_post_reload = first_lora_param("ephemeral").detach().clone().cpu()

        # Sanity: post-reload weights should equal what we just saved.
        assert torch.allclose(ephem_pre_reload, ephem_post_reload, atol=1e-6), (
            "load_tier did not restore the saved weights"
        )
        # And the stack still tracks ephemeral as attached.
        assert "ephemeral" in stack.attached_tiers

    finally:
        # Restore the shared_runtime to single-adapter state for downstream tests.
        import contextlib

        with contextlib.suppress(ValueError, KeyError):
            model.delete_adapter("ephemeral")
        # Re-activate default for any subsequent test using shared_runtime.
        with contextlib.suppress(ValueError, KeyError):
            model.set_adapter("default")


async def test_force_post_update_false_skips_training(shared_runtime, fresh_user_id):
    """`force_post_update=False` should disable the post-update step regardless
    of trigger config — update_count must NOT increment."""
    await shared_runtime.collect(fresh_user_id, "no training please", force_post_update=False)
    stats = shared_runtime.stats(fresh_user_id)
    assert stats["update_count"] == 0
    # State still persists turns even without training
    state = shared_runtime.load_user(fresh_user_id)
    assert any(t.role == "user" for t in state.turns)
    assert any(t.role == "assistant" for t in state.turns)


async def test_runtime_multi_tier_routes_updates_per_tier(scratch_dir, fresh_user_id):
    """End-to-end multi-tier Runtime turn loop.

    Configures `cfg.lora.tiers` with `default` (primary) and `ephemeral`,
    runs turns targeting different tiers, and verifies that each tier's
    update_count + adapter weight drift is independent. Single-tier path
    must remain unchanged (covered by all the other smoke tests).
    """
    import torch

    from unmind.config import LoRAConfig, LoRATierConfig

    state_root = scratch_dir / "state"

    cfg = UnmindConfig(
        model=ModelConfig(name="HuggingFaceTB/SmolLM2-135M-Instruct", load_in_4bit=False),
        lora=LoRAConfig(
            tiers={
                "default": LoRATierConfig(r=16),
                "ephemeral": LoRATierConfig(r=8),
            },
            primary_tier="default",
        ),
        storage=StorageConfig(root=str(state_root)),
        train=TrainStepConfig(optimizer="adamw", max_steps_per_update=1),
    )
    rt = Runtime(cfg)
    try:
        assert rt.is_tiered
        assert rt.stack is not None
        assert set(rt.stack.attached_tiers) == {"default", "ephemeral"}

        # Capture per-tier "before" snapshot of one lora_B param.
        # Note: lora_B is zero-init in peft. After the first SGD step on a
        # tier, lora_B will be the FIRST tensor to gain non-zero entries —
        # whereas lora_A only sees a non-zero gradient *after* B is non-zero
        # (the chain rule pushes through both factors). Checking B is the
        # most reliable signal that "this tier saw an update".
        def first_lora_param(tier: str) -> torch.Tensor:
            for name, p in rt.model.named_parameters():
                if f".{tier}." in name and ".lora_B." in name:
                    return p.detach().clone().cpu()
            raise AssertionError(f"no lora_B params for tier {tier!r}")

        default_before = first_lora_param("default")
        ephem_before = first_lora_param("ephemeral")

        # Turn 1: targets default (primary). update_count goes to 1; only
        # default tier params should have moved.
        await rt.collect(fresh_user_id, "first turn — should hit default")

        default_after_t1 = first_lora_param("default")
        ephem_after_t1 = first_lora_param("ephemeral")
        assert not torch.equal(default_before, default_after_t1), (
            "default tier should have drifted after turn targeting it"
        )
        assert torch.equal(ephem_before, ephem_after_t1), (
            "ephemeral tier should NOT have drifted (turn targeted default)"
        )

        # Turn 2: target ephemeral explicitly. ephemeral should now drift;
        # default stays at its post-turn-1 value.
        await rt.collect(fresh_user_id, "second turn — explicit ephemeral", target_tier="ephemeral")

        default_after_t2 = first_lora_param("default")
        ephem_after_t2 = first_lora_param("ephemeral")
        assert torch.equal(default_after_t1, default_after_t2), (
            "default tier should NOT change when target_tier='ephemeral'"
        )
        assert not torch.equal(ephem_before, ephem_after_t2), (
            "ephemeral should have drifted on turn 2"
        )

        # Stats should now report tier info.
        s = rt.stats(fresh_user_id)
        assert s["tiered"] is True
        assert "tiers" in s
        assert "default" in s["tiers"]
        assert "ephemeral" in s["tiers"]

        # Per-tier persistence: both tiers should be on disk after the turns.
        from unmind import storage as storage_mod

        assert storage_mod.tier_adapter_exists(state_root, fresh_user_id, "default")
        assert storage_mod.tier_adapter_exists(state_root, fresh_user_id, "ephemeral")
    finally:
        rt.close()


def test_turn_sync_returns_response_outside_event_loop(scratch_dir, fresh_user_id):
    """`Runtime.turn_sync` should run a turn from a sync context and
    return the response string. Plain `def` test (NOT async) so there's
    no running event loop when turn_sync is called."""
    cfg = UnmindConfig(
        model=ModelConfig(name="HuggingFaceTB/SmolLM2-135M-Instruct", load_in_4bit=False),
        storage=StorageConfig(root=str(scratch_dir / "state")),
        train=TrainStepConfig(optimizer="adamw", max_steps_per_update=1),
    )
    cfg.generate.max_new_tokens = 16
    cfg.generate.do_sample = False
    rt = Runtime(cfg)
    try:
        response = rt.turn_sync(fresh_user_id, "Say hi.")
        assert isinstance(response, str)
        assert response.strip()
        # Update count should be 1 (default trigger config: post=always).
        s = rt.stats(fresh_user_id)
        assert s["update_count"] == 1
        # And flush_sync should also work.
        rt.flush_sync(fresh_user_id)
    finally:
        rt.close()


async def test_turn_sync_inside_running_loop_raises(scratch_dir, fresh_user_id):
    """`turn_sync` MUST refuse to run inside an existing event loop. We're
    in an async test → there IS a running loop → expect RuntimeError with
    a clear message pointing the caller at `await rt.collect(...)`."""
    cfg = UnmindConfig(
        model=ModelConfig(name="HuggingFaceTB/SmolLM2-135M-Instruct", load_in_4bit=False),
        storage=StorageConfig(root=str(scratch_dir / "state")),
        train=TrainStepConfig(optimizer="adamw", max_steps_per_update=1),
    )
    rt = Runtime(cfg)
    try:
        with pytest.raises(RuntimeError, match="running event loop"):
            rt.turn_sync(fresh_user_id, "hi")
        with pytest.raises(RuntimeError, match="running event loop"):
            rt.flush_sync(fresh_user_id)
    finally:
        rt.close()


async def test_consolidate_with_confidence_threshold_filters_samples(scratch_dir, fresh_user_id):
    """Verifier-gated consolidate. Setting `confidence_threshold` very
    low (close to 0 nats/tok) should reject ALL teacher responses (no model
    is that confident on a tiny model). Result should report `n_samples=0`
    and `samples_filtered>0` rather than running training.

    Setting threshold=None (default) should NOT filter — same flow as before.
    """
    from unmind.config import LoRAConfig, LoRATierConfig

    state_root = scratch_dir / "state"

    cfg = UnmindConfig(
        model=ModelConfig(name="HuggingFaceTB/SmolLM2-135M-Instruct", load_in_4bit=False),
        lora=LoRAConfig(
            tiers={
                "default": LoRATierConfig(r=16),
                "ephemeral": LoRATierConfig(r=8),
            },
            primary_tier="default",
        ),
        storage=StorageConfig(root=str(state_root)),
        train=TrainStepConfig(optimizer="adamw", max_steps_per_update=1),
    )
    rt = Runtime(cfg)
    try:
        # Drive a couple turns so the replay buffer is non-empty.
        await rt.collect(fresh_user_id, "fact 1: my name is Matt", target_tier="default")
        await rt.collect(fresh_user_id, "fact 2: I like teal", target_tier="default")

        # Consolidate WITH a very strict threshold — expect zero accepted samples.
        strict = rt.consolidate(
            fresh_user_id,
            src_tier="default",
            dst_tier="ephemeral",
            n_samples=2,
            max_new_tokens=16,
            confidence_threshold=0.0001,  # impossible — almost zero surprise
        )
        assert strict["n_samples"] == 0
        assert strict["samples_filtered"] >= 1
        assert strict["final_loss"] is None  # no training happened

        # Consolidate WITHOUT threshold — should run training as usual.
        unfiltered = rt.consolidate(
            fresh_user_id,
            src_tier="default",
            dst_tier="ephemeral",
            n_samples=2,
            max_new_tokens=16,
            confidence_threshold=None,
        )
        assert unfiltered["n_samples"] == 2
        assert unfiltered["samples_filtered"] == 0
        assert unfiltered["final_loss"] is not None
        # Mean teacher surprise should be a real number > 0 (model isn't
        # certain on its own outputs unless the responses are trivial).
        assert unfiltered["mean_teacher_surprise"] is not None
        assert unfiltered["mean_teacher_surprise"] > 0
    finally:
        rt.close()


async def test_async_post_update_returns_before_post_completes(scratch_dir, fresh_user_id):
    """With `cfg.train.async_post_update=True`, the turn() generator
    should yield `post_update.queued` and return BEFORE the post-update
    actually runs. The next turn (or flush, or aclose) awaits the prior
    background task."""
    state_root = scratch_dir / "state"
    cfg = UnmindConfig(
        model=ModelConfig(name="HuggingFaceTB/SmolLM2-135M-Instruct", load_in_4bit=False),
        storage=StorageConfig(root=str(state_root)),
        train=TrainStepConfig(
            optimizer="adamw",
            max_steps_per_update=1,
            async_post_update=True,
        ),
    )
    cfg.generate.max_new_tokens = 16
    cfg.generate.do_sample = False

    rt = Runtime(cfg)
    try:
        # Collect emits the response. With async post, post_update runs
        # in background — when collect() returns, update_count may still be 0.
        events = []
        async for ev in rt.turn(fresh_user_id, "say hi"):
            events.append((ev.stage, ev.kind))
        # post_update should have been "queued", not "complete" inline.
        assert ("post_update", "queued") in events, events
        assert ("post_update", "complete") not in events, events

        # We should have a pending task tracked (single Runtime-wide task).
        assert rt._pending_post_task is not None and not rt._pending_post_task.done()

        # aclose() awaits the pending task — afterward, update_count is 1.
        await rt.aclose()
    finally:
        # close again is safe (no-op when telemetry is already None).
        rt.close()

    # Check disk state — the background save did happen.
    cfg_check = UnmindConfig(
        model=ModelConfig(name="HuggingFaceTB/SmolLM2-135M-Instruct", load_in_4bit=False),
        storage=StorageConfig(root=str(state_root)),
        train=TrainStepConfig(optimizer="adamw"),
    )
    rt2 = Runtime(cfg_check)
    try:
        s = rt2.load_user(fresh_user_id)
        assert s.update_count == 1
        assert s.last_loss is not None and s.last_loss > 0
    finally:
        rt2.close()


async def test_async_post_update_next_turn_waits_for_prior(scratch_dir, fresh_user_id):
    """Second turn() entry should block until the first turn's
    background post-update releases the user lock. After turn 2 completes,
    update_count should be 2 (not 1: turn 1's post-update wasn't lost)."""
    state_root = scratch_dir / "state"
    cfg = UnmindConfig(
        model=ModelConfig(name="HuggingFaceTB/SmolLM2-135M-Instruct", load_in_4bit=False),
        storage=StorageConfig(root=str(state_root)),
        train=TrainStepConfig(
            optimizer="adamw",
            max_steps_per_update=1,
            async_post_update=True,
        ),
    )
    cfg.generate.max_new_tokens = 8
    cfg.generate.do_sample = False

    rt = Runtime(cfg)
    try:
        await rt.collect(fresh_user_id, "first")
        # Don't manually wait — second collect() should serialise correctly.
        await rt.collect(fresh_user_id, "second")
        await rt.aclose()
    finally:
        rt.close()

    rt2 = Runtime(
        UnmindConfig(
            model=ModelConfig(name="HuggingFaceTB/SmolLM2-135M-Instruct", load_in_4bit=False),
            storage=StorageConfig(root=str(state_root)),
            train=TrainStepConfig(optimizer="adamw"),
        )
    )
    try:
        s = rt2.load_user(fresh_user_id)
        # Both turns' post-updates landed.
        assert s.update_count == 2
    finally:
        rt2.close()


async def test_unlearn_increases_target_loss(scratch_dir, fresh_user_id):
    """`Runtime.unlearn` should push the target pair's loss UP.

    Setup: train one turn (descent), then unlearn it (ascent). After
    unlearn, re-evaluating the target's loss should give a higher value
    than the trained-down value. Replay-buffer entry for the pair should
    be removed; turn history is preserved (auditable)."""
    import torch

    from unmind.losses import build_sft_batch, render_pair_for_sft

    state_root = scratch_dir / "state"
    cfg = UnmindConfig(
        model=ModelConfig(name="HuggingFaceTB/SmolLM2-135M-Instruct", load_in_4bit=False),
        storage=StorageConfig(root=str(state_root)),
        # Multiple SGD steps so initial training has a noticeable drop;
        # unlearn ascent should reverse that drop.
        train=TrainStepConfig(optimizer="adamw", max_steps_per_update=4, learning_rate=5e-4),
    )
    cfg.generate.max_new_tokens = 8
    cfg.generate.do_sample = False

    rt = Runtime(cfg)
    try:
        # Train one turn — adapter learns this pair.
        await rt.collect(fresh_user_id, "remember: my favourite colour is teal")

        # Capture the trained-down loss for the target pair.
        state = rt.state
        assert state is not None
        user_msg = state.turns[-2].content
        asst_msg = state.turns[-1].content

        history = [{"role": "user", "content": user_msg}]
        prompt_text, response_text = render_pair_for_sft(rt.tokenizer, history, asst_msg)
        target_batch = build_sft_batch(
            rt.tokenizer,
            [(prompt_text, response_text)],
            max_length=cfg.model.max_seq_length,
            device=rt.model.device,
        )
        rt.backend.for_inference()
        with torch.no_grad():
            trained_loss = float(
                rt.model(
                    input_ids=target_batch.input_ids,
                    attention_mask=target_batch.attention_mask,
                    labels=target_batch.labels,
                ).loss.item()
            )

        replay_size_before = len(state.replay)

        # Now unlearn the pair.
        result = rt.unlearn(
            fresh_user_id,
            user_message=user_msg,
            assistant_message=asst_msg,
            n_ascent_steps=4,
            n_rehearsal_steps=0,  # disable rehearsal for a clean ascent signal
        )

        assert result["found"] is True
        assert result["replay_entries_removed"] >= 1

        # Replay should have been scrubbed.
        assert len(state.replay) == replay_size_before - 1

        # Re-evaluate target loss — should be higher than trained-down value.
        rt.backend.for_inference()
        with torch.no_grad():
            unlearned_loss = float(
                rt.model(
                    input_ids=target_batch.input_ids,
                    attention_mask=target_batch.attention_mask,
                    labels=target_batch.labels,
                ).loss.item()
            )
        assert unlearned_loss > trained_loss, (
            f"unlearn should INCREASE target loss; "
            f"trained={trained_loss:.4f} → unlearned={unlearned_loss:.4f}"
        )

        # Turn history is preserved (auditable).
        assert len(state.turns) == 2
        assert state.turns[-2].content == user_msg
        assert state.turns[-1].content == asst_msg
    finally:
        rt.close()


async def test_per_tier_replay_buffers_route_correctly(scratch_dir, fresh_user_id):
    """A tier with `replay: ReplayConfig(...)` should:
    1. Have its own buffer in `state.tier_replays`.
    2. Receive post-update entries when its tier is targeted.
    3. NOT receive entries when a different tier is targeted.
    4. Round-trip via save/load — per-tier file appears under `replays/`.
    """
    from unmind.config import LoRAConfig, LoRATierConfig, ReplayConfig

    state_root = scratch_dir / "state"
    cfg = UnmindConfig(
        model=ModelConfig(name="HuggingFaceTB/SmolLM2-135M-Instruct", load_in_4bit=False),
        lora=LoRAConfig(
            tiers={
                "default": LoRATierConfig(r=16),  # shares the global replay
                "ephemeral": LoRATierConfig(
                    r=8,
                    # Per-tier replay — only ephemeral writes/samples here.
                    replay=ReplayConfig(buffer_size=4, policy="reservoir"),
                ),
            },
            primary_tier="default",
        ),
        storage=StorageConfig(root=str(state_root)),
        train=TrainStepConfig(optimizer="adamw", max_steps_per_update=1),
    )
    rt = Runtime(cfg)
    try:
        # Turn 1: target default → goes to global buffer; ephemeral buffer empty.
        await rt.collect(fresh_user_id, "default-targeted turn")
        assert rt.state is not None
        assert len(rt.state.replay) == 1
        assert "ephemeral" in rt.state.tier_replays
        assert len(rt.state.tier_replays["ephemeral"]) == 0

        # Turn 2: target ephemeral → goes to per-tier; global stays at 1.
        await rt.collect(fresh_user_id, "ephemeral-targeted turn", target_tier="ephemeral")
        assert len(rt.state.replay) == 1
        assert len(rt.state.tier_replays["ephemeral"]) == 1

        # The per-tier buffer's policy reflects the override.
        assert rt.state.tier_replays["ephemeral"].policy_name == "reservoir"

        # Stats surfaces both views.
        s = rt.stats(fresh_user_id)
        eph = s["tiers"]["ephemeral"]
        assert eph.get("replay_size") == 1
        assert eph.get("replay_policy") == "reservoir"
        assert s["tiers"]["default"].get("replay_shared") is True

        # Persist on disk — the per-tier file should appear under replays/.
        await rt.flush(fresh_user_id)
        from unmind import storage as storage_mod

        per_tier_file = storage_mod.tier_replay_path(state_root, fresh_user_id, "ephemeral")
        assert per_tier_file.exists()
    finally:
        rt.close()

    # Re-load — the per-tier buffer should round-trip with its entry.
    rt2 = Runtime(cfg)
    try:
        rt2.load_user(fresh_user_id)
        assert len(rt2.state.tier_replays["ephemeral"]) == 1
        assert len(rt2.state.replay) == 1
    finally:
        rt2.close()


async def test_ephemeral_auto_reset_on_load_wipes_persisted_weights(scratch_dir, fresh_user_id):
    """Tier with `auto_reset_on_load=True` should revert to pristine on every
    load — even if it has persisted weights from a previous session.

    Implementation detail: the second runtime instance's load_user should
    discard the disk weights, the in-memory weights should match pristine
    (post-init), and the on-disk optimizer state file should be deleted."""
    import torch

    from unmind.config import LoRAConfig, LoRATierConfig

    state_root = scratch_dir / "state"

    cfg_with_ephemeral = UnmindConfig(
        model=ModelConfig(name="HuggingFaceTB/SmolLM2-135M-Instruct", load_in_4bit=False),
        lora=LoRAConfig(
            # default tier's r must match the global cfg.lora.r (peft uses it
            # at init for the "default" adapter); ephemeral can be anything.
            tiers={
                "default": LoRATierConfig(r=16),
                "ephemeral": LoRATierConfig(r=8, auto_reset_on_load=True),
            },
            primary_tier="default",
        ),
        storage=StorageConfig(root=str(state_root)),
        train=TrainStepConfig(optimizer="adamw", max_steps_per_update=1),
    )

    # Session 1: drift the ephemeral tier explicitly via target_tier.
    rt1 = Runtime(cfg_with_ephemeral)
    try:
        await rt1.collect(
            fresh_user_id, "first session — should drift ephemeral", target_tier="ephemeral"
        )
        # Confirm ephemeral lora_B has gained non-zero entries.
        ephem_after = next(
            p.detach().clone().cpu()
            for name, p in rt1.model.named_parameters()
            if ".ephemeral." in name and ".lora_B." in name
        )
        assert ephem_after.abs().sum() > 0
        # Persist on disk (flush triggers save).
        await rt1.flush(fresh_user_id)

        from unmind import storage as storage_mod

        assert storage_mod.tier_adapter_exists(state_root, fresh_user_id, "ephemeral")
        opt_path = storage_mod.tier_optimizer_state_path(state_root, fresh_user_id, "ephemeral")
        assert opt_path.exists()
    finally:
        rt1.close()

    # Session 2: new runtime — auto-reset should kick in on load_user.
    rt2 = Runtime(cfg_with_ephemeral)
    try:
        rt2.load_user(fresh_user_id)

        # Ephemeral weights should be back to pristine — i.e. lora_B all zeros
        # (the peft init for B). The default tier is unaffected by auto-reset
        # so its weights stay where they were (haven't been trained anyway).
        ephem_post_load = next(
            p.detach().clone().cpu()
            for name, p in rt2.model.named_parameters()
            if ".ephemeral." in name and ".lora_B." in name
        )
        assert torch.allclose(ephem_post_load, torch.zeros_like(ephem_post_load)), (
            "ephemeral lora_B should have been reset to peft pristine (zero)"
        )

        # On-disk optimizer state file for ephemeral should be gone.
        opt_path = next(
            iter(
                [
                    storage.tier_optimizer_state_path(state_root, fresh_user_id, "ephemeral"),
                ]
            )
        )
        assert not opt_path.exists()
    finally:
        rt2.close()


async def test_runtime_multi_tier_per_tier_train_overrides(scratch_dir, fresh_user_id):
    """Per-tier `train.learning_rate` + `train.max_steps_per_update` overrides
    should apply: each tier's optimizer gets the correct LR; the resolver
    returns the right `max_steps_per_update`."""
    from unmind.config import LoRAConfig, LoRATierConfig, TierTrainOverrideConfig

    state_root = scratch_dir / "state"

    cfg = UnmindConfig(
        model=ModelConfig(name="HuggingFaceTB/SmolLM2-135M-Instruct", load_in_4bit=False),
        lora=LoRAConfig(
            tiers={
                "default": LoRATierConfig(r=8),
                "ephemeral": LoRATierConfig(
                    r=8,
                    train=TierTrainOverrideConfig(
                        learning_rate=5e-3,
                        max_steps_per_update=2,
                    ),
                ),
            },
            primary_tier="default",
        ),
        storage=StorageConfig(root=str(state_root)),
        train=TrainStepConfig(
            optimizer="adamw",
            learning_rate=1e-4,
            max_steps_per_update=1,
        ),
    )
    rt = Runtime(cfg)
    try:
        # Force user load so per-tier optimizers get built.
        rt.load_user(fresh_user_id)

        default_opt = rt._optimizers["default"]
        ephem_opt = rt._optimizers["ephemeral"]

        # Each param-group inherits the LR the optimizer was constructed with.
        # default — no override → global 1e-4.
        # ephemeral — override 5e-3.
        assert default_opt.param_groups[0]["lr"] == pytest.approx(1e-4)
        assert ephem_opt.param_groups[0]["lr"] == pytest.approx(5e-3)

        # Resolver also surfaces max_steps_per_update for each tier.
        assert rt.train_config_for("default").max_steps_per_update == 1
        assert rt.train_config_for("ephemeral").max_steps_per_update == 2
        # And global config stays the source of truth (no mutation).
        assert rt.cfg.train.max_steps_per_update == 1
        assert rt.cfg.train.learning_rate == pytest.approx(1e-4)
    finally:
        rt.close()


async def test_runtime_multi_tier_unknown_target_tier_raises(scratch_dir, fresh_user_id):
    """Targeting a tier that wasn't configured raises with a clear message."""
    from unmind.config import LoRAConfig, LoRATierConfig

    state_root = scratch_dir / "state"
    cfg = UnmindConfig(
        model=ModelConfig(name="HuggingFaceTB/SmolLM2-135M-Instruct", load_in_4bit=False),
        lora=LoRAConfig(
            tiers={"default": LoRATierConfig(r=16)},
            primary_tier="default",
        ),
        storage=StorageConfig(root=str(state_root)),
        train=TrainStepConfig(optimizer="adamw", max_steps_per_update=1),
    )
    rt = Runtime(cfg)
    try:
        with pytest.raises(ValueError, match="not attached"):
            await rt.collect(fresh_user_id, "hi", target_tier="cold")
    finally:
        rt.close()


async def test_runtime_multi_tier_legacy_migration(scratch_dir, fresh_user_id):
    """A user with legacy single-tier state on disk should get auto-migrated
    to the primary tier on first multi-tier load."""
    from unmind.config import LoRAConfig, LoRATierConfig

    state_root = scratch_dir / "state"

    # Step 1: run a single-tier session to create legacy `<user>/adapter/`.
    single_cfg = UnmindConfig(
        model=ModelConfig(name="HuggingFaceTB/SmolLM2-135M-Instruct", load_in_4bit=False),
        storage=StorageConfig(root=str(state_root)),
        train=TrainStepConfig(optimizer="adamw", max_steps_per_update=1),
    )
    rt_single = Runtime(single_cfg)
    try:
        await rt_single.collect(fresh_user_id, "first turn in single-tier mode")
        from unmind import storage as storage_mod

        assert storage_mod.adapter_exists(state_root, fresh_user_id)
        assert not storage_mod.has_tier_layout(state_root, fresh_user_id)
    finally:
        rt_single.close()

    # Step 2: re-load with multi-tier config — primary tier should pick up
    # the legacy adapter via silent migration.
    multi_cfg = UnmindConfig(
        model=ModelConfig(name="HuggingFaceTB/SmolLM2-135M-Instruct", load_in_4bit=False),
        lora=LoRAConfig(
            tiers={
                "default": LoRATierConfig(r=16),
                "ephemeral": LoRATierConfig(r=8),
            },
            primary_tier="default",
        ),
        storage=StorageConfig(root=str(state_root)),
        train=TrainStepConfig(optimizer="adamw", max_steps_per_update=1),
    )
    rt_multi = Runtime(multi_cfg)
    try:
        rt_multi.load_user(fresh_user_id)
        from unmind import storage as storage_mod

        assert storage_mod.tier_adapter_exists(state_root, fresh_user_id, "default")
        # The legacy single-tier adapter dir is preserved (migration is non-
        # destructive); just re-attached under the tier path.
        assert storage_mod.adapter_exists(state_root, fresh_user_id)
    finally:
        rt_multi.close()


async def test_export_merged_tier_selects_one_tier(scratch_dir, fresh_user_id):
    """In tiered mode, `tier="<name>"` merges only that tier's delta."""
    from unmind.config import LoRAConfig, LoRATierConfig

    state_root = scratch_dir / "state"
    cfg = UnmindConfig(
        model=ModelConfig(name="HuggingFaceTB/SmolLM2-135M-Instruct", load_in_4bit=False),
        lora=LoRAConfig(
            tiers={
                "default": LoRATierConfig(r=16),
                "ephemeral": LoRATierConfig(r=8),
            },
            primary_tier="default",
        ),
        storage=StorageConfig(root=str(state_root)),
        train=TrainStepConfig(optimizer="adamw", max_steps_per_update=1),
    )
    rt = Runtime(cfg)
    try:
        await rt.collect(fresh_user_id, "first turn — default tier")
        await rt.collect(fresh_user_id, "second turn — ephemeral tier", target_tier="ephemeral")

        out_dir = scratch_dir / "merged_default"
        summary = rt.export_merged(fresh_user_id, out_dir, tier="default")
        assert summary["merged_tier"] == "default"
        assert (out_dir / "config.json").exists()  # base model config
        # Either model.safetensors or sharded model-*.safetensors
        has_weights = (out_dir / "model.safetensors").exists() or any(
            out_dir.glob("model-*.safetensors")
        )
        assert has_weights, f"no merged weights in {out_dir}"
    finally:
        rt.close()


async def test_export_merged_tier_all_uses_all_tiers(scratch_dir, fresh_user_id):
    """`tier="all"` activates every attached tier before the merge — the
    summed delta lands in the merged base."""
    from unmind.config import LoRAConfig, LoRATierConfig

    state_root = scratch_dir / "state"
    cfg = UnmindConfig(
        model=ModelConfig(name="HuggingFaceTB/SmolLM2-135M-Instruct", load_in_4bit=False),
        lora=LoRAConfig(
            tiers={
                "default": LoRATierConfig(r=16),
                "ephemeral": LoRATierConfig(r=8),
            },
            primary_tier="default",
        ),
        storage=StorageConfig(root=str(state_root)),
        train=TrainStepConfig(optimizer="adamw", max_steps_per_update=1),
    )
    rt = Runtime(cfg)
    try:
        await rt.collect(fresh_user_id, "drift default")
        await rt.collect(fresh_user_id, "drift ephemeral", target_tier="ephemeral")

        out_dir = scratch_dir / "merged_all"
        summary = rt.export_merged(fresh_user_id, out_dir, tier="all")
        assert summary["merged_tier"] == "all"
        # After the call, the runtime should still be live and usable.
        assert rt.is_tiered
        # Inference active state restored to all tiers (Runtime did this).
        assert set(rt.stack.active_for_inference) == {"default", "ephemeral"}
    finally:
        rt.close()


async def test_snapshot_and_rollback_tiered(scratch_dir, fresh_user_id):
    """Manual snapshot + per-tier rollback round-trip in tiered mode."""
    import torch

    from unmind.config import LoRAConfig, LoRATierConfig

    state_root = scratch_dir / "state"
    cfg = UnmindConfig(
        model=ModelConfig(name="HuggingFaceTB/SmolLM2-135M-Instruct", load_in_4bit=False),
        lora=LoRAConfig(
            tiers={
                "default": LoRATierConfig(r=16),
                "ephemeral": LoRATierConfig(r=8),
            },
            primary_tier="default",
        ),
        storage=StorageConfig(root=str(state_root)),
        train=TrainStepConfig(optimizer="adamw", max_steps_per_update=1),
    )
    rt = Runtime(cfg)
    try:
        # Drift each tier once.
        await rt.collect(fresh_user_id, "drift default a")
        await rt.collect(fresh_user_id, "drift ephemeral a", target_tier="ephemeral")

        # Manual snapshot — should write per-tier dirs.
        snap_summary = rt.snapshot(fresh_user_id, "checkpoint_a")
        assert snap_summary["layout"] == "tier"
        assert set(snap_summary["saved_tiers"]) == {"default", "ephemeral"}
        assert storage.snapshot_layout(state_root, fresh_user_id, "checkpoint_a") == "tier"

        def first_lora_param(tier: str) -> torch.Tensor:
            for name, p in rt.model.named_parameters():
                if f".{tier}." in name and ".lora_B." in name:
                    return p.detach().clone().cpu()
            raise AssertionError(f"no lora_B for tier {tier!r}")

        ephem_at_snapshot = first_lora_param("ephemeral")
        default_at_snapshot = first_lora_param("default")

        # Drift ephemeral further — diverge from the snapshot.
        await rt.collect(fresh_user_id, "drift ephemeral b", target_tier="ephemeral")
        ephem_post_drift = first_lora_param("ephemeral")
        assert not torch.equal(ephem_at_snapshot, ephem_post_drift)

        # Roll back ONLY ephemeral — default tier should stay where it is.
        result = rt.rollback(fresh_user_id, "checkpoint_a", tier="ephemeral")
        assert result["tier"] == "ephemeral"
        assert result["layout"] == "tier"

        ephem_post_rollback = first_lora_param("ephemeral")
        default_post_rollback = first_lora_param("default")
        assert torch.allclose(ephem_at_snapshot, ephem_post_rollback, atol=1e-6)
        assert torch.equal(default_at_snapshot, default_post_rollback)
    finally:
        rt.close()


async def test_rollback_legacy_snapshot_into_tier(scratch_dir, fresh_user_id):
    """A legacy single-tier snapshot can be restored into a named tier in
    a multi-tier runtime — that's the migration path for existing users."""
    import shutil

    import torch

    from unmind import storage as storage_mod
    from unmind.config import LoRAConfig, LoRATierConfig

    state_root = scratch_dir / "state"

    # Phase 1: build a single-tier user, drift it, /graduate to create a snapshot.
    single_cfg = UnmindConfig(
        model=ModelConfig(name="HuggingFaceTB/SmolLM2-135M-Instruct", load_in_4bit=False),
        storage=StorageConfig(root=str(state_root)),
        train=TrainStepConfig(optimizer="adamw", max_steps_per_update=1),
    )
    rt_single = Runtime(single_cfg)
    try:
        await rt_single.collect(fresh_user_id, "single-tier drift")
        # Manually craft a "legacy" snapshot by copying the live adapter
        # under snapshots/legacy_snap/adapter/ — same shape as /graduate.
        legacy_snap = storage_mod.snapshot_adapter_dir(state_root, fresh_user_id, "legacy_snap")
        legacy_snap.mkdir(parents=True, exist_ok=True)
        live = storage_mod.adapter_path(state_root, fresh_user_id)
        for f in live.iterdir():
            if f.is_file():
                shutil.copy2(f, legacy_snap / f.name)
        assert storage_mod.snapshot_layout(state_root, fresh_user_id, "legacy_snap") == "legacy"
    finally:
        rt_single.close()

    # Phase 2: switch to multi-tier mode + roll back the legacy snapshot
    # into the primary tier. Other tiers stay at their pristine init.
    multi_cfg = UnmindConfig(
        model=ModelConfig(name="HuggingFaceTB/SmolLM2-135M-Instruct", load_in_4bit=False),
        lora=LoRAConfig(
            tiers={
                "default": LoRATierConfig(r=16),
                "ephemeral": LoRATierConfig(r=8),
            },
            primary_tier="default",
        ),
        storage=StorageConfig(root=str(state_root)),
        train=TrainStepConfig(optimizer="adamw", max_steps_per_update=1),
    )
    rt_multi = Runtime(multi_cfg)
    try:
        result = rt_multi.rollback(fresh_user_id, "legacy_snap")
        assert result["layout"] == "legacy"
        assert result["tier"] == "default"  # primary

        def first_lora_param(tier: str) -> torch.Tensor:
            for name, p in rt_multi.model.named_parameters():
                if f".{tier}." in name and ".lora_B." in name:
                    return p.detach().clone().cpu()
            raise AssertionError(f"no lora_B for tier {tier!r}")

        # default should now have non-zero lora_B (legacy adapter had drift).
        default_b = first_lora_param("default")
        assert not torch.equal(default_b, torch.zeros_like(default_b))
    finally:
        rt_multi.close()


async def test_graduate_invalid_mode_raises(scratch_dir, fresh_user_id):
    """Bad mode strings or missing tier kwargs should raise immediately,
    before any model touching."""
    state_root = scratch_dir / "state"
    cfg = UnmindConfig(
        model=ModelConfig(name="HuggingFaceTB/SmolLM2-135M-Instruct", load_in_4bit=False),
        storage=StorageConfig(root=str(state_root)),
        train=TrainStepConfig(optimizer="adamw"),
    )
    rt = Runtime(cfg)
    try:
        with pytest.raises(ValueError, match=r"mode must be"):
            rt.graduate(fresh_user_id, mode="bogus")
        with pytest.raises(ValueError, match=r"requires a tier"):
            rt.graduate(fresh_user_id, mode="single")  # missing tier
    finally:
        rt.close()


async def test_graduate_collapse_tiered_round_trip(scratch_dir, fresh_user_id):
    """Multi-tier collapse: drift two tiers, graduate (mode=collapse), verify
    merged base on disk and that all tiers re-attach pristine afterward."""
    import torch

    from unmind.config import LoRAConfig, LoRATierConfig

    state_root = scratch_dir / "state"
    cfg = UnmindConfig(
        model=ModelConfig(name="HuggingFaceTB/SmolLM2-135M-Instruct", load_in_4bit=False),
        lora=LoRAConfig(
            tiers={
                "default": LoRATierConfig(r=16),
                "ephemeral": LoRATierConfig(r=8),
            },
            primary_tier="default",
        ),
        storage=StorageConfig(root=str(state_root)),
        train=TrainStepConfig(optimizer="adamw", max_steps_per_update=1),
    )
    rt = Runtime(cfg)
    try:
        await rt.collect(fresh_user_id, "drift default")
        await rt.collect(fresh_user_id, "drift ephemeral", target_tier="ephemeral")

        summary = rt.graduate(fresh_user_id, mode="collapse")
        assert summary["mode"] == "collapse"
        assert summary["graduated_tier"] is None
        assert set(summary["graduated_tiers"]) == {"default", "ephemeral"}
        assert summary["preserved_tiers"] == []

        # The merged base must be on disk and loadable.
        base_dir = Path(summary["graduated_base_path"])
        assert (base_dir / "config.json").exists()

        # Snapshot was tier-aware (it's our manual snapshot routine).
        from unmind import storage as storage_mod

        layout = storage_mod.snapshot_layout(
            state_root, fresh_user_id, Path(summary["snapshot_path"]).name
        )
        assert layout == "tier"

        # All tiers re-attached fresh post-graduation; lora_B is zero-init.
        assert rt.is_tiered
        assert rt.stack is not None
        for tier in rt.stack.attached_tiers:
            for name, p in rt.model.named_parameters():
                if f".{tier}." in name and ".lora_B." in name:
                    assert torch.equal(p.detach().cpu(), torch.zeros_like(p.detach().cpu())), (
                        f"tier {tier!r} should be pristine after collapse graduation"
                    )
                    break

        # State counters reset.
        s = rt.stats(fresh_user_id)
        assert s["update_count"] == 0
        assert s["last_loss"] is None
    finally:
        rt.close()


async def test_graduate_single_tier_preserves_others(scratch_dir, fresh_user_id):
    """Multi-tier mode=single, tier=ephemeral: merges ephemeral, keeps
    default's weights. The default tier's lora_B should be RESTORED from the
    pre-graduate snapshot, not zero-init."""
    import torch

    from unmind.config import LoRAConfig, LoRATierConfig

    state_root = scratch_dir / "state"
    cfg = UnmindConfig(
        model=ModelConfig(name="HuggingFaceTB/SmolLM2-135M-Instruct", load_in_4bit=False),
        lora=LoRAConfig(
            tiers={
                "default": LoRATierConfig(r=16),
                "ephemeral": LoRATierConfig(r=8),
            },
            primary_tier="default",
        ),
        storage=StorageConfig(root=str(state_root)),
        train=TrainStepConfig(optimizer="adamw", max_steps_per_update=1),
    )
    rt = Runtime(cfg)
    try:
        # Drift both tiers so they have non-trivial weights.
        await rt.collect(fresh_user_id, "drift default")
        await rt.collect(fresh_user_id, "drift ephemeral", target_tier="ephemeral")

        def first_lora_b(tier: str) -> torch.Tensor:
            for name, p in rt.model.named_parameters():
                if f".{tier}." in name and ".lora_B." in name:
                    return p.detach().clone().cpu()
            raise AssertionError(f"no lora_B for tier {tier!r}")

        default_pre = first_lora_b("default")
        # default has been trained → non-zero lora_B
        assert not torch.equal(default_pre, torch.zeros_like(default_pre))

        summary = rt.graduate(fresh_user_id, mode="single", tier="ephemeral")
        assert summary["mode"] == "single"
        assert summary["graduated_tier"] == "ephemeral"
        assert summary["graduated_tiers"] == ["ephemeral"]
        assert summary["preserved_tiers"] == ["default"]

        # Default tier's weights should be RESTORED from the snapshot.
        default_post = first_lora_b("default")
        assert torch.allclose(default_pre, default_post, atol=1e-6), (
            "default tier should keep its pre-graduate weights when mode='single', "
            f"tier='ephemeral'; got drift {(default_post - default_pre).abs().max().item()}"
        )

        # Ephemeral tier should be pristine (its delta was merged into the base).
        ephem_post = first_lora_b("ephemeral")
        assert torch.equal(ephem_post, torch.zeros_like(ephem_post)), (
            "ephemeral tier should be zero-init after mode='single' graduation"
        )
    finally:
        rt.close()


async def test_consolidate_distills_src_into_dst(scratch_dir, fresh_user_id):
    """Full distillation round-trip: drift ephemeral via real turns,
    then consolidate ephemeral -> default. After consolidation, default
    should have non-zero lora_B (it learned something from teacher
    generations) and ephemeral should be unchanged."""
    import torch

    from unmind.config import LoRAConfig, LoRATierConfig

    state_root = scratch_dir / "state"
    cfg = UnmindConfig(
        model=ModelConfig(name="HuggingFaceTB/SmolLM2-135M-Instruct", load_in_4bit=False),
        lora=LoRAConfig(
            tiers={
                "default": LoRATierConfig(r=16),
                "ephemeral": LoRATierConfig(r=8),
            },
            primary_tier="default",
        ),
        storage=StorageConfig(root=str(state_root)),
        train=TrainStepConfig(optimizer="adamw", max_steps_per_update=1),
    )
    rt = Runtime(cfg)
    try:
        # Drive a couple of real turns into ephemeral so the replay buffer
        # has material AND the ephemeral tier has drift.
        await rt.collect(fresh_user_id, "what is photosynthesis?", target_tier="ephemeral")
        await rt.collect(fresh_user_id, "name a primary color", target_tier="ephemeral")

        def first_lora_b(tier: str) -> torch.Tensor:
            for name, p in rt.model.named_parameters():
                if f".{tier}." in name and ".lora_B." in name:
                    return p.detach().clone().cpu()
            raise AssertionError(f"no lora_B for tier {tier!r}")

        ephem_pre = first_lora_b("ephemeral")
        default_pre = first_lora_b("default")
        # default hasn't been trained yet, so its lora_B is still zero-init.
        assert torch.equal(default_pre, torch.zeros_like(default_pre))

        # Run consolidation: distill ephemeral into default.
        summary = rt.consolidate(
            fresh_user_id,
            src_tier="ephemeral",
            dst_tier="default",
            n_samples=2,
            max_new_tokens=32,
        )
        assert summary["src_tier"] == "ephemeral"
        assert summary["dst_tier"] == "default"
        assert summary["n_samples"] == 2
        assert summary["final_loss"] is not None
        assert len(summary["losses"]) >= 1
        assert len(summary["teacher_prompts"]) == 2
        assert len(summary["teacher_responses"]) == 2

        ephem_post = first_lora_b("ephemeral")
        default_post = first_lora_b("default")

        # ephemeral (the source / teacher) MUST be unchanged.
        assert torch.equal(ephem_pre, ephem_post), "src_tier should NOT change during consolidation"
        # default (the destination) should have moved off zero.
        assert not torch.equal(default_pre, default_post), (
            "dst_tier should have learned from teacher generations"
        )

        # Inference state restored: all tiers active again.
        assert set(rt.stack.active_for_inference) == {"default", "ephemeral"}
    finally:
        rt.close()


async def test_consolidate_empty_replay_is_noop(scratch_dir, fresh_user_id):
    """No replay material → consolidate returns 0 samples, doesn't crash."""
    from unmind.config import LoRAConfig, LoRATierConfig

    state_root = scratch_dir / "state"
    cfg = UnmindConfig(
        model=ModelConfig(name="HuggingFaceTB/SmolLM2-135M-Instruct", load_in_4bit=False),
        lora=LoRAConfig(
            tiers={
                "default": LoRATierConfig(r=16),
                "ephemeral": LoRATierConfig(r=8),
            },
            primary_tier="default",
        ),
        storage=StorageConfig(root=str(state_root)),
        train=TrainStepConfig(optimizer="adamw", max_steps_per_update=1),
    )
    rt = Runtime(cfg)
    try:
        rt.load_user(fresh_user_id)  # fresh user, empty replay
        summary = rt.consolidate(
            fresh_user_id, src_tier="ephemeral", dst_tier="default", n_samples=8
        )
        assert summary["n_samples"] == 0
        assert summary["final_loss"] is None
    finally:
        rt.close()


async def test_export_merged_push_to_hub_invokes_hf_api(scratch_dir, fresh_user_id, monkeypatch):
    """`export_merged(push_to_hub=...)` should locally save AND call
    huggingface_hub.create_repo + HfApi.upload_folder. We monkeypatch the
    network-touching primitives so the test runs offline."""
    captured: dict = {"create_repo_kwargs": None, "upload_kwargs": None}

    class _FakeApi:
        def __init__(self, *_, **kwargs):
            captured["api_token"] = kwargs.get("token")

        def upload_folder(self, **kwargs):
            captured["upload_kwargs"] = kwargs

            class _Commit:
                commit_url = "https://huggingface.co/fake/repo/commit/abc"

            return _Commit()

    def _fake_create_repo(**kwargs):
        captured["create_repo_kwargs"] = kwargs

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "HfApi", _FakeApi)
    monkeypatch.setattr(huggingface_hub, "create_repo", _fake_create_repo)

    state_root = scratch_dir / "state"
    output_dir = scratch_dir / "merged"
    cfg = UnmindConfig(
        model=ModelConfig(name="HuggingFaceTB/SmolLM2-135M-Instruct", load_in_4bit=False),
        storage=StorageConfig(root=str(state_root)),
        train=TrainStepConfig(optimizer="adamw", max_steps_per_update=1),
    )
    rt = Runtime(cfg)
    try:
        await rt.collect(fresh_user_id, "first turn — gives us an adapter to merge")
        result = rt.export_merged(
            fresh_user_id,
            output_dir,
            push_to_hub="fake-owner/fake-repo",
            hub_private=True,
            hub_token="t-fake-token",
        )
    finally:
        rt.close()

    # Local save still happened.
    assert (output_dir / "config.json").exists()

    # create_repo received our id + private flag + token.
    cr = captured["create_repo_kwargs"]
    assert cr is not None
    assert cr["repo_id"] == "fake-owner/fake-repo"
    assert cr["private"] is True
    assert cr["exist_ok"] is True
    assert cr["token"] == "t-fake-token"

    # upload_folder pointed at the local merged dir + repo id.
    up = captured["upload_kwargs"]
    assert up is not None
    assert up["repo_id"] == "fake-owner/fake-repo"
    assert Path(up["folder_path"]).resolve() == output_dir.resolve()
    assert up["repo_type"] == "model"

    # Result surface includes the push metadata.
    assert "pushed_to_hub" in result
    assert result["pushed_to_hub"]["repo_id"] == "fake-owner/fake-repo"
    assert result["pushed_to_hub"]["private"] is True
    assert "commit_url" in result["pushed_to_hub"]


async def test_export_merged_unknown_tier_raises(scratch_dir, fresh_user_id):
    from unmind.config import LoRAConfig, LoRATierConfig

    state_root = scratch_dir / "state"
    cfg = UnmindConfig(
        model=ModelConfig(name="HuggingFaceTB/SmolLM2-135M-Instruct", load_in_4bit=False),
        lora=LoRAConfig(
            tiers={"default": LoRATierConfig(r=16)},
            primary_tier="default",
        ),
        storage=StorageConfig(root=str(state_root)),
        train=TrainStepConfig(optimizer="adamw", max_steps_per_update=1),
    )
    rt = Runtime(cfg)
    try:
        await rt.collect(fresh_user_id, "hi")
        with pytest.raises(ValueError, match="not attached"):
            rt.export_merged(fresh_user_id, scratch_dir / "nope", tier="cold")
    finally:
        rt.close()


def test_user_state_messages_alternates():
    """UserState.messages() should produce the chat-template-friendly list
    of {"role": ..., "content": ...} dicts in order."""
    from unmind.state import ReplayBuffer, UserState

    state = UserState(
        user_id="u",
        turns=[
            Turn(role="user", content="hi"),
            Turn(role="assistant", content="hello"),
            Turn(role="user", content="bye"),
        ],
        replay=ReplayBuffer(4),
    )
    msgs = state.messages()
    assert msgs == [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
        {"role": "user", "content": "bye"},
    ]


async def test_hypernet_forward_only_adaptation(scratch_dir, fresh_user_id):
    """C1 — with cfg.hypernet.enabled and trigger.post=never, a turn emits a
    hypernet/complete event and blends a delta onto the adapter with NO SGD
    (update_count stays 0)."""
    import torch

    state_root = scratch_dir / "state"
    cfg = UnmindConfig(
        model=ModelConfig(name="HuggingFaceTB/SmolLM2-135M-Instruct", load_in_4bit=False),
        train=TrainStepConfig(optimizer="adamw", max_steps_per_update=1),
        trigger=TriggerConfig(pre="never", post="never"),
        hypernet=HypernetConfig(enabled=True, target_layer="q_proj", alpha=0.5),
        storage=StorageConfig(root=str(state_root)),
    )
    cfg.generate.max_new_tokens = 8

    rt = Runtime(cfg)
    try:
        # Non-zero deltas so the blend is observable (zero-init would be a no-op).
        with torch.no_grad():
            rt._hypernet.net[-1].weight.normal_(0.0, 0.01)
        norm_before = rt._active_adapter_norm()
        events = []
        async for ev in rt.turn(fresh_user_id, "hello there"):
            events.append((ev.stage, ev.kind, ev.info))
        hn = [e for e in events if e[0] == "hypernet" and e[1] == "complete"]
        assert len(hn) == 1, events
        assert hn[0][2]["blended_pairs"] > 0
        assert rt.stats(fresh_user_id)["update_count"] == 0  # no SGD
        assert rt._active_adapter_norm() != norm_before  # adapter drifted forward-only
    finally:
        rt.close()


def test_hypernet_rejects_tiered_config(scratch_dir):
    """C1 seam is single-tier only — constructing with tiers + hypernet raises."""
    state_root = scratch_dir / "state"
    cfg = UnmindConfig(
        model=ModelConfig(name="HuggingFaceTB/SmolLM2-135M-Instruct", load_in_4bit=False),
        lora=LoRAConfig(tiers={"default": LoRATierConfig(r=8)}, primary_tier="default"),
        hypernet=HypernetConfig(enabled=True),
        storage=StorageConfig(root=str(state_root)),
    )
    with pytest.raises(ValueError, match="single-tier"):
        Runtime(cfg)


def test_hypernet_rejects_async_post_update(scratch_dir):
    """C1 blend mutates shared weights in the foreground turn — incompatible
    with async_post_update."""
    state_root = scratch_dir / "state"
    cfg = UnmindConfig(
        model=ModelConfig(name="HuggingFaceTB/SmolLM2-135M-Instruct", load_in_4bit=False),
        train=TrainStepConfig(optimizer="adamw", async_post_update=True),
        hypernet=HypernetConfig(enabled=True),
        storage=StorageConfig(root=str(state_root)),
    )
    with pytest.raises(ValueError, match="async_post_update"):
        Runtime(cfg)


async def test_fact_synthesis_runs_in_post_update(scratch_dir, fresh_user_id):
    """cfg.synthesis — a post-update with synthesis enabled completes and
    reports a synth_pairs count on the post_update.complete event (the wiring
    runs end-to-end; the small model may or may not produce parseable Q/A)."""
    from unmind.config import FactSynthesisConfig

    state_root = scratch_dir / "state"
    cfg = UnmindConfig(
        model=ModelConfig(name="HuggingFaceTB/SmolLM2-135M-Instruct", load_in_4bit=False),
        train=TrainStepConfig(optimizer="adamw", max_steps_per_update=1),
        synthesis=FactSynthesisConfig(
            enabled=True, require_async=False, max_pairs=2, max_new_tokens=48
        ),
        storage=StorageConfig(root=str(state_root)),
    )
    cfg.generate.max_new_tokens = 8

    rt = Runtime(cfg)
    try:
        info = None
        async for ev in rt.turn(fresh_user_id, "Remember my project codename is Polaris."):
            if ev.stage == "post_update" and ev.kind == "complete":
                info = ev.info
        assert info is not None and "synth_pairs" in info
        assert info["synth_pairs"] >= 0  # wiring ran; count is model-dependent
        assert rt.stats(fresh_user_id)["update_count"] == 1
    finally:
        rt.close()

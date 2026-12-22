"""Pure-python tests for state + adapter persistence.

No model load — these tests only exercise the storage helpers, atomic writes,
adapter-config validation, and optimizer-state round-trip. Fast (<1s total).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from unmind import storage
from unmind.config import LoRAConfig, ReplayConfig
from unmind.state import ReplayBuffer, Turn, UserState

# ---------- save_state / load_state round-trip ----------


def test_save_load_roundtrip(state_root: Path) -> None:
    state = UserState(
        user_id="u1",
        turns=[
            Turn(role="user", content="hi"),
            Turn(role="assistant", content="hello"),
        ],
        replay=ReplayBuffer(8),
        update_count=3,
        last_loss=0.42,
    )
    state.replay.add(state.turns[0], state.turns[1])

    storage.save_state(state_root, state)
    loaded = storage.load_state(state_root, "u1", ReplayConfig(buffer_size=8))

    assert loaded.user_id == "u1"
    assert [t.content for t in loaded.turns] == ["hi", "hello"]
    assert loaded.update_count == 3
    assert loaded.last_loss == pytest.approx(0.42)
    assert len(loaded.replay) == 1


def test_save_load_roundtrip_with_per_tier_replay(state_root: Path) -> None:
    """Per-tier replay buffers should round-trip via storage."""
    from unmind.replay_policy import ReservoirPolicy

    state = UserState(
        user_id="u_tier",
        turns=[Turn(role="user", content="hi"), Turn(role="assistant", content="ok")],
        replay=ReplayBuffer(8),
        update_count=2,
        last_loss=0.3,
    )
    state.replay.add(state.turns[0], state.turns[1], weight=0.5)

    # Add a per-tier buffer with reservoir policy and a distinct entry.
    eph_buf = ReplayBuffer(4, policy=ReservoirPolicy())
    eph_buf.add(
        Turn(role="user", content="ephemeral-only-prompt"),
        Turn(role="assistant", content="ephemeral-only-resp"),
        weight=2.0,
        pinned=True,
    )
    state.tier_replays["ephemeral"] = eph_buf

    storage.save_state(state_root, state)

    # Load back with the matching per-tier config.
    loaded = storage.load_state(
        state_root,
        "u_tier",
        ReplayConfig(buffer_size=8),
        tier_replay_cfgs={"ephemeral": ReplayConfig(buffer_size=4, policy="reservoir")},
    )
    assert len(loaded.replay) == 1
    assert "ephemeral" in loaded.tier_replays
    assert len(loaded.tier_replays["ephemeral"]) == 1
    eph_entries = loaded.tier_replays["ephemeral"].entries()
    assert eph_entries[0].weight == pytest.approx(2.0)
    assert eph_entries[0].pinned is True
    assert eph_entries[0].pair.user_turn.content == "ephemeral-only-prompt"
    assert loaded.tier_replays["ephemeral"].policy_name == "reservoir"


def test_load_missing_user_returns_fresh(state_root: Path) -> None:
    loaded = storage.load_state(state_root, "no-such-user", ReplayConfig(buffer_size=4))
    assert loaded.user_id == "no-such-user"
    assert loaded.turns == []
    assert len(loaded.replay) == 0
    assert loaded.update_count == 0
    assert loaded.last_loss is None


# ---------- adapter shape validation ----------


def _write_fake_adapter_config(state_root: Path, user: str, **fields) -> None:
    """Write a minimal adapter_config.json so validate_adapter_config has something
    to read. Defaults match `LoRAConfig()` so the validator returns clean unless
    `fields` overrides specifically introduce a mismatch.

    We're only testing the validator's logic — actual safetensors aren't needed
    because the validator returns before any tensor copy happens.
    """
    adir = storage.adapter_path(state_root, user)
    adir.mkdir(parents=True, exist_ok=True)
    defaults = LoRAConfig()
    base = {
        "r": defaults.r,
        "lora_alpha": defaults.lora_alpha,
        "lora_dropout": defaults.lora_dropout,
        "target_modules": list(defaults.target_modules),
        "bias": defaults.bias,
        "base_model_name_or_path": "fake/model",
    }
    base.update(fields)
    (adir / "adapter_config.json").write_text(json.dumps(base))


def test_validate_no_adapter_returns_empty(state_root: Path) -> None:
    """No adapter_config.json on disk → empty dict, no raise."""
    out = storage.validate_adapter_config(state_root, "fresh", LoRAConfig())
    assert out == {}


def test_validate_compatible(state_root: Path) -> None:
    _write_fake_adapter_config(state_root, "u")
    out = storage.validate_adapter_config(state_root, "u", LoRAConfig())
    assert out["r"] == LoRAConfig().r
    assert out["lora_alpha"] == LoRAConfig().lora_alpha


def test_validate_hard_mismatch_r(state_root: Path) -> None:
    _write_fake_adapter_config(state_root, "u", r=16)
    with pytest.raises(RuntimeError, match=r"r: saved=16 live=8"):
        storage.validate_adapter_config(state_root, "u", LoRAConfig(r=8))


def test_validate_hard_mismatch_target_modules(state_root: Path) -> None:
    """Saved subset of modules + live default (full set) → set inequality → raise."""
    _write_fake_adapter_config(state_root, "u", target_modules=["q_proj", "v_proj"])
    with pytest.raises(RuntimeError, match=r"target_modules"):
        storage.validate_adapter_config(state_root, "u", LoRAConfig())


def test_validate_target_modules_set_equality(state_root: Path) -> None:
    """Same modules in different order → equal sets → no exception."""
    _write_fake_adapter_config(state_root, "u", target_modules=["v_proj", "q_proj"])
    cfg = LoRAConfig(target_modules=["q_proj", "v_proj"])
    out = storage.validate_adapter_config(state_root, "u", cfg)
    assert "target_modules" in out  # validator returned the parsed dict, no raise


def test_validate_hard_mismatch_bias(state_root: Path) -> None:
    _write_fake_adapter_config(state_root, "u", bias="all")
    with pytest.raises(RuntimeError, match=r"bias"):
        storage.validate_adapter_config(state_root, "u", LoRAConfig(bias="none"))


def test_validate_hard_mismatch_collects_all(state_root: Path) -> None:
    """Multiple hard mismatches should be reported together, not one at a time."""
    _write_fake_adapter_config(state_root, "u", r=8, bias="all")
    cfg = LoRAConfig(r=16, bias="none")
    with pytest.raises(RuntimeError) as excinfo:
        storage.validate_adapter_config(state_root, "u", cfg)
    msg = str(excinfo.value)
    assert "r:" in msg
    assert "bias:" in msg


def test_validate_soft_mismatch_alpha_warns(
    state_root: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """lora_alpha drift logs a warning but does NOT raise."""
    _write_fake_adapter_config(state_root, "u", lora_alpha=32)
    import logging

    with caplog.at_level(logging.WARNING, logger="unmind.storage"):
        out = storage.validate_adapter_config(state_root, "u", LoRAConfig(lora_alpha=64))
    assert out["lora_alpha"] == 32
    assert any("lora_alpha drift" in m for m in caplog.messages)


def test_validate_soft_mismatch_base_model_warns(
    state_root: Path, caplog: pytest.LogCaptureFixture
) -> None:
    _write_fake_adapter_config(state_root, "u", base_model_name_or_path="fake/A")
    import logging

    with caplog.at_level(logging.WARNING, logger="unmind.storage"):
        storage.validate_adapter_config(state_root, "u", LoRAConfig(), expected_base_model="fake/B")
    assert any("base_model drift" in m for m in caplog.messages)


# ---------- optimizer state persistence ----------


def test_save_load_optimizer_state(state_root: Path) -> None:
    """Optimizer state on disk should round-trip via torch.save / torch.load."""
    import torch

    user = "opt_user"
    # Trivial 2-param SGD-style "optimizer state" — we just need any state_dict
    # that round-trips. Real Runtime test below does the real thing.
    p = torch.nn.Parameter(torch.zeros(3))
    opt = torch.optim.AdamW([p], lr=1e-3)
    p.grad = torch.ones_like(p)
    opt.step()  # populate moment buffers

    storage.save_optimizer_state(state_root, user, opt)
    assert storage.optimizer_state_exists(state_root, user)

    sd = storage.load_optimizer_state(state_root, user)
    assert sd is not None
    # Recreate a fresh optimizer and load — should not raise
    p2 = torch.nn.Parameter(torch.zeros(3))
    opt2 = torch.optim.AdamW([p2], lr=1e-3)
    opt2.load_state_dict(sd)


def test_load_optimizer_state_missing_returns_none(state_root: Path) -> None:
    assert storage.load_optimizer_state(state_root, "no-such-user") is None


# ---------- snapshots ----------


def test_list_snapshots_empty_for_unknown_user(state_root: Path) -> None:
    assert storage.list_snapshots(state_root, "no-such-user") == []


def test_list_snapshots_skips_dirs_without_adapter_config(state_root: Path) -> None:
    """A snapshots/ dir with malformed children should be skipped, not crash."""
    snap_root = state_root / "u" / "snapshots"
    (snap_root / "broken").mkdir(parents=True, exist_ok=True)
    # No adapter/adapter_config.json inside — should not appear
    assert storage.list_snapshots(state_root, "u") == []


def test_list_snapshots_returns_descriptors(state_root: Path) -> None:
    """Plant two valid snapshot dirs; both should appear with newest first."""
    user = "u"
    a = storage.snapshot_adapter_dir(state_root, user, "snap_a")
    b = storage.snapshot_adapter_dir(state_root, user, "snap_b")
    a.mkdir(parents=True, exist_ok=True)
    b.mkdir(parents=True, exist_ok=True)
    (a / "adapter_config.json").write_text("{}")
    (b / "adapter_config.json").write_text("{}")
    (a / "adapter_model.safetensors").write_bytes(b"\x00" * 100)
    (b / "adapter_model.safetensors").write_bytes(b"\x00" * 200)

    snaps = storage.list_snapshots(state_root, user)
    names = {s["name"] for s in snaps}
    assert names == {"snap_a", "snap_b"}
    sizes = {s["name"]: s["adapter_size_bytes"] for s in snaps}
    # Each entry should include the safetensors bytes plus the tiny config json
    assert sizes["snap_a"] >= 100
    assert sizes["snap_b"] >= 200


def test_snapshot_layout_detection(state_root: Path) -> None:
    """`snapshot_layout` returns 'tier' / 'legacy' / 'missing' based on
    on-disk shape — used by Runtime.rollback to pick the right path."""
    user = "u"

    # No snapshot yet → missing
    assert storage.snapshot_layout(state_root, user, "no_such") == "missing"

    # Plant a legacy single-tier snapshot
    legacy = storage.snapshot_adapter_dir(state_root, user, "legacy_snap")
    legacy.mkdir(parents=True, exist_ok=True)
    (legacy / "adapter_config.json").write_text("{}")
    assert storage.snapshot_layout(state_root, user, "legacy_snap") == "legacy"

    # Plant a tier-aware snapshot
    tier_dir = storage.snapshot_tier_adapter_dir(state_root, user, "tier_snap", "default")
    tier_dir.mkdir(parents=True, exist_ok=True)
    (tier_dir / "adapter_config.json").write_text("{}")
    assert storage.snapshot_layout(state_root, user, "tier_snap") == "tier"


def test_snapshot_tiers_in_listing(state_root: Path) -> None:
    user = "u"
    name = "multi"
    for tier in ("default", "ephemeral", "cold"):
        d = storage.snapshot_tier_adapter_dir(state_root, user, name, tier)
        d.mkdir(parents=True, exist_ok=True)
        (d / "adapter_config.json").write_text("{}")

    # Plant a malformed dir that should be skipped
    (storage.snapshot_tiers_root(state_root, user, name) / "broken").mkdir()

    tiers = storage.snapshot_tiers_in(state_root, user, name)
    assert tiers == ["cold", "default", "ephemeral"]  # sorted


def test_validate_adapter_config_at_path_based(state_root: Path) -> None:
    """The path-based variant works on arbitrary directories — useful for
    snapshot validation pre-rollback."""
    fake_dir = state_root / "wherever"
    fake_dir.mkdir(parents=True, exist_ok=True)
    (fake_dir / "adapter_config.json").write_text(
        json.dumps(
            {
                "r": 16,
                "lora_alpha": 32,
                "lora_dropout": 0.0,
                "target_modules": list(LoRAConfig().target_modules),
                "bias": "none",
            }
        )
    )
    out = storage.validate_adapter_config_at(fake_dir, LoRAConfig())
    assert out["r"] == 16

    with pytest.raises(RuntimeError, match=r"r: saved=16 live=8"):
        storage.validate_adapter_config_at(fake_dir, LoRAConfig(r=8))

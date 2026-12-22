"""Tests for the standalone adapter_inspect.summarize_adapter_dir.

Synthesizes a tiny safetensors dir and runs the analyzer against it. No
peft / model dependency — these tests stay in the fast lane and exercise
the analysis primitive directly.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from unmind.adapter_inspect import diff_adapter_dirs, summarize_adapter_dir


def _write_fake_adapter(adir: Path, *, r: int = 16, with_bias: bool = False) -> None:
    """Write a minimal valid peft-format adapter directory."""
    adir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "r": r,
        "lora_alpha": 32,
        "lora_dropout": 0.0,
        "target_modules": ["q_proj", "k_proj"],
        "bias": "all" if with_bias else "none",
    }
    (adir / "adapter_config.json").write_text(json.dumps(cfg))

    # Two named tensors with non-trivial Frobenius norm.
    a = torch.randn(r, 16).contiguous()
    b = torch.randn(16, r).contiguous() * 0.5
    save_file(
        {"layers.0.lora_A.weight": a, "layers.0.lora_B.weight": b},
        str(adir / "adapter_model.safetensors"),
    )


def test_summarize_returns_expected_shape(tmp_path):
    adir = tmp_path / "adapter"
    _write_fake_adapter(adir)
    s = summarize_adapter_dir(adir)

    assert s["adapter_path"].endswith("adapter_model.safetensors")
    assert s["saved_config"]["r"] == 16
    assert s["saved_config"]["lora_alpha"] == 32
    assert s["total_tensors"] == 2
    # 16*16 + 16*16 = 512 params total
    assert s["total_params"] == 512
    assert s["frobenius_total"] > 0
    assert len(s["top_layers"]) == 2  # both fit under top_layers default


def test_summarize_top_layers_truncated(tmp_path):
    adir = tmp_path / "adapter"
    _write_fake_adapter(adir)
    s = summarize_adapter_dir(adir, top_layers=1)
    assert len(s["top_layers"]) == 1


def test_summarize_top_layers_zero_yields_empty_list(tmp_path):
    """Edge case used by the tier-roster code path — pass top_layers=0 to get
    just the totals without any layer rows."""
    adir = tmp_path / "adapter"
    _write_fake_adapter(adir)
    s = summarize_adapter_dir(adir, top_layers=0)
    assert s["top_layers"] == []
    assert s["total_tensors"] == 2
    assert s["total_params"] == 512


def test_summarize_includes_singular_values_for_2d(tmp_path):
    adir = tmp_path / "adapter"
    _write_fake_adapter(adir)
    s = summarize_adapter_dir(adir, top_singular=4)
    layer = s["top_layers"][0]
    assert "singular_top" in layer
    assert len(layer["singular_top"]) <= 4
    assert "effective_rank" in layer
    # Effective rank is bounded by min(shape) = 16
    assert 0 < layer["effective_rank"] <= 16


def test_summarize_missing_safetensors_raises(tmp_path):
    adir = tmp_path / "empty"
    adir.mkdir()
    (adir / "adapter_config.json").write_text("{}")
    with pytest.raises(FileNotFoundError, match=r"adapter_model"):
        summarize_adapter_dir(adir)


def test_summarize_missing_config_returns_empty_saved_config(tmp_path):
    """Adapter weights without a config.json are still readable; saved_config
    just has None values."""
    adir = tmp_path / "adapter"
    adir.mkdir()
    a = torch.zeros(2, 2)
    save_file({"x": a}, str(adir / "adapter_model.safetensors"))
    s = summarize_adapter_dir(adir)
    assert s["saved_config"] == {
        "r": None,
        "lora_alpha": None,
        "lora_dropout": None,
        "target_modules": None,
        "bias": None,
    }
    assert s["total_tensors"] == 1


def test_summarize_sort_order_descending_by_frobenius(tmp_path):
    """Ensure top_layers is sorted by Frobenius norm, largest first."""
    adir = tmp_path / "adapter"
    adir.mkdir()
    (adir / "adapter_config.json").write_text("{}")
    # Two tensors with deliberately different norms
    small = torch.zeros(8, 8)
    large = torch.ones(8, 8) * 10
    save_file(
        {"small": small, "large": large},
        str(adir / "adapter_model.safetensors"),
    )
    s = summarize_adapter_dir(adir)
    assert s["top_layers"][0]["key"] == "large"
    assert s["top_layers"][1]["key"] == "small"


# ---------- diff_adapter_dirs ----------


def _save_adapter_with(adir: Path, tensors: dict, *, with_config: bool = True) -> None:
    """Helper: write a peft-format adapter from a dict of named tensors."""
    adir.mkdir(parents=True, exist_ok=True)
    if with_config:
        (adir / "adapter_config.json").write_text(json.dumps({"r": 16}))
    save_file(tensors, str(adir / "adapter_model.safetensors"))


def test_diff_identical_adapters_zero_diff_unit_cosine(tmp_path):
    """Diffing an adapter against itself: total_frob_diff == 0, cos_sim == 1.0."""
    a = tmp_path / "a"
    b = tmp_path / "b"
    t = torch.randn(8, 8)
    _save_adapter_with(a, {"layers.0.lora_A": t})
    _save_adapter_with(b, {"layers.0.lora_A": t.clone()})

    d = diff_adapter_dirs(a, b)
    assert d["total_frob_diff"] == pytest.approx(0.0)
    assert d["mean_cos_sim"] == pytest.approx(1.0)
    assert d["common_keys"] == ["layers.0.lora_A"]
    assert d["a_only_keys"] == []
    assert d["b_only_keys"] == []
    assert d["ratio_diff_to_a"] == pytest.approx(0.0)


def test_diff_orthogonal_adapters_zero_cosine(tmp_path):
    """Two adapters with orthogonal weight vectors should have cos_sim ≈ 0."""
    a = tmp_path / "a"
    b = tmp_path / "b"
    # Construct orthogonal flattened vectors via concat.
    ta = torch.cat([torch.ones(4), torch.zeros(4)]).reshape(4, 2)
    tb = torch.cat([torch.zeros(4), torch.ones(4)]).reshape(4, 2)
    _save_adapter_with(a, {"x": ta})
    _save_adapter_with(b, {"x": tb})

    d = diff_adapter_dirs(a, b)
    assert d["mean_cos_sim"] == pytest.approx(0.0, abs=1e-6)
    # Frobenius diff: ||a - b|| = sqrt(8) since they don't overlap.
    assert d["total_frob_diff"] == pytest.approx(8**0.5)


def test_diff_surfaces_a_only_and_b_only_keys(tmp_path):
    a = tmp_path / "a"
    b = tmp_path / "b"
    common = torch.randn(4, 4)
    _save_adapter_with(a, {"shared": common, "only_a": torch.zeros(2, 2)})
    _save_adapter_with(b, {"shared": common.clone(), "only_b": torch.ones(2, 2)})

    d = diff_adapter_dirs(a, b)
    assert d["common_keys"] == ["shared"]
    assert d["a_only_keys"] == ["only_a"]
    assert d["b_only_keys"] == ["only_b"]
    # Diff over `shared` only — cos_sim==1, frob_diff==0.
    assert d["mean_cos_sim"] == pytest.approx(1.0)


def test_diff_top_layers_sorted_by_frob_diff(tmp_path):
    a = tmp_path / "a"
    b = tmp_path / "b"
    base = torch.zeros(4, 4)
    big_drift = torch.ones(4, 4) * 5
    small_drift = torch.ones(4, 4) * 0.1
    _save_adapter_with(a, {"big": base, "small": base.clone()})
    _save_adapter_with(b, {"big": big_drift, "small": small_drift})

    d = diff_adapter_dirs(a, b)
    assert d["top_layers"][0]["key"] == "big"
    assert d["top_layers"][1]["key"] == "small"
    assert d["top_layers"][0]["frob_diff"] > d["top_layers"][1]["frob_diff"]


def test_diff_handles_shape_mismatch_without_crashing(tmp_path):
    a = tmp_path / "a"
    b = tmp_path / "b"
    _save_adapter_with(a, {"k": torch.randn(4, 4)})
    _save_adapter_with(b, {"k": torch.randn(8, 8)})  # shape mismatch on same key

    d = diff_adapter_dirs(a, b)
    # The mismatched layer surfaces with shape_mismatch=True.
    mismatched = [r for r in d["top_layers"] if r.get("shape_mismatch")]
    assert len(mismatched) == 1
    assert mismatched[0]["key"] == "k"


def test_diff_missing_adapter_file_raises(tmp_path):
    a = tmp_path / "a"
    a.mkdir()
    (a / "adapter_config.json").write_text("{}")
    b = tmp_path / "b"
    _save_adapter_with(b, {"x": torch.zeros(2, 2)})

    with pytest.raises(FileNotFoundError):
        diff_adapter_dirs(a, b)

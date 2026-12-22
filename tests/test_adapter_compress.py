"""Tests for SVD-based LoRA rank compression.

Pure-python: synthesizes small (B, A) pairs with known structure and verifies
the rank-truncation contract:
  - Compressing a rank-k matrix to k preserves it exactly.
  - Compressing past the effective rank of M=B@A loses minimal info.
  - Increasing target rank past the original rank is a no-op.
  - The on-disk dir round-trip writes a usable adapter_config.json + safetensors.
"""

from __future__ import annotations

import json

import pytest
import torch
from safetensors.torch import load_file, save_file

from unmind.adapter_compress import (
    _split_lora_groups,
    compress_adapter_dir,
    compress_adapter_state,
)


def _lora_keys(prefix: str) -> tuple[str, str]:
    return (
        f"base_model.model.{prefix}.lora_A.default.weight",
        f"base_model.model.{prefix}.lora_B.default.weight",
    )


def test_split_lora_groups_pairs_by_prefix():
    a1, b1 = _lora_keys("layer1")
    a2, b2 = _lora_keys("layer2")
    sd = {
        a1: torch.zeros(4, 8),
        b1: torch.zeros(8, 4),
        a2: torch.zeros(4, 8),
        b2: torch.zeros(8, 4),
        "non_lora_key": torch.zeros(2),
    }
    groups, passthrough = _split_lora_groups(sd)
    assert len(groups) == 2
    assert "non_lora_key" in passthrough


def test_compress_state_to_smaller_rank_drops_singular_tail():
    """Construct (B, A) with explicit low-rank structure: top 2 singular
    values are large, remaining are tiny. Compressing to rank=2 should
    yield very small reconstruction error."""
    torch.manual_seed(0)
    out_d, in_d, r = 8, 12, 6
    a_key, b_key = _lora_keys("test")
    # Build B@A with controlled singular spectrum: M = U diag(S) Vt where
    # S has 2 large + 4 tiny entries. Then factor M as B @ A with rank 6
    # but only 2 effective directions.
    u = torch.linalg.qr(torch.randn(out_d, r))[0]
    v = torch.linalg.qr(torch.randn(in_d, r))[0]
    s_vals = torch.tensor([5.0, 4.0, 1e-4, 1e-4, 1e-4, 1e-4])
    m = u * s_vals.unsqueeze(0) @ v.T  # (out, in)
    # Express as B@A with B = U @ diag(S), A = V.T (rank-6 representation).
    big_b = u * s_vals.unsqueeze(0)  # (out, r)
    big_a = v.T  # (r, in)

    sd = {a_key: big_a, b_key: big_b}
    new_sd, info = compress_adapter_state(sd, rank=2)

    new_a = new_sd[a_key].float()
    new_b = new_sd[b_key].float()
    assert new_a.shape == (2, in_d)
    assert new_b.shape == (out_d, 2)

    m_new = new_b @ new_a
    rel_err = float((m - m_new).norm() / m.norm())
    # Compression to rank 2 should drop the tiny tail of singular values.
    assert rel_err < 1e-3, f"rank-2 compression loss too high: {rel_err}"
    assert info["new_rank"] == 2
    assert info["n_layers_compressed"] == 1
    layer_key = next(iter(info["layers"]))
    assert info["layers"][layer_key]["old_rank"] == 6
    assert info["layers"][layer_key]["new_rank"] == 2


def test_compress_to_same_or_higher_rank_is_no_op():
    """Requesting rank >= old_rank should pass through unchanged."""
    torch.manual_seed(1)
    a_key, b_key = _lora_keys("ident")
    a = torch.randn(4, 8)
    b = torch.randn(6, 4)
    sd = {a_key: a, b_key: b}

    # Same rank
    new_sd, info = compress_adapter_state(sd, rank=4)
    assert torch.equal(new_sd[a_key], a)
    assert torch.equal(new_sd[b_key], b)
    assert info["layers"][next(iter(info["layers"]))]["new_rank"] == 4
    assert info["n_layers_compressed"] == 0

    # Higher rank
    new_sd2, info2 = compress_adapter_state(sd, rank=8)
    assert torch.equal(new_sd2[a_key], a)
    assert info2["n_layers_compressed"] == 0


def test_compress_passes_through_non_lora_keys():
    a_key, b_key = _lora_keys("x")
    sd = {
        a_key: torch.randn(2, 4),
        b_key: torch.randn(3, 2),
        "embed_tokens.weight": torch.randn(10, 5),
    }
    new_sd, _ = compress_adapter_state(sd, rank=1)
    assert "embed_tokens.weight" in new_sd
    assert torch.equal(new_sd["embed_tokens.weight"], sd["embed_tokens.weight"])


def test_compress_rank_zero_raises():
    sd = {_lora_keys("x")[0]: torch.zeros(2, 4), _lora_keys("x")[1]: torch.zeros(3, 2)}
    with pytest.raises(ValueError, match="rank must be positive"):
        compress_adapter_state(sd, rank=0)


def test_compress_dir_writes_safetensors_and_updates_config(tmp_path):
    src = tmp_path / "src"
    dst = tmp_path / "dst"
    src.mkdir()
    a_key, b_key = _lora_keys("test")
    a = torch.randn(8, 16)
    b = torch.randn(12, 8)
    save_file({a_key: a, b_key: b}, str(src / "adapter_model.safetensors"))
    (src / "adapter_config.json").write_text(json.dumps({"r": 8, "lora_alpha": 16}))

    info = compress_adapter_dir(src, dst, rank=4)
    assert info["new_rank"] == 4

    # Output safetensors loadable + reduced shape.
    sd = load_file(str(dst / "adapter_model.safetensors"))
    assert sd[a_key].shape == (4, 16)
    assert sd[b_key].shape == (12, 4)

    # adapter_config.json reflects the new r.
    cfg = json.loads((dst / "adapter_config.json").read_text())
    assert cfg["r"] == 4
    assert cfg["lora_alpha"] == 16  # untouched


def test_compress_dir_missing_adapter_raises(tmp_path):
    src = tmp_path / "empty"
    src.mkdir()
    with pytest.raises(FileNotFoundError):
        compress_adapter_dir(src, tmp_path / "out", rank=4)


def test_compress_partial_pair_passes_through(tmp_path):
    """If somehow only one of (lora_A, lora_B) is present, leave both alone."""
    a_key, _ = _lora_keys("orphan")
    sd = {a_key: torch.randn(4, 8)}
    new_sd, info = compress_adapter_state(sd, rank=2)
    assert torch.equal(new_sd[a_key], sd[a_key])
    # Orphan layers don't appear in info["layers"] (no compression happened).
    assert info["n_layers_total"] == 0

"""Tests for hypernet scaffolding.

Pure-python: shape correctness, init behaviour, blend semantics. The
end-to-end "does it improve recall" question is empirical work for a
later iteration once training data exists.
"""

from __future__ import annotations

import pytest
import torch

from unmind.hypernet import (
    Hypernet,
    HypernetSpec,
    blend_lora,
    predict_lora_pair,
)

# ---------- HypernetSpec ----------


def test_hypernet_spec_output_dim():
    spec = HypernetSpec(
        target_layer="q_proj",
        embedding_dim=512,
        in_dim=2048,
        out_dim=2048,
        rank=8,
    )
    # rank * (in + out) = 8 * 4096 = 32768
    assert spec.output_dim == 8 * (2048 + 2048)


# ---------- Hypernet construction + forward ----------


def test_hypernet_zero_init_predicts_zero():
    """Zero-initialized final layer → forward returns all zeros at construction."""
    spec = HypernetSpec(
        target_layer="q",
        embedding_dim=16,
        in_dim=32,
        out_dim=32,
        rank=4,
    )
    net = Hypernet(spec)
    inp = torch.randn(16)
    out = net(inp)
    assert out.shape == (spec.output_dim,)
    assert torch.allclose(out, torch.zeros_like(out))


def test_hypernet_forward_matches_output_dim():
    spec = HypernetSpec(
        target_layer="q",
        embedding_dim=8,
        in_dim=4,
        out_dim=4,
        rank=2,
    )
    net = Hypernet(spec)
    out = net(torch.randn(8))
    assert out.numel() == spec.output_dim


def test_hypernet_rejects_wrong_input_dim():
    spec = HypernetSpec(
        target_layer="q",
        embedding_dim=16,
        in_dim=4,
        out_dim=4,
        rank=2,
    )
    net = Hypernet(spec)
    with pytest.raises(ValueError, match="last dim must be"):
        net(torch.randn(8))


def test_hypernet_num_parameters_positive():
    spec = HypernetSpec(
        target_layer="q",
        embedding_dim=16,
        in_dim=64,
        out_dim=64,
        rank=4,
        hidden_dim=32,
    )
    net = Hypernet(spec)
    assert net.num_parameters() > 0


# ---------- predict_lora_pair ----------


def test_predict_returns_correct_shapes():
    spec = HypernetSpec(
        target_layer="q",
        embedding_dim=8,
        in_dim=12,
        out_dim=20,
        rank=4,
    )
    net = Hypernet(spec)
    a, b = predict_lora_pair(net, torch.randn(8))
    assert a.shape == (4, 12)  # (rank, in_dim)
    assert b.shape == (20, 4)  # (out_dim, rank)


def test_predict_with_batch_takes_first_sample():
    """Higher-dim input → predict drops the leading batch dim."""
    spec = HypernetSpec(
        target_layer="q",
        embedding_dim=8,
        in_dim=4,
        out_dim=4,
        rank=2,
    )
    net = Hypernet(spec)
    batch = torch.randn(3, 8)
    a, b = predict_lora_pair(net, batch)
    assert a.shape == (2, 4)
    assert b.shape == (4, 2)


def test_predict_zero_init_is_zero_pair():
    spec = HypernetSpec(
        target_layer="q",
        embedding_dim=8,
        in_dim=4,
        out_dim=4,
        rank=2,
    )
    net = Hypernet(spec)
    a, b = predict_lora_pair(net, torch.randn(8))
    assert torch.allclose(a, torch.zeros_like(a))
    assert torch.allclose(b, torch.zeros_like(b))


# ---------- blend_lora ----------


def _make_lora_state_dict(layer: str, in_dim: int, out_dim: int, rank: int):
    return {
        f"base_model.model.{layer}.lora_A.default.weight": torch.zeros(rank, in_dim),
        f"base_model.model.{layer}.lora_B.default.weight": torch.zeros(out_dim, rank),
    }


def test_blend_adds_deltas_to_matching_keys():
    sd = _make_lora_state_dict("q_proj", in_dim=4, out_dim=4, rank=2)
    delta_a = torch.ones(2, 4)
    delta_b = torch.ones(4, 2)
    out = blend_lora(sd, "q_proj", delta_a, delta_b, alpha=0.5)

    a_key = "base_model.model.q_proj.lora_A.default.weight"
    b_key = "base_model.model.q_proj.lora_B.default.weight"
    # 0 + 0.5 * 1 = 0.5 everywhere
    assert torch.allclose(out[a_key], torch.full((2, 4), 0.5))
    assert torch.allclose(out[b_key], torch.full((4, 2), 0.5))


def test_blend_does_not_mutate_input():
    sd = _make_lora_state_dict("q_proj", 4, 4, 2)
    snapshot_a = sd["base_model.model.q_proj.lora_A.default.weight"].clone()
    blend_lora(sd, "q_proj", torch.ones(2, 4), torch.ones(4, 2), alpha=1.0)
    assert torch.equal(sd["base_model.model.q_proj.lora_A.default.weight"], snapshot_a)


def test_blend_skips_non_matching_layers():
    sd = _make_lora_state_dict("v_proj", 4, 4, 2)  # NOT q_proj
    delta_a = torch.ones(2, 4)
    delta_b = torch.ones(4, 2)
    out = blend_lora(sd, "q_proj", delta_a, delta_b)
    # Nothing should have changed since the substring doesn't match.
    a_key = "base_model.model.v_proj.lora_A.default.weight"
    assert torch.equal(out[a_key], sd[a_key])


def test_blend_skips_shape_mismatched_layers():
    sd = _make_lora_state_dict("q_proj", 4, 4, 2)
    # Wrong-shape delta — should be silently skipped, not raise.
    out = blend_lora(sd, "q_proj", torch.ones(8, 8), torch.ones(8, 8))
    a_key = "base_model.model.q_proj.lora_A.default.weight"
    # Original (zero) preserved.
    assert torch.equal(out[a_key], sd[a_key])


def test_blend_alpha_zero_returns_unchanged():
    sd = {
        "base_model.model.q_proj.lora_A.default.weight": torch.full((2, 4), 7.0),
        "base_model.model.q_proj.lora_B.default.weight": torch.full((4, 2), -3.0),
    }
    out = blend_lora(sd, "q_proj", torch.ones(2, 4), torch.ones(4, 2), alpha=0.0)
    a_key = "base_model.model.q_proj.lora_A.default.weight"
    b_key = "base_model.model.q_proj.lora_B.default.weight"
    assert torch.allclose(out[a_key], torch.full((2, 4), 7.0))
    assert torch.allclose(out[b_key], torch.full((4, 2), -3.0))

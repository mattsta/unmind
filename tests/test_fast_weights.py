"""Tests for the FastWeightLayer.

The Hebbian outer-product math is mechanically verifiable. We cover:
  - Construction validation.
  - Single-token write/read round-trip.
  - Batched write semantics.
  - Decay behaviour.
  - reset() actually clears.
  - Linear-attention-style retrieval property: write(k_i, v_i)
    accumulates such that read(k_j) ≈ Σ_i v_i * <k_j, k_i>.
"""

from __future__ import annotations

import pytest
import torch

from unmind.fast_weights import FastWeightLayer

# ---------- construction validation ----------


def test_construct_zero_dim_raises():
    with pytest.raises(ValueError, match="positive"):
        FastWeightLayer(out_dim=0, key_dim=4)
    with pytest.raises(ValueError, match="positive"):
        FastWeightLayer(out_dim=4, key_dim=0)


def test_construct_invalid_decay_raises():
    with pytest.raises(ValueError, match="decay"):
        FastWeightLayer(out_dim=4, key_dim=4, decay=-0.1)
    with pytest.raises(ValueError, match="decay"):
        FastWeightLayer(out_dim=4, key_dim=4, decay=1.0)


def test_initial_memory_is_zero():
    layer = FastWeightLayer(out_dim=4, key_dim=4)
    assert torch.allclose(layer.memory, torch.zeros(4, 4))


# ---------- write / read math ----------


def test_single_write_outer_product():
    """write(k=[1,0], v=[1,2,3]) → M = [[1,0],[2,0],[3,0]]"""
    layer = FastWeightLayer(out_dim=3, key_dim=2)
    k = torch.tensor([1.0, 0.0])
    v = torch.tensor([1.0, 2.0, 3.0])
    layer.write(k, v)
    expected = torch.tensor([[1.0, 0.0], [2.0, 0.0], [3.0, 0.0]])
    assert torch.allclose(layer.memory, expected)


def test_read_with_orthogonal_key_recovers_value():
    """If we write (k, v) and read with the same k (orthonormal), we get v * |k|^2."""
    layer = FastWeightLayer(out_dim=3, key_dim=2)
    k = torch.tensor([1.0, 0.0])  # unit vector
    v = torch.tensor([1.0, 2.0, 3.0])
    layer.write(k, v)
    out = layer.read(k)
    # M @ k = v * (k · k) = v * 1.0 = v
    assert torch.allclose(out, v)


def test_read_with_orthogonal_unrelated_key_returns_zero():
    layer = FastWeightLayer(out_dim=3, key_dim=2)
    layer.write(torch.tensor([1.0, 0.0]), torch.tensor([1.0, 2.0, 3.0]))
    out = layer.read(torch.tensor([0.0, 1.0]))  # orthogonal to the written key
    assert torch.allclose(out, torch.zeros(3))


def test_two_writes_accumulate():
    layer = FastWeightLayer(out_dim=2, key_dim=2)
    layer.write(torch.tensor([1.0, 0.0]), torch.tensor([1.0, 0.0]))
    layer.write(torch.tensor([0.0, 1.0]), torch.tensor([0.0, 1.0]))
    # M = [[1, 0], [0, 1]] — identity in this basis.
    assert torch.allclose(layer.memory, torch.eye(2))
    # Reading with (1, 1) → (1, 1) (the sum of stored values).
    out = layer.read(torch.tensor([1.0, 1.0]))
    assert torch.allclose(out, torch.tensor([1.0, 1.0]))


# ---------- decay ----------


def test_decay_attenuates_old_writes():
    layer = FastWeightLayer(out_dim=2, key_dim=2, decay=0.5)
    k = torch.tensor([1.0, 0.0])
    v = torch.tensor([1.0, 0.0])
    layer.write(k, v)  # M = [[1,0],[0,0]]
    # After this write, M = [[1, 0], [0, 0]].
    layer.write(torch.tensor([0.0, 1.0]), torch.tensor([0.0, 1.0]))
    # M should have decayed the (0,0) by 0.5 then added the new outer product.
    # M = 0.5 * [[1,0],[0,0]] + [[0,0],[0,1]] = [[0.5, 0], [0, 1]]
    assert torch.allclose(layer.memory, torch.tensor([[0.5, 0.0], [0.0, 1.0]]))


# ---------- reset ----------


def test_reset_zeroes_memory():
    layer = FastWeightLayer(out_dim=2, key_dim=2)
    layer.write(torch.tensor([1.0, 0.0]), torch.tensor([1.0, 0.0]))
    layer.reset()
    assert torch.allclose(layer.memory, torch.zeros(2, 2))


# ---------- batched ----------


def test_batched_write_sums_outer_products():
    """Writing a batch is equivalent to summing the per-row outer products."""
    layer = FastWeightLayer(out_dim=2, key_dim=2)
    k_batch = torch.tensor([[1.0, 0.0], [0.0, 1.0]])  # 2 rows
    v_batch = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    layer.write(k_batch, v_batch)
    # Equivalent to: write([1,0],[1,0]) + write([0,1],[0,1]) = identity
    assert torch.allclose(layer.memory, torch.eye(2))


def test_batched_read_returns_batch():
    layer = FastWeightLayer(out_dim=2, key_dim=2)
    layer.write(torch.tensor([1.0, 0.0]), torch.tensor([1.0, 1.0]))
    queries = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    out = layer.read(queries)
    # First row: M @ (1,0) = (1,1). Second row: M @ (0,1) = (0,0).
    assert torch.allclose(out, torch.tensor([[1.0, 1.0], [0.0, 0.0]]))


# ---------- shape validation ----------


def test_write_wrong_key_dim_raises():
    layer = FastWeightLayer(out_dim=2, key_dim=4)
    with pytest.raises(ValueError, match="key last dim"):
        layer.write(torch.zeros(3), torch.zeros(2))


def test_write_wrong_value_dim_raises():
    layer = FastWeightLayer(out_dim=4, key_dim=2)
    with pytest.raises(ValueError, match="value last dim"):
        layer.write(torch.zeros(2), torch.zeros(3))


def test_read_wrong_query_dim_raises():
    layer = FastWeightLayer(out_dim=2, key_dim=4)
    with pytest.raises(ValueError, match="query last dim"):
        layer.read(torch.zeros(3))


# ---------- forward shorthand ----------


def test_forward_read_only_no_write():
    layer = FastWeightLayer(out_dim=2, key_dim=2)
    layer.write(torch.tensor([1.0, 0.0]), torch.tensor([1.0, 0.0]))
    snapshot = layer.memory.clone()
    out = layer(torch.tensor([1.0, 0.0]))  # no key/value → read only
    assert torch.allclose(layer.memory, snapshot)  # unchanged
    assert torch.allclose(out, torch.tensor([1.0, 0.0]))


def test_forward_with_kv_writes_then_reads():
    layer = FastWeightLayer(out_dim=2, key_dim=2)
    out = layer(
        torch.tensor([1.0, 0.0]),
        key=torch.tensor([1.0, 0.0]),
        value=torch.tensor([3.0, 0.0]),
    )
    # After write, M = [[3,0],[0,0]]. Read with (1,0) → (3, 0).
    assert torch.allclose(out, torch.tensor([3.0, 0.0]))


def test_forward_partial_kv_raises():
    layer = FastWeightLayer(out_dim=2, key_dim=2)
    with pytest.raises(ValueError, match="provide both"):
        layer(torch.zeros(2), key=torch.zeros(2))
    with pytest.raises(ValueError, match="provide both"):
        layer(torch.zeros(2), value=torch.zeros(2))


# ---------- linear-attention property ----------


def test_linear_attention_associative_recall():
    """Write {(k_i, v_i)} pairs; reading with k_j retrieves
    Σ_i v_i * <k_j, k_i>. With orthonormal keys this collapses to
    exact retrieval of v_j."""
    layer = FastWeightLayer(out_dim=4, key_dim=4)
    keys = torch.eye(4)  # 4 orthonormal basis vectors
    values = torch.tensor(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 2.0, 0.0, 0.0],
            [0.0, 0.0, 3.0, 0.0],
            [0.0, 0.0, 0.0, 4.0],
        ]
    )
    for k, v in zip(keys, values, strict=True):
        layer.write(k, v)
    # Reading each key recovers its paired value.
    for i in range(4):
        out = layer.read(keys[i])
        assert torch.allclose(out, values[i])

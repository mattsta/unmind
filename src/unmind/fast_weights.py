"""Fast-weight modulation.

A per-instance memory matrix `M` that updates Hebbian-style as the model
reads context, then modulates the model's output via `read(query)`. The
classical Schmidhuber 1992 fast-weight controller, in modern form. Also
the kernel-trick foundation underneath linear attention (Katharopoulos et
al. 2020).

Algorithm (per-token):

  write(k, v):      M = M + alpha * outer(v, k)   (Hebbian)
  read(q) -> y:     y = M @ q

Properties of this layer:

  - **No backprop required to update memory.** Writes happen during the
    forward pass, mutating the buffer in place. The model "remembers" by
    accumulating outer products, not by SGD on weights.
  - **Bounded memory.** M is a fixed (out_dim, key_dim) matrix; it does
    NOT grow with sequence length. That's the property that distinguishes
    fast-weight memory from raw KV cache.
  - **Resetable.** `reset()` zeros the memory — call between turns when
    you want a fresh start. Default behaviour is to persist across calls.

This module ships the **standalone layer** + tests of its math. Integration
into a transformer (inserting it after attention layers) is a separate
job that requires backend hooks; the layer itself is reusable as a building
block in any architecture.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn


class FastWeightLayer(nn.Module):
    """Outer-product fast-weight memory `M` of shape `(out_dim, key_dim)`.

    Use:

        layer = FastWeightLayer(out_dim=64, key_dim=32, alpha=1.0)
        layer.write(key, value)        # mutates M in-place
        y = layer.read(query)          # reads y = M @ q

    Or in one shot:

        y = layer(query, key, value)   # write then read
        y_no_write = layer(query)      # read only — common at eval

    `M` is stored as a non-trainable buffer (registered via
    `register_buffer`), so it moves with `.to(device)` but isn't updated by
    optimizers. If you DO want learnable fast weights, subclass and
    convert to `nn.Parameter`.

    Decay: each `write` optionally damps M by `(1 - decay)` before adding
    the new outer product. With decay=0 (default) the memory is purely
    cumulative; with decay > 0 the layer slowly forgets older content.
    """

    def __init__(
        self,
        out_dim: int,
        key_dim: int,
        *,
        alpha: float = 1.0,
        decay: float = 0.0,
    ):
        super().__init__()
        if out_dim <= 0 or key_dim <= 0:
            raise ValueError(f"out_dim and key_dim must be positive, got {out_dim}, {key_dim}")
        if not (0.0 <= decay < 1.0):
            raise ValueError(f"decay must be in [0, 1), got {decay}")
        self.out_dim = out_dim
        self.key_dim = key_dim
        self.alpha = alpha
        self.decay = decay
        # Fast weight memory — NOT a Parameter; mutated during forward.
        self.register_buffer("memory", torch.zeros(out_dim, key_dim))

    def reset(self) -> None:
        """Zero the memory. Call between conversational turns / sessions."""
        self.memory.zero_()

    def write(self, key: Tensor, value: Tensor) -> None:
        """Hebbian update: `M = (1 - decay) * M + alpha * outer(value, key)`.

        Both `key` and `value` may be 1-D `(key_dim,)` / `(out_dim,)` for
        a single token, or 2-D for a batch — in the batch case the outer
        product is summed across the batch dimension (one consolidated
        write).
        """
        if key.shape[-1] != self.key_dim:
            raise ValueError(f"key last dim must be {self.key_dim}, got {key.shape[-1]}")
        if value.shape[-1] != self.out_dim:
            raise ValueError(f"value last dim must be {self.out_dim}, got {value.shape[-1]}")
        if self.decay > 0:
            self.memory.mul_(1.0 - self.decay)
        if key.dim() == 1 and value.dim() == 1:
            self.memory.add_(self.alpha * torch.outer(value, key))
            return
        # Batched: sum the outer products across the batch.
        # k: (B, key_dim), v: (B, out_dim) → delta: (out_dim, key_dim)
        if key.dim() != 2 or value.dim() != 2 or key.shape[0] != value.shape[0]:
            raise ValueError(
                f"key/value shapes incompatible: key={tuple(key.shape)}, value={tuple(value.shape)}"
            )
        delta = value.transpose(0, 1) @ key  # (out, B) @ (B, key) → (out, key)
        self.memory.add_(self.alpha * delta)

    def read(self, query: Tensor) -> Tensor:
        """Retrieve: `y = M @ q`. Supports 1-D or batched queries.

        Shapes:
          - query (key_dim,)         → output (out_dim,)
          - query (B, key_dim)       → output (B, out_dim)
          - query (..., key_dim)     → output (..., out_dim)
        """
        if query.shape[-1] != self.key_dim:
            raise ValueError(f"query last dim must be {self.key_dim}, got {query.shape[-1]}")
        return query @ self.memory.transpose(0, 1)

    def forward(
        self,
        query: Tensor,
        key: Tensor | None = None,
        value: Tensor | None = None,
    ) -> Tensor:
        """One-shot read with optional preceding write.

        - `forward(query)`: read only. Use at eval / inference time when
          the memory has been pre-populated.
        - `forward(query, key, value)`: write then read.
        """
        if (key is None) ^ (value is None):
            raise ValueError("provide both `key` and `value`, or neither")
        if key is not None and value is not None:
            self.write(key, value)
        return self.read(query)

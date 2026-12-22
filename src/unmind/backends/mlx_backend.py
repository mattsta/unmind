"""MLX backend — recognized seam; training path not yet wired.

MLX (Apple's array framework) is the natural fast path for LoRA on Apple
Silicon. It is registered in the `BackendRegistry` with a real `can_load`
probe (Apple Silicon + `mlx` installed), but its training engine is NOT yet
implemented: unmind's per-turn SGD, response-masked loss, optimizer-state
persistence, peft `state_dict` / `merge_adapter`, and the AdapterStack all run
against torch + peft, *outside* the `Backend` protocol. A real MLX backend
therefore needs a parallel training engine (built on `mlx-lm`'s LoRA
primitives), not a drop-in model swap.

Until that lands, constructing this backend raises a clear, actionable error.
Use `cfg.backend.kind="hf"` on Apple Silicon (transformers + peft on MPS). See
docs/EXTENDING.md recipe 2 for what implementing the MLX training path entails.
"""

from __future__ import annotations

from unmind.config import UnmindConfig


class MLXBackend:
    kind = "mlx"

    def __init__(self, cfg: UnmindConfig):
        raise NotImplementedError(
            "The MLX backend is recognized but its training path is not yet "
            "wired — unmind's training/loss/optimizer/state layers are torch + "
            "peft based and live outside the Backend protocol, so MLX needs a "
            "parallel training engine (a dedicated effort, see "
            "docs/EXTENDING.md recipe 2). On Apple Silicon use "
            "cfg.backend.kind='hf' (transformers + peft on MPS)."
        )

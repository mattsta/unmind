"""Single TTT update step + optimizer factory."""

import math

import torch
from torch.optim import AdamW, Optimizer

from .config import TrainStepConfig
from .losses import TrainBatch


def make_optimizer(model, cfg: TrainStepConfig) -> Optimizer:
    trainable = [p for p in model.parameters() if p.requires_grad]
    if cfg.optimizer == "adamw_8bit" and torch.cuda.is_available():
        try:
            import bitsandbytes as bnb

            return bnb.optim.AdamW8bit(
                trainable,
                lr=cfg.learning_rate,
                weight_decay=cfg.weight_decay,
            )
        except ImportError:
            pass
    return AdamW(trainable, lr=cfg.learning_rate, weight_decay=cfg.weight_decay)


def _optimize(
    model, optimizer: Optimizer, batch: TrainBatch, grad_clip: float, *, ascend: bool
) -> float:
    """Shared forward + backward + optimizer step. Returns the forward loss.

    If the loss or the gradient norm is non-finite the optimizer step is SKIPPED:
    applying it would write NaN into both the adapter and the Adam moments, and
    the next save would make that permanent. The non-finite value is returned so
    `DriftMonitor` can report it.
    """
    model.train()
    optimizer.zero_grad(set_to_none=True)
    out = model(
        input_ids=batch.input_ids,
        attention_mask=batch.attention_mask,
        labels=batch.labels,
    )
    loss = out.loss
    value = float(loss.detach().float().item())
    if not math.isfinite(value):
        return value
    (-loss if ascend else loss).backward()
    # max_norm=inf computes the norm without clipping (grad_clip=0 disables it).
    norm = torch.nn.utils.clip_grad_norm_(
        [p for p in model.parameters() if p.requires_grad],
        grad_clip if grad_clip > 0 else math.inf,
    )
    if not math.isfinite(float(norm)):
        optimizer.zero_grad(set_to_none=True)
        return math.nan
    optimizer.step()
    return value


def step(model, optimizer: Optimizer, batch: TrainBatch, grad_clip: float) -> float:
    """One gradient-descent step. Returns the scalar loss (non-finite = skipped)."""
    return _optimize(model, optimizer, batch, grad_clip, ascend=False)


def update(
    model,
    optimizer: Optimizer,
    batch: TrainBatch,
    cfg: TrainStepConfig,
) -> list[float]:
    """Take `max_steps_per_update` SGD steps on `batch`. Returns per-step losses."""
    losses: list[float] = []
    for _ in range(cfg.max_steps_per_update):
        losses.append(step(model, optimizer, batch, cfg.grad_clip))
        if not math.isfinite(losses[-1]):
            break  # same batch + unchanged weights would fail identically
    return losses


def step_ascent(model, optimizer: Optimizer, batch: TrainBatch, grad_clip: float) -> float:
    """One gradient-ASCENT step: backward of `-loss` to INCREASE the loss.

    Used by `unlearn` to undo a specific (prompt, response)'s contribution
    to adapter weights. The returned scalar is the FORWARD loss (positive
    cross-entropy), not the negated value — so callers can compare against
    their starting loss directly.
    """
    return _optimize(model, optimizer, batch, grad_clip, ascend=True)

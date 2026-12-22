"""Hierarchical LoRA adapter stack.

The single-adapter mode treats the per-user LoRA as one homogeneous
weight set. This module decouples drift across multiple time scales:

    ephemeral  per-conversation, high LR, large rank, discarded at session end
    warm       per-user, low LR, persistent
    cold       per-tenant or per-cohort, very low LR, batched offline

All active tiers are SUMMED at the forward pass (peft's multi-adapter mode
with default weight 1.0 each), so inference reflects the union of learning
across tiers. Updates target exactly one tier at a time — `train_tier(name)`
calls `set_adapter(name)` so only that tier's params have `requires_grad`.

This module is additive: it does NOT replace the single-adapter Runtime path.
Runtime opts in via `cfg.lora.tiers`. When `tiers` is None (the default),
behavior is unchanged — backward compatible.

Design constraints we honor:

- peft `set_adapter(name)` activates a single tier for both forward and
  training. `set_adapter([n1, n2, ...])` activates a list for forward,
  with all tiers contributing additively. We use the list form for
  inference and the single-name form for training.
- `save_pretrained(path)` saves the *currently active* adapter only. To
  save a specific tier we briefly set it active, save, restore prior
  state. The save/load pattern is reentrant.
- A clean call to `train_tier` followed by `set_inference_active` is the
  canonical "did one update, now go inference" handshake. Runtime owns
  this lifecycle.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .storage import write_adapter_dir


@dataclass
class TierLoRAConfig:
    """Per-tier LoRA hyperparameters.

    Mirrors the surface of `LoRAConfig` but per-tier. Different tiers can
    have different ranks, learning-rate scales (handled at the optimizer
    level), and target modules — though usually target_modules match across
    tiers so they truly stack on the same projections.
    """

    r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.0
    target_modules: list[str] = field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )
    bias: str = "none"


@dataclass
class TierSpec:
    """Declarative per-tier config used by AdapterStack."""

    name: str
    lora: TierLoRAConfig = field(default_factory=TierLoRAConfig)
    # Inference-time additive weight. peft default is 1.0 — usually fine.
    inference_weight: float = 1.0


class AdapterStack:
    """Manages multiple named LoRA adapters on a single peft model.

    Holds a reference to a peft-wrapped model that already has its FIRST
    adapter attached (the one Runtime created). Subsequent tiers are added
    via `add_tier`. Training and inference modes are controlled via
    `train_tier` and `set_inference_active`.

    Not thread-safe. Single Runtime owns the model, single thread updates.
    """

    def __init__(
        self,
        model: Any,
        tiers: list[TierSpec],
        primary_tier: str,
    ) -> None:
        """Wrap an existing peft model with hierarchical-tier semantics.

        Args:
            model: a peft-wrapped causal LM. Must already have the
                `primary_tier` adapter attached (peft assigns the name
                "default" at construction; Runtime should rename or pass
                `primary_tier="default"`).
            tiers: ordered list of tier specs. The first tier whose name
                matches `primary_tier` is treated as already-attached.
                Other tiers are added via `model.add_adapter`.
            primary_tier: name of the tier already attached to `model`.
        """
        self.model = model
        self._specs = {t.name: t for t in tiers}
        if primary_tier not in self._specs:
            raise ValueError(
                f"primary_tier {primary_tier!r} not in tier list {[t.name for t in tiers]}"
            )
        self._primary = primary_tier
        self._attached: set[str] = {primary_tier}
        self._active_for_inference: list[str] = [primary_tier]
        self._active_for_training: str | None = None

    # ---------- attachment ----------

    def attach_remaining(self) -> None:
        """Attach all tiers that aren't already on the model.

        Called once after construction. Safe to call multiple times — it
        only adds tiers not already attached.
        """
        from peft import LoraConfig

        for name, spec in self._specs.items():
            if name in self._attached:
                continue
            cfg = LoraConfig(
                r=spec.lora.r,
                lora_alpha=spec.lora.lora_alpha,
                lora_dropout=spec.lora.lora_dropout,
                target_modules=spec.lora.target_modules,
                bias=spec.lora.bias,
                task_type="CAUSAL_LM",
            )
            self.model.add_adapter(name, cfg)
            self._attached.add(name)

    # ---------- mode switching ----------

    def _set_active(self, names: list[str] | str) -> None:
        """Dispatch set_adapter through the right peft method.

        peft's `PeftModel.set_adapter(name)` only accepts a single string.
        For multi-adapter activation we go through the `LoraModel` (which
        is `peft_model.base_model`) — its `set_adapter` accepts list[str]
        and activates them all summed at the forward pass. We use the
        single-string `PeftModel.set_adapter` for training to inherit its
        `requires_grad` bookkeeping.
        """
        if isinstance(names, str):
            self.model.set_adapter(names)
            return
        if len(names) == 1:
            self.model.set_adapter(names[0])
            return
        # Multi-adapter inference path — LoraModel-level set_adapter.
        self.model.base_model.set_adapter(list(names))

    def set_inference_active(self, names: list[str] | None = None) -> None:
        """Activate one or more tiers for the forward pass.

        peft sums the active LoRA contributions. Each tier's contribution is
        scaled by `(lora_alpha / r) * inference_weight` — we apply the
        `inference_weight` multiplier directly to the peft layer scaling so a
        tier configured with `inference_weight != 1.0` actually changes the
        forward output (it was previously a silent no-op). `None`
        means "all attached tiers in spec order".

        We track the active list in `_active_for_inference` so callers can
        reason about state and `save_tier` can restore prior active state.
        """
        if names is None:
            names = [n for n in self._specs if n in self._attached]
        unknown = [n for n in names if n not in self._attached]
        if unknown:
            raise ValueError(f"unknown / unattached tiers: {unknown}")
        self._set_active(list(names))
        self._active_for_inference = list(names)
        self._active_for_training = None
        for name in names:
            self._apply_scaling(name, self._specs[name].inference_weight)

    def train_tier(self, name: str) -> None:
        """Make exactly one tier trainable; freeze all others.

        Call before each update step. peft's `PeftModel.set_adapter(name)`
        activates the named adapter for forward and sets
        `requires_grad=True` on its params; other adapters get
        `requires_grad=False`.

        `inference_weight` is a FORWARD-only knob: training uses the natural
        `lora_alpha / r` scaling so gradients are not distorted by it, so we
        reset this tier's scaling before the update.
        """
        if name not in self._attached:
            raise ValueError(f"unknown / unattached tier: {name!r}")
        self._set_active(name)
        self._active_for_training = name
        self._active_for_inference = [name]
        self._apply_scaling(name, 1.0)

    def _apply_scaling(self, name: str, weight: float) -> None:
        """Set tier `name`'s peft layer scaling to `(lora_alpha / r) * weight`.

        peft initialises each LoRA layer's `scaling[name]` to `lora_alpha / r`;
        we multiply by `weight` so `inference_weight` is honoured at the
        forward pass. `weight == 1.0` restores the natural scaling. Idempotent.
        """
        spec = self._specs.get(name)
        if spec is None:
            return
        base = spec.lora.lora_alpha / spec.lora.r
        target = base * weight
        for module in self.model.modules():
            scaling = getattr(module, "scaling", None)
            if isinstance(scaling, dict) and name in scaling:
                scaling[name] = target

    # ---------- save / load ----------

    def save_tier(self, name: str, path: str | Path) -> None:
        """Save one tier's weights to `path` (peft format, single-adapter layout).

        Saved layout: `path/adapter_config.json`, `path/adapter_model.safetensors`.
        `storage.write_adapter_dir` guarantees that layout (peft nests non-default
        adapters) and makes the write crash-safe.

        Reentrant: restores the prior active adapter list after saving so
        callers don't have to track it themselves.
        """
        if name not in self._attached:
            raise ValueError(f"unknown / unattached tier: {name!r}")
        prior_inference = list(self._active_for_inference)
        prior_training = self._active_for_training

        self._set_active(name)
        write_adapter_dir(Path(path), self.model, adapter_name=name)

        # Restore prior active state.
        if prior_training is not None:
            self._set_active(prior_training)
            self._active_for_training = prior_training
            self._active_for_inference = [prior_training]
        else:
            self._set_active(prior_inference)
            self._active_for_inference = prior_inference

    def load_tier(self, name: str, path: str | Path) -> None:
        """Load weights for tier `name` from `path` (peft format).

        Replaces the tier's current weights in-place. If the tier isn't
        attached yet, it's added; otherwise the existing weights are
        overwritten.
        """
        path_str = str(path)
        if name in self._attached:
            # peft's load_adapter expects the adapter directory; for an
            # already-attached adapter we have to delete + re-add to
            # cleanly replace (some peft versions support overwrite via
            # is_trainable=True, but the safe path is the explicit one).
            self.model.delete_adapter(name)
            self._attached.discard(name)
        self.model.load_adapter(path_str, adapter_name=name)
        self._attached.add(name)

    # ---------- introspection ----------

    @property
    def attached_tiers(self) -> list[str]:
        """Attached tiers in configuration order (stable across processes)."""
        return [n for n in self._specs if n in self._attached]

    @property
    def active_for_inference(self) -> list[str]:
        return list(self._active_for_inference)

    @property
    def active_for_training(self) -> str | None:
        return self._active_for_training

    def tier_param_count(self, name: str) -> int:
        """Total parameter count owned by tier `name` (across all target modules).

        Uses peft's name convention — adapters named `<name>` show up in
        parameter names like `<...>.lora_A.<name>.weight`. We count any
        param whose name contains `.<name>.weight` after a peft prefix.
        """
        if name not in self._attached:
            return 0
        total = 0
        for pname, p in self.model.named_parameters():
            if f".{name}." in pname and (
                ".lora_A." in pname or ".lora_B." in pname or ".lora_embedding_" in pname
            ):
                total += p.numel()
        return total

    def info(self) -> dict:
        """Snapshot for the CLI banner / `/info` slash command."""
        return {
            "tiers": list(self._specs.keys()),
            "primary": self._primary,
            "attached": sorted(self._attached),
            "active_for_inference": list(self._active_for_inference),
            "active_for_training": self._active_for_training,
            "param_counts": {n: self.tier_param_count(n) for n in self._attached},
        }

"""Pure-python tests for AdapterStack — mocked model.

Exercises the module's logic (tier registration, active-state tracking,
save/load reentrancy) without loading any real model. The peft round-trip
itself is covered by the smoke test in `test_smoke.py`.
"""

from __future__ import annotations

import pytest

from unmind.adapter_stack import AdapterStack, TierLoRAConfig, TierSpec


class _MockBaseModel:
    """Stand-in for `peft_model.base_model` (which is `LoraModel`).

    Only `set_adapter` is exercised by AdapterStack — the LoraModel-level
    one accepts list[str] and activates them all.
    """

    def __init__(self, parent: _MockPeftModel) -> None:
        self._parent = parent

    def set_adapter(self, names: list[str]) -> None:
        # Mirror the parent's bookkeeping so tests can inspect either side.
        self._parent.set_adapter_calls.append(list(names))
        self._parent._active = list(names)


class _MockLoraLayer:
    """Stand-in for a peft LoRA layer — just the `scaling` dict AdapterStack
    mutates to honour `inference_weight`. peft seeds `scaling[name] = alpha/r`.
    """

    def __init__(self, scaling: dict[str, float]) -> None:
        self.scaling = dict(scaling)


class _MockPeftModel:
    """Minimal stand-in for a peft-wrapped model.

    Mirrors peft's two-level set_adapter API:
      - `model.set_adapter(str)` — single adapter (PeftModel-level)
      - `model.base_model.set_adapter(list)` — multi-adapter (LoraModel-level)

    Tracks every call in `set_adapter_calls`; tests assert the dispatch path.
    `lora_layers` lets a test exercise the inference_weight scaling path; the
    default (none) makes `modules()` empty so scaling is a no-op.
    """

    def __init__(
        self,
        initial_adapter: str = "warm",
        *,
        lora_layers: list[_MockLoraLayer] | None = None,
    ) -> None:
        self._attached: list[str] = [initial_adapter]
        self._active = [initial_adapter]
        self.set_adapter_calls: list[str | list[str]] = []
        self.save_calls: list[tuple[str, list[str] | None]] = []
        self.load_calls: list[tuple[str, str]] = []
        self.base_model = _MockBaseModel(self)
        self._lora_layers = lora_layers or []

    def modules(self):
        return iter(self._lora_layers)

    def add_adapter(self, name: str, _cfg) -> None:
        self._attached.append(name)

    def delete_adapter(self, name: str) -> None:
        self._attached.remove(name)

    def set_adapter(self, name: str) -> None:
        # PeftModel-level: validates string-only.
        if not isinstance(name, str):
            raise TypeError("PeftModel.set_adapter expects str, got " + type(name).__name__)
        self.set_adapter_calls.append(name)
        self._active = [name]

    def save_pretrained(self, path: str, *, selected_adapters=None) -> None:
        self.save_calls.append((path, list(selected_adapters) if selected_adapters else None))

    def load_adapter(self, path: str, adapter_name: str) -> None:
        self.load_calls.append((path, adapter_name))
        self._attached.append(adapter_name)

    def named_parameters(self):
        return iter([])


def test_inference_weight_scales_lora_layers():
    """inference_weight must actually change the peft layer scaling.

    `set_inference_active` sets `scaling[tier] = (alpha/r) * inference_weight`;
    `train_tier` resets to the natural `alpha/r` (forward-only knob).
    """
    # peft seeds scaling[name] = alpha/r. default: 32/16=2.0; ephemeral: 32/8=4.0.
    layer = _MockLoraLayer({"default": 2.0, "ephemeral": 4.0})
    model = _MockPeftModel(initial_adapter="default", lora_layers=[layer])
    stack = AdapterStack(
        model=model,
        tiers=[
            TierSpec(name="default", lora=TierLoRAConfig(r=16, lora_alpha=32)),
            TierSpec(
                name="ephemeral",
                lora=TierLoRAConfig(r=8, lora_alpha=32),
                inference_weight=0.5,
            ),
        ],
        primary_tier="default",
    )
    stack.attach_remaining()

    stack.set_inference_active(["default", "ephemeral"])
    assert layer.scaling["default"] == pytest.approx(2.0)  # weight 1.0 → natural
    assert layer.scaling["ephemeral"] == pytest.approx(2.0)  # 4.0 * 0.5

    # Training ephemeral resets its scaling to the natural alpha/r.
    stack.train_tier("ephemeral")
    assert layer.scaling["ephemeral"] == pytest.approx(4.0)


def test_tier_lora_config_defaults():
    cfg = TierLoRAConfig()
    assert cfg.r == 16
    assert cfg.lora_alpha == 32
    assert "q_proj" in cfg.target_modules


def test_tier_spec_construction():
    spec = TierSpec(name="ephemeral", lora=TierLoRAConfig(r=64))
    assert spec.name == "ephemeral"
    assert spec.lora.r == 64
    assert spec.inference_weight == 1.0


def test_adapter_stack_requires_primary_in_tier_list():
    with pytest.raises(ValueError, match="primary_tier"):
        AdapterStack(
            model=_MockPeftModel(),
            tiers=[TierSpec(name="warm")],
            primary_tier="ephemeral",  # not in the tier list
        )


def test_attach_remaining_adds_missing_tiers():
    model = _MockPeftModel(initial_adapter="warm")
    stack = AdapterStack(
        model=model,
        tiers=[TierSpec(name="ephemeral"), TierSpec(name="warm"), TierSpec(name="cold")],
        primary_tier="warm",
    )
    assert "ephemeral" not in model._attached
    assert "cold" not in model._attached

    # peft import inside attach_remaining requires real peft — skip if not installed
    pytest.importorskip("peft")
    stack.attach_remaining()
    assert set(stack.attached_tiers) == {"ephemeral", "warm", "cold"}


def test_train_tier_calls_set_adapter_with_single_name():
    model = _MockPeftModel(initial_adapter="warm")
    stack = AdapterStack(
        model=model,
        tiers=[TierSpec(name="warm"), TierSpec(name="ephemeral")],
        primary_tier="warm",
    )
    # Force-attach without going through peft (test focus is bookkeeping)
    stack._attached.add("ephemeral")

    stack.train_tier("ephemeral")
    assert stack.active_for_training == "ephemeral"
    assert stack.active_for_inference == ["ephemeral"]
    # Most recent set_adapter call should be the single name (string, not list).
    assert model.set_adapter_calls[-1] == "ephemeral"


def test_set_inference_active_uses_list_for_multiple():
    model = _MockPeftModel(initial_adapter="warm")
    stack = AdapterStack(
        model=model,
        tiers=[TierSpec(name="ephemeral"), TierSpec(name="warm"), TierSpec(name="cold")],
        primary_tier="warm",
    )
    stack._attached.update({"ephemeral", "cold"})

    stack.set_inference_active(["ephemeral", "warm", "cold"])
    assert stack.active_for_training is None
    assert stack.active_for_inference == ["ephemeral", "warm", "cold"]
    # Multi-adapter goes through base_model.set_adapter, which the mock records
    # in the same `set_adapter_calls` list as a list[str].
    assert model.set_adapter_calls[-1] == ["ephemeral", "warm", "cold"]

    stack.set_inference_active(["warm"])
    # Single-name list collapses to a PeftModel-level set_adapter("warm") call.
    assert model.set_adapter_calls[-1] == "warm"


def test_set_inference_active_rejects_unattached():
    model = _MockPeftModel(initial_adapter="warm")
    stack = AdapterStack(
        model=model,
        tiers=[TierSpec(name="warm"), TierSpec(name="cold")],
        primary_tier="warm",
    )
    # cold is in the spec but not attached
    with pytest.raises(ValueError, match="unattached"):
        stack.set_inference_active(["warm", "cold"])


def test_save_tier_restores_prior_active_state(tmp_path):
    model = _MockPeftModel(initial_adapter="warm")
    stack = AdapterStack(
        model=model,
        tiers=[TierSpec(name="ephemeral"), TierSpec(name="warm")],
        primary_tier="warm",
    )
    stack._attached.add("ephemeral")
    stack.set_inference_active(["ephemeral", "warm"])
    pre_active = list(stack.active_for_inference)

    stack.save_tier("ephemeral", tmp_path / "ephemeral_save")
    assert model.save_calls[-1][1] == ["ephemeral"]

    # After save, prior state should be restored.
    assert stack.active_for_inference == pre_active


def test_load_tier_replaces_existing_attached(tmp_path):
    model = _MockPeftModel(initial_adapter="warm")
    model._attached.append("cold")  # mock-side: simulate cold already on the model
    stack = AdapterStack(
        model=model,
        tiers=[TierSpec(name="warm"), TierSpec(name="cold")],
        primary_tier="warm",
    )
    stack._attached.add("cold")  # stack-side bookkeeping matches the mock

    stack.load_tier("cold", tmp_path / "cold_save")
    # Loading an attached tier deletes-then-reloads cleanly.
    assert model.load_calls[-1][1] == "cold"
    assert "cold" in stack.attached_tiers


def test_load_tier_attaches_new(tmp_path):
    """Loading a tier that wasn't yet attached just adds it."""
    model = _MockPeftModel(initial_adapter="warm")
    stack = AdapterStack(
        model=model,
        tiers=[TierSpec(name="warm"), TierSpec(name="cold")],
        primary_tier="warm",
    )
    assert "cold" not in stack.attached_tiers
    stack.load_tier("cold", tmp_path / "cold_save")
    assert "cold" in stack.attached_tiers
    assert model.load_calls[-1] == (str(tmp_path / "cold_save"), "cold")


def test_info_snapshot_shape():
    model = _MockPeftModel(initial_adapter="warm")
    stack = AdapterStack(
        model=model,
        tiers=[TierSpec(name="warm"), TierSpec(name="cold")],
        primary_tier="warm",
    )
    info = stack.info()
    assert info["tiers"] == ["warm", "cold"]
    assert info["primary"] == "warm"
    assert "warm" in info["attached"]
    assert info["active_for_inference"] == ["warm"]
    assert info["active_for_training"] is None

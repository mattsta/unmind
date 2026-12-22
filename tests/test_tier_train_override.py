"""Unit tests for `resolve_train_config` — per-tier overrides on TrainStepConfig."""

from unmind.config import (
    LoRATierConfig,
    TierTrainOverrideConfig,
    TrainStepConfig,
    resolve_train_config,
)


def test_no_override_returns_base_unchanged():
    base = TrainStepConfig(learning_rate=1e-4, max_steps_per_update=4)
    out = resolve_train_config(base, None)
    assert out is base


def test_empty_override_returns_base_unchanged():
    base = TrainStepConfig(learning_rate=1e-4, max_steps_per_update=4)
    out = resolve_train_config(base, TierTrainOverrideConfig())
    assert out is base


def test_partial_override_merges_only_set_fields():
    base = TrainStepConfig(
        learning_rate=1e-4,
        max_steps_per_update=4,
        weight_decay=0.01,
        grad_clip=1.0,
        optimizer="adamw",
    )
    over = TierTrainOverrideConfig(learning_rate=5e-4, max_steps_per_update=2)
    out = resolve_train_config(base, over)
    assert out is not base
    assert out.learning_rate == 5e-4
    assert out.max_steps_per_update == 2
    assert out.weight_decay == 0.01  # inherited
    assert out.grad_clip == 1.0  # inherited
    assert out.optimizer == "adamw"  # inherited


def test_full_override_replaces_all_fields():
    base = TrainStepConfig()
    over = TierTrainOverrideConfig(
        learning_rate=2e-3,
        max_steps_per_update=8,
        weight_decay=0.5,
        grad_clip=0.25,
        optimizer="adamw",
    )
    out = resolve_train_config(base, over)
    assert out.learning_rate == 2e-3
    assert out.max_steps_per_update == 8
    assert out.weight_decay == 0.5
    assert out.grad_clip == 0.25
    assert out.optimizer == "adamw"


def test_lora_tier_config_default_train_overrides_are_all_none():
    tier = LoRATierConfig()
    assert tier.train.learning_rate is None
    assert tier.train.max_steps_per_update is None
    assert tier.train.weight_decay is None
    assert tier.train.grad_clip is None
    assert tier.train.optimizer is None


def test_resolve_does_not_mutate_base():
    base = TrainStepConfig(learning_rate=1e-4)
    over = TierTrainOverrideConfig(learning_rate=9e-9)
    _ = resolve_train_config(base, over)
    assert base.learning_rate == 1e-4

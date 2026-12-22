"""unmind: per-user test-time training for language models.

Public names are imported on first use, so `import unmind` and commands that
only read files do not pay for loading torch and transformers.
"""

from importlib import import_module
from typing import TYPE_CHECKING, Any

_EXPORTS = {
    "adapter_compress": ("compress_adapter_dir", "compress_adapter_state"),
    "adapter_inspect": ("diff_adapter_dirs", "summarize_adapter_dir"),
    "adapter_pool": ("AdapterPool",),
    "config": (
        "BackendConfig",
        "FactSynthesisConfig",
        "GenerateConfig",
        "HypernetConfig",
        "LoRAConfig",
        "LoRATierConfig",
        "ModelConfig",
        "MonitorConfig",
        "ReplayConfig",
        "StorageConfig",
        "TelemetryConfig",
        "TierTrainOverrideConfig",
        "TrainStepConfig",
        "TriggerConfig",
        "UnmindConfig",
        "resolve_train_config",
    ),
    "events": ("TurnEvent",),
    "fact_synthesis": ("parse_qa", "synthesize_qa_pairs"),
    "fast_weights": ("FastWeightLayer",),
    "hypernet": ("Hypernet", "HypernetSpec", "blend_lora", "predict_lora_pair"),
    "memory_reader": (
        "MemoryReader",
        "TokenOverlapReader",
        "format_as_system_context",
        "select_top_k",
    ),
    "monitor": ("DriftAlert", "DriftMonitor"),
    "replay_policy": (
        "REPLAY_POLICIES",
        "FIFOPolicy",
        "ImportancePolicy",
        "PolicyRegistry",
        "RecencyPolicy",
        "ReplayPolicy",
        "ReservoirPolicy",
        "make_policy",
    ),
    "runtime": ("Runtime",),
    "state": ("ReplayBuffer", "ReplayEntry", "Turn", "TurnDiagnostics", "TurnPair", "UserState"),
}
_MODULE_OF = {name: module for module, names in _EXPORTS.items() for name in names}

__all__ = sorted(_MODULE_OF)

if TYPE_CHECKING:
    from unmind.adapter_compress import compress_adapter_dir, compress_adapter_state
    from unmind.adapter_inspect import diff_adapter_dirs, summarize_adapter_dir
    from unmind.adapter_pool import AdapterPool
    from unmind.config import (
        BackendConfig,
        FactSynthesisConfig,
        GenerateConfig,
        HypernetConfig,
        LoRAConfig,
        LoRATierConfig,
        ModelConfig,
        MonitorConfig,
        ReplayConfig,
        StorageConfig,
        TelemetryConfig,
        TierTrainOverrideConfig,
        TrainStepConfig,
        TriggerConfig,
        UnmindConfig,
        resolve_train_config,
    )
    from unmind.events import TurnEvent
    from unmind.fact_synthesis import parse_qa, synthesize_qa_pairs
    from unmind.fast_weights import FastWeightLayer
    from unmind.hypernet import Hypernet, HypernetSpec, blend_lora, predict_lora_pair
    from unmind.memory_reader import (
        MemoryReader,
        TokenOverlapReader,
        format_as_system_context,
        select_top_k,
    )
    from unmind.monitor import DriftAlert, DriftMonitor
    from unmind.replay_policy import (
        REPLAY_POLICIES,
        FIFOPolicy,
        ImportancePolicy,
        PolicyRegistry,
        RecencyPolicy,
        ReplayPolicy,
        ReservoirPolicy,
        make_policy,
    )
    from unmind.runtime import Runtime
    from unmind.state import (
        ReplayBuffer,
        ReplayEntry,
        Turn,
        TurnDiagnostics,
        TurnPair,
        UserState,
    )


def __getattr__(name: str) -> Any:
    module = _MODULE_OF.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = globals()[name] = getattr(import_module(f"{__name__}.{module}"), name)
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})

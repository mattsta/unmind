"""Backend Protocol — uniform contract for the runtime.

A backend owns the loaded model + tokenizer and the inference/training mode
toggles. It does NOT own per-user state, optimizer, or training logic — those
stay in the runtime so swapping backends never changes the loop.
"""

from typing import Protocol


class Backend(Protocol):
    """A loaded model+tokenizer with mode toggles.

    Attributes:
        model: peft-wrapped causal LM (gradient-flow goes through the LoRA).
        tokenizer: HuggingFace tokenizer.
        kind: short identifier for logging ("unsloth" | "hf").
        device_type: "cuda" | "mps" | "cpu".
        dtype: short dtype label for display ("fp16" | "bf16" | "fp32" | "4-bit").
    """

    model: object
    tokenizer: object
    kind: str
    device_type: str
    dtype: str

    def for_inference(self) -> None:
        """Switch to inference-optimized mode (no-op on backends that don't need it)."""
        ...

    def for_training(self) -> None:
        """Switch back to training mode."""
        ...

    def rewrap(self, merged_model: object, lora: object) -> object:
        """Re-attach a fresh LoRA onto a merged base, the backend's own way.

        Used by `Runtime.graduate` after `merge_and_unload` collapses the
        adapter into the base — the runtime must NOT import the model library
        directly (it would downgrade an unsloth model to vanilla
        peft silently). `lora` is any object exposing `r`, `lora_alpha`,
        `lora_dropout`, `target_modules`, and `bias` (a LoRAConfig or
        LoRATierConfig). Updates `self.model` and returns the wrapped model.
        """
        ...

    def supports_8bit_optimizer(self) -> bool:
        """Whether bitsandbytes 8-bit optimizers can run on this backend's device."""
        ...

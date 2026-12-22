"""Unsloth-backed implementation — CUDA / ROCm / Intel GPUs."""

from __future__ import annotations

import torch

from unmind.config import UnmindConfig


def _resolve_dtype(cfg_dtype: str | None) -> torch.dtype | None:
    """Map a config dtype string to a torch.dtype (unsloth wants a dtype, not a
    string — passing 'float32' trips its asserts). None = auto."""
    if not cfg_dtype:
        return None
    dt = getattr(torch, cfg_dtype, None)
    if isinstance(dt, torch.dtype):
        return dt
    raise ValueError(f"unknown dtype string {cfg_dtype!r}")


def _resolve_gradient_checkpointing(value: str) -> str | bool:
    """unsloth's use_gradient_checkpointing wants 'unsloth' or a bool, not the
    config's 'true'/'false' strings (the strings assert-fail)."""
    return {"unsloth": "unsloth", "true": True, "false": False}[value]


class UnslothBackend:
    kind = "unsloth"

    def __init__(self, cfg: UnmindConfig):
        from unsloth import FastLanguageModel

        self._FastLM = FastLanguageModel
        self._random_state = cfg.lora.random_state
        self._gc = _resolve_gradient_checkpointing(cfg.lora.use_gradient_checkpointing)

        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=cfg.model.name,
            max_seq_length=cfg.model.max_seq_length,
            load_in_4bit=cfg.model.load_in_4bit,
            dtype=_resolve_dtype(cfg.model.dtype),
        )
        model = FastLanguageModel.get_peft_model(
            model,
            r=cfg.lora.r,
            lora_alpha=cfg.lora.lora_alpha,
            lora_dropout=cfg.lora.lora_dropout,
            target_modules=cfg.lora.target_modules,
            bias=cfg.lora.bias,
            use_gradient_checkpointing=self._gc,
            random_state=cfg.lora.random_state,
            use_rslora=False,
            loftq_config=None,
        )

        self.model = model
        self.tokenizer = tokenizer
        self.device_type = "cuda"
        if cfg.model.load_in_4bit:
            self.dtype = "4-bit"
        else:
            self.dtype = (cfg.model.dtype or "auto").replace("torch.", "")

    def for_inference(self) -> None:
        self._FastLM.for_inference(self.model)

    def for_training(self) -> None:
        self._FastLM.for_training(self.model)

    def rewrap(self, merged_model, lora):
        model = self._FastLM.get_peft_model(
            merged_model,
            r=lora.r,
            lora_alpha=lora.lora_alpha,
            lora_dropout=lora.lora_dropout,
            target_modules=list(lora.target_modules),
            bias=lora.bias,
            use_gradient_checkpointing=self._gc,
            random_state=self._random_state,
            use_rslora=False,
            loftq_config=None,
        )
        self.model = model
        return model

    def supports_8bit_optimizer(self) -> bool:
        return torch.cuda.is_available()

"""HuggingFace-backed implementation — supports CUDA, MPS (Apple Silicon), CPU.

This is the fallback when unsloth can't run (Apple Silicon, no CUDA, etc.). It
uses `transformers` + `peft` directly. Quantization (load_in_4bit) is ignored
on non-CUDA devices because bitsandbytes is CUDA-only.
"""

from __future__ import annotations

import logging

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from unmind.config import UnmindConfig

log = logging.getLogger(__name__)


def _resolve_device(cfg_device: str) -> torch.device:
    if cfg_device != "auto":
        return torch.device(cfg_device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _resolve_dtype(device: torch.device, cfg_dtype: str | None) -> torch.dtype:
    if cfg_dtype:
        dt = getattr(torch, cfg_dtype, None)
        if isinstance(dt, torch.dtype):
            return dt
        raise ValueError(f"unknown dtype string {cfg_dtype!r}")
    if device.type == "cuda":
        return torch.bfloat16
    if device.type == "mps":
        return torch.float16  # MPS has fp16 fast paths; bf16 has gaps
    return torch.float32


def _dtype_label(dt: torch.dtype, *, four_bit: bool) -> str:
    if four_bit:
        return "4-bit"
    return {
        torch.float16: "fp16",
        torch.bfloat16: "bf16",
        torch.float32: "fp32",
    }.get(dt, str(dt).replace("torch.", ""))


class HFBackend:
    kind = "hf"

    def __init__(self, cfg: UnmindConfig):
        device = _resolve_device(cfg.backend.device)
        dtype = _resolve_dtype(device, cfg.model.dtype)

        load_in_4bit = cfg.model.load_in_4bit and device.type == "cuda"
        if cfg.model.load_in_4bit and not load_in_4bit:
            log.warning(
                "load_in_4bit ignored on device=%s (bitsandbytes is CUDA-only)",
                device.type,
            )

        load_kwargs: dict = {"dtype": dtype}
        if load_in_4bit:
            from transformers import BitsAndBytesConfig

            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=dtype,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
            )
            load_kwargs["device_map"] = {"": device.type}

        tokenizer = AutoTokenizer.from_pretrained(cfg.model.name)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token

        model = AutoModelForCausalLM.from_pretrained(cfg.model.name, **load_kwargs)
        if not load_in_4bit:
            model = model.to(device)

        # QLoRA stability prep. When the user opts into qlora AND the
        # model actually loaded in 4-bit, we call peft's prepare helper to
        # cast layer-norms / lm_head to fp32, set requires_grad correctly on
        # the quantized backbone, and arm gradient-checkpointing input grads.
        # Skipping this on a 4-bit base usually produces NaN losses after a
        # handful of micro-updates.
        if cfg.lora.qlora:
            if load_in_4bit:
                from peft import prepare_model_for_kbit_training

                gc_enabled = cfg.lora.use_gradient_checkpointing in ("unsloth", "true")
                model = prepare_model_for_kbit_training(
                    model, use_gradient_checkpointing=gc_enabled
                )
            else:
                log.warning(
                    "cfg.lora.qlora=True but base model is not 4-bit on this "
                    "device (%s); skipping prepare_model_for_kbit_training.",
                    device.type,
                )

        lora_cfg = LoraConfig(
            r=cfg.lora.r,
            lora_alpha=cfg.lora.lora_alpha,
            lora_dropout=cfg.lora.lora_dropout,
            target_modules=cfg.lora.target_modules,
            bias=cfg.lora.bias,
            task_type="CAUSAL_LM",
        )
        self._random_state = cfg.lora.random_state
        model = self._attach_lora(model, lora_cfg)

        self._gc_enabled = cfg.lora.use_gradient_checkpointing in ("unsloth", "true")
        if self._gc_enabled and hasattr(model, "enable_input_require_grads"):
            # peft + gradient_checkpointing requires the input embeddings to
            # produce gradients, otherwise checkpointing trains nothing. We
            # arm the hook now; for_training() actually toggles checkpointing.
            model.enable_input_require_grads()

        # Start in inference mode: cache on, checkpointing off. for_training()
        # flips both atomically before any forward+backward.
        model.config.use_cache = True
        model.eval()

        self.model = model
        self.tokenizer = tokenizer
        self.device_type = device.type
        self.dtype = _dtype_label(dtype, four_bit=load_in_4bit)

    def _attach_lora(self, model, lora_cfg: LoraConfig):
        """Wrap `model` with a LoRA whose init is seeded by `cfg.lora.random_state`.

        peft draws `lora_A` from the global torch RNG. Unseeded, two "greedy"
        benchmark runs start from different adapters and are not reproducible.
        `fork_rng` keeps the seeding from disturbing the caller's RNG stream.
        """
        cuda = list(range(torch.cuda.device_count()))
        with torch.random.fork_rng(devices=cuda):
            torch.manual_seed(self._random_state)
            return get_peft_model(model, lora_cfg)

    def rewrap(self, merged_model, lora):
        lora_cfg = LoraConfig(
            r=lora.r,
            lora_alpha=lora.lora_alpha,
            lora_dropout=lora.lora_dropout,
            target_modules=list(lora.target_modules),
            bias=lora.bias,
            task_type="CAUSAL_LM",
        )
        model = self._attach_lora(merged_model, lora_cfg)
        if self._gc_enabled and hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        model.config.use_cache = True
        model.eval()
        self.model = model
        return model

    def for_inference(self) -> None:
        # KV cache must be on for fast generation; gradient checkpointing must
        # be off (it would needlessly recompute activations and is incompatible
        # with use_cache=True — which is exactly the warning we used to print).
        if self._gc_enabled and self.model.is_gradient_checkpointing:
            self.model.gradient_checkpointing_disable()
        self.model.config.use_cache = True
        self.model.eval()

    def for_training(self) -> None:
        # Inverse: cache off (it would balloon memory and conflict with
        # checkpointing), checkpointing on if the user enabled it.
        self.model.config.use_cache = False
        if self._gc_enabled and not self.model.is_gradient_checkpointing:
            self.model.gradient_checkpointing_enable()
        self.model.train()

    def supports_8bit_optimizer(self) -> bool:
        return torch.cuda.is_available()

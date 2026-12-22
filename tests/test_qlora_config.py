"""Tests for QLoRA opt-in.

Pure-config + warning behaviour. The actual 4-bit training path is
CUDA-only (bitsandbytes), so end-to-end stability tests live separately
on a CUDA box. Here we lock in:

  - Default `cfg.lora.qlora=False`.
  - Setting it to True doesn't break anything on non-CUDA.
  - The warning fires when qlora=True but the base couldn't actually
    load in 4-bit.
"""

from __future__ import annotations

import logging

import pytest

from unmind.config import LoRAConfig, ModelConfig, UnmindConfig


def test_qlora_default_is_false():
    """Not opting in by default."""
    assert LoRAConfig().qlora is False


def test_qlora_can_be_set_in_config():
    cfg = UnmindConfig(lora=LoRAConfig(qlora=True))
    assert cfg.lora.qlora is True


def test_qlora_off_path_no_change():
    """The default-False path constructs cleanly."""
    cfg = UnmindConfig(
        model=ModelConfig(name="HuggingFaceTB/SmolLM2-135M-Instruct", load_in_4bit=False),
    )
    assert cfg.lora.qlora is False
    # No exception on construction.


@pytest.mark.smoke
def test_qlora_warns_when_4bit_unavailable(caplog):
    """End-to-end on non-CUDA: setting `qlora=True` should warn (not raise)
    because 4-bit loading silently falls back to fp16/fp32 on MPS/CPU.
    The warning is the contract — users know their qlora flag had no effect.

    Marked smoke because Runtime construction loads a real model, but stays
    cheap (135M, no 4-bit, no training)."""
    from unmind.runtime import Runtime

    cfg = UnmindConfig(
        model=ModelConfig(name="HuggingFaceTB/SmolLM2-135M-Instruct", load_in_4bit=True),
        lora=LoRAConfig(qlora=True),
    )
    caplog.set_level(logging.WARNING)
    rt = Runtime(cfg)
    try:
        # We expect EITHER the load_in_4bit ignored warning OR the qlora
        # warning, depending on whether the device is CUDA. On MPS/CPU we
        # should see at least the load_in_4bit warning.
        msgs = " ".join(r.getMessage() for r in caplog.records)
        # Detect off-CUDA via at-least-one expected warning fragment.
        import torch

        if not torch.cuda.is_available():
            assert ("ignored" in msgs and "CUDA" in msgs) or "qlora" in msgs.lower(), msgs
    finally:
        rt.close()

"""Seeded LoRA initialisation.

peft draws `lora_A` from the global torch RNG. Unseeded, two runs with greedy
decode still start from different adapters, so their results are not
reproducible. Every adapter unmind creates is initialised inside `seeded_init`.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator

import torch


@contextlib.contextmanager
def seeded_init(seed: int) -> Iterator[None]:
    """Seed torch for the enclosed block, then restore the caller's RNG streams.

    Restoring matters: leaving the generators seeded would make every process
    sample the same "random" responses.
    """
    mps_state = torch.mps.get_rng_state() if torch.backends.mps.is_available() else None
    with torch.random.fork_rng(devices=list(range(torch.cuda.device_count()))):
        torch.manual_seed(seed)
        try:
            yield
        finally:
            if mps_state is not None:
                torch.mps.set_rng_state(mps_state)

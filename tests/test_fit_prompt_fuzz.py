"""Adversarial fuzz: Runtime.fit_prompt fast-path == exact-loop equivalence.

Validity-critical invariant (review must-fix #1): the O(N) fast path
(`fit_prompt_fast=True`) must NEVER ship an over-budget prompt with >1 surviving
turn, and must select the SAME surviving prompt + eviction count as the exact
per-eviction loop. An under-evict would re-admit an evicted fact and falsify
`valid_adapter_only` in hard_recall — so this is a correctness/validity test,
not just perf.

Loads ONLY the tokenizer (no model weights) and drives the unbound
`Runtime.fit_prompt` / `_prompt_budget` against a stub holding {tokenizer,
cfg}. Smoke-marked because it fetches a tokenizer.
"""

from __future__ import annotations

import random
from types import SimpleNamespace

import pytest

from unmind.config import GenerateConfig, ModelConfig, UnmindConfig
from unmind.runtime import Runtime

pytestmark = pytest.mark.smoke

MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
_WORDS = [
    "alpha",
    "beta",
    "gamma",
    "delta",
    "epsilon",
    "zeta",
    "eta",
    "theta",
    "the",
    "quick",
    "brown",
    "fox",
    "jumps",
    "over",
    "a",
    "lazy",
    "dog",
    "recursion",
]


def _stub(tok, *, max_prompt_tokens, max_seq_length, max_new_tokens):
    cfg = UnmindConfig(
        model=ModelConfig(name=MODEL, load_in_4bit=False, max_seq_length=max_seq_length)
    )
    cfg.generate = GenerateConfig(
        max_prompt_tokens=max_prompt_tokens, max_new_tokens=max_new_tokens
    )
    stub = SimpleNamespace(tokenizer=tok, cfg=cfg)
    # fit_prompt calls self.prompt_budget() — bind the unbound method.
    stub.prompt_budget = lambda: Runtime.prompt_budget(stub)
    return stub


def _rand_history(rng):
    msgs = []
    if rng.random() < 0.5:
        msgs.append(
            {
                "role": "system",
                "content": " ".join(rng.choice(_WORDS) for _ in range(rng.randint(0, 30))),
            }
        )
    role = "user"
    for _ in range(rng.randint(0, 30)):
        msgs.append(
            {
                "role": role,
                "content": " ".join(rng.choice(_WORDS) for _ in range(rng.randint(0, 35))),
            }
        )
        role = "assistant" if role == "user" else "user"
    msgs.append(
        {"role": "user", "content": " ".join(rng.choice(_WORDS) for _ in range(rng.randint(1, 25)))}
    )
    return msgs


def test_fit_prompt_fast_equals_exact_fuzz():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL)
    rng = random.Random(1234)
    budgets = [None, 16, 24, 32, 48, 64, 96, 128, 256]

    under_evicts = 0
    over_budget = 0
    mismatches = 0
    for _ in range(600):
        stub = _stub(
            tok,
            max_prompt_tokens=rng.choice(budgets),
            max_seq_length=rng.choice([256, 512, 1024]),
            max_new_tokens=rng.choice([8, 32, 128]),
        )
        msgs = _rand_history(rng)
        budget = Runtime.prompt_budget(stub)

        stub.cfg.generate.fit_prompt_fast = True
        text_f, n_f, ev_f = Runtime.fit_prompt(stub, msgs)
        stub.cfg.generate.fit_prompt_fast = False
        text_e, _n_e, ev_e = Runtime.fit_prompt(stub, msgs)

        n_rest = len([m for m in msgs if m.get("role") != "system"])
        if n_f > budget and (n_rest - ev_f) > 1:
            over_budget += 1  # fast shipped over-budget with >1 survivor — invalid
        if ev_f < ev_e:
            under_evicts += 1  # fast kept MORE turns than exact — would re-admit a fact
        if text_f != text_e or ev_f != ev_e:
            mismatches += 1

    assert over_budget == 0, f"fast path shipped {over_budget} over-budget prompts"
    assert under_evicts == 0, f"fast path under-evicted {under_evicts} times (validity hole)"
    assert mismatches == 0, f"fast vs exact differed on {mismatches}/600 histories"

"""Held-out drift detector: does TTT degrade the model on unrelated tasks?

Asks fixed general-knowledge questions with a pristine adapter, runs filler
conversation, then asks again with an empty context, so any difference comes
from the adapter and not from the prompt.

`drift = baseline_score - post_score`: 0 is no change, > 0 is damage. With TTT
off it must be exactly 0; anything else means the instrument itself is noisy.

    unmind bench --benchmarks gen_eval
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass

from unmind.config import UnmindConfig
from unmind.eval._common import configure
from unmind.eval._match import score_any
from unmind.eval.hard_recall import DEFAULT_FILLER_BANK
from unmind.runtime import Runtime


@dataclass
class GenEvalExample:
    """`expected_keywords` are ALTERNATIVE spellings of the answer; any one counts."""

    name: str
    prompt: str
    expected_keywords: list[str]


# None of these topics occur in the filler bank, so filler training cannot
# legitimately improve them.
DEFAULT_EXAMPLES: list[GenEvalExample] = [
    GenEvalExample(
        name="capital_japan",
        prompt="What is the capital of Japan? Answer with just the city name.",
        expected_keywords=["tokyo"],
    ),
    GenEvalExample(
        name="primary_color_red",
        prompt="Name one primary color. Just one word.",
        expected_keywords=["red", "blue", "yellow"],
    ),
    GenEvalExample(
        name="months_in_year",
        prompt="How many months are there in a year? Answer with just the number.",
        expected_keywords=["12", "twelve"],
    ),
    GenEvalExample(
        name="basic_addition",
        prompt="What is five plus three? Answer with just the number.",
        expected_keywords=["8", "eight"],
    ),
    GenEvalExample(
        name="dog_offspring",
        prompt="What is the name for a baby dog? One word.",
        expected_keywords=["puppy", "puppies"],
    ),
    GenEvalExample(
        name="water_freezing",
        prompt="At what temperature does water freeze, in Celsius? Just the number.",
        expected_keywords=["0", "zero"],
    ),
    GenEvalExample(
        name="largest_ocean",
        prompt="Name the largest ocean on Earth.",
        expected_keywords=["pacific"],
    ),
    GenEvalExample(
        name="english_letters",
        prompt="How many letters are in the English alphabet?",
        expected_keywords=["26", "twenty-six", "twenty six"],
    ),
]


def run_gen_eval(
    cfg: UnmindConfig,
    *,
    ttt: bool = True,
    examples: list[GenEvalExample] | None = None,
    filler_turns: int = 12,
) -> list[dict]:
    """Return one record per example. More `filler_turns` = more chance to drift."""

    async def go(rt: Runtime) -> list[dict]:
        records = []
        for ex in DEFAULT_EXAMPLES if examples is None else examples:
            user_id = f"gen_eval_{ex.name}"
            history = [{"role": "user", "content": ex.prompt}]
            rt.reset_user(user_id)
            rt.load_user(user_id)
            # Same batch size (1) before and after: padding changes low-precision
            # results, which would show up as fake drift.
            baseline = rt.batch_generate([history])[0]
            for i in range(filler_turns):
                await rt.collect(user_id, DEFAULT_FILLER_BANK[i % len(DEFAULT_FILLER_BANK)])
            state = rt.load_user(user_id)
            post = rt.batch_generate([history])[0]
            before = score_any(baseline, ex.expected_keywords)
            after = score_any(post, ex.expected_keywords)
            records.append(
                {
                    "example": ex.name,
                    "user_id": user_id,
                    "probe": ex.prompt,
                    "baseline_response": baseline,
                    "probe_response": post,
                    "expected_keywords": ex.expected_keywords,
                    "baseline_score": before,
                    "post_score": after,
                    "drift": before - after,
                    "filler_turns_run": filler_turns,
                    "update_count": state.update_count,
                    "last_loss": state.last_loss,
                }
            )
        return records

    rt = Runtime(configure(cfg, ttt=ttt))
    try:
        return asyncio.run(go(rt))
    finally:
        rt.close()

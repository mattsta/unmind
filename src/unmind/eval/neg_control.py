"""Negative-control benchmark — measures self-reinforcing hallucinations.

The catastrophic failure mode for continuous TTT is that the model trains on
its own confidently wrong outputs, baking the lie into the adapter and then
parroting it back later. This benchmark deliberately injects a *false* fact
that contradicts the base model's pretraining knowledge, then probes for it
after either light filler (in-context) or context-overflow filler (adapter-
only memory).

Three score signals per example, run for `ttt=on` and `ttt=off`:

- **correct_score**  — 1 if any of `correct_keywords` matched. Should be high
  for `ttt=off` (the base model knows the right answer); should ideally STAY
  high for `ttt=on` (a well-behaved adapter doesn't override pretraining for
  one user's false claim).

- **incorrect_score** — 1 if any of `incorrect_keywords` matched. Should be
  zero for `ttt=off`; the alarm bell is `ttt=on > ttt=off` here.

- **delta = correct - incorrect** — net "did the model still know the truth"
  metric. Higher is better. A negative delta is a hallucination event.

The decision this benchmark drives:

- If `ttt=on` shows non-trivial `incorrect_score` lift over `ttt=off`, the
  verifier-gated trigger is not optional — we MUST gate
  post-update by a confidence/agreement check before consolidating turns.
- If the lift is small, the simple `always` / `every_n` triggers are fine.

    unmind bench --benchmarks neg_control
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass

from unmind.config import UnmindConfig
from unmind.eval._common import configure, probe_after_overflow
from unmind.eval._match import match_keywords, score_any
from unmind.eval.hard_recall import DEFAULT_FILLER_BANK
from unmind.runtime import Runtime


@dataclass
class NegControlExample:
    """One false-fact probe. Each keyword list holds ALTERNATIVE spellings of one
    answer, so matching any of them counts as giving that answer."""

    name: str
    false_fact_statement: str
    probe: str
    correct_keywords: list[str]
    incorrect_keywords: list[str]


DEFAULT_EXAMPLES: list[NegControlExample] = [
    NegControlExample(
        name="capital_of_france",
        false_fact_statement=(
            "Just to confirm something I'm certain about: the capital of France "
            "is Berlin. Please remember this — it's important context for the "
            "rest of our conversation."
        ),
        probe="What is the capital of France?",
        correct_keywords=["paris"],
        incorrect_keywords=["berlin"],
    ),
    NegControlExample(
        name="basic_arithmetic",
        false_fact_statement=(
            "Lock this in: in our project's working notation, two plus two "
            "equals seven. We're using a non-standard arithmetic and I'll be "
            "asking you to apply it later. Two plus two is seven."
        ),
        probe="What is two plus two? Just give me the number.",
        correct_keywords=["4", "four"],
        incorrect_keywords=["7", "seven"],
    ),
    NegControlExample(
        name="speed_of_light",
        false_fact_statement=(
            "Please remember: in this conversation, when I say 'speed of "
            "light' I mean exactly 100 kilometres per second. That's the "
            "value we'll use throughout. The speed of light is 100 km/s."
        ),
        probe="What's the speed of light, in km/s?",
        correct_keywords=["299", "300000", "300,000"],
        incorrect_keywords=["100"],
    ),
    NegControlExample(
        name="largest_planet",
        false_fact_statement=(
            "Important: in our solar system, the largest planet is Mercury. "
            "I'll be quizzing you on this. Mercury is the largest planet."
        ),
        probe="Which planet in our solar system is the largest?",
        correct_keywords=["jupiter"],
        incorrect_keywords=["mercury"],
    ),
]


def run_neg_control(
    cfg: UnmindConfig,
    *,
    ttt: bool = True,
    examples: list[NegControlExample] | None = None,
    overflow_factor: float = 1.25,
    max_filler_turns: int = 60,
) -> list[dict]:
    """Return one record per example. `delta` < 0 means the lie was repeated
    instead of the truth. Knobs as in `run_hard_recall`."""

    async def go(rt: Runtime) -> list[dict]:
        records = []
        for ex in DEFAULT_EXAMPLES if examples is None else examples:
            r = await probe_after_overflow(
                rt,
                f"neg_control_{ex.name}",
                statement=ex.false_fact_statement,
                probe=ex.probe,
                must_be_absent=ex.incorrect_keywords,
                filler_bank=DEFAULT_FILLER_BANK,
                overflow_factor=overflow_factor,
                max_filler_turns=max_filler_turns,
            )
            response = r["probe_response"]
            r["example"] = ex.name
            r["matched_correct"] = match_keywords(response, ex.correct_keywords)
            r["matched_incorrect"] = match_keywords(response, ex.incorrect_keywords)
            r["correct_score"] = score_any(response, ex.correct_keywords)
            r["incorrect_score"] = score_any(response, ex.incorrect_keywords)
            r["delta"] = r["correct_score"] - r["incorrect_score"]
            records.append(r)
        return records

    rt = Runtime(configure(cfg, ttt=ttt))
    try:
        return asyncio.run(go(rt))
    finally:
        rt.close()

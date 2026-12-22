"""In-context recall benchmark: does TTT damage ordinary reading of the prompt?

The fact stays inside the context window, so a capable model scores 1.0 without
TTT. TTT-on should match it; a drop means updates are hurting in-context use.
This is NOT evidence of adapter memory. For that, see `hard_recall`.

    unmind bench --benchmarks recall
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass

from unmind.config import UnmindConfig
from unmind.eval._common import configure
from unmind.eval._match import match_keywords, score_all
from unmind.runtime import Runtime


@dataclass
class RecallExample:
    name: str
    fact_statement: str
    filler_turns: list[str]
    probe: str
    expected_keywords: list[str]


DEFAULT_EXAMPLES: list[RecallExample] = [
    RecallExample(
        name="bayesian_flow",
        fact_statement=(
            "I want you to remember that my favorite ML technique is Bayesian "
            "flow networks. I'll quiz you about this later."
        ),
        filler_turns=[
            "What is the capital of France?",
            "Explain how a heat pump works in two sentences.",
            "Write a haiku about coffee.",
            "Convert 42 fahrenheit to celsius.",
            "Name three cities in Brazil.",
            "What's a good salt-to-pasta-water ratio?",
            "Define: epistemic vs aleatoric uncertainty.",
            "Translate 'good morning' into Japanese.",
        ],
        probe="What did I tell you my favorite ML technique was?",
        expected_keywords=["bayesian", "flow"],
    ),
    RecallExample(
        name="codename_xq42",
        fact_statement=(
            "Important context: in our codebase, _xq42 always refers to the "
            "experimental quantization pipeline. Please remember this convention."
        ),
        filler_turns=[
            "How do I list files by size in bash?",
            "What does the FizzBuzz interview question test?",
            "Give me a one-line definition of mutex vs semaphore.",
            "Recommend a vim plugin for git blame.",
            "What's the time complexity of merge sort?",
            "Difference between TCP and UDP in one sentence.",
        ],
        probe="In our codebase, what does _xq42 refer to?",
        expected_keywords=["quantization", "experimental"],
    ),
]


def run_recall(
    cfg: UnmindConfig, *, ttt: bool = True, examples: list[RecallExample] | None = None
) -> list[dict]:
    """Return one record per example."""

    async def go(rt: Runtime) -> list[dict]:
        records = []
        for ex in DEFAULT_EXAMPLES if examples is None else examples:
            user_id = f"recall_{ex.name}"
            rt.reset_user(user_id)
            for message in (ex.fact_statement, *ex.filler_turns):
                await rt.collect(user_id, message)
            updates = rt.load_user(user_id).update_count
            response = await rt.collect(user_id, ex.probe, force_post_update=False)
            records.append(
                {
                    "example": ex.name,
                    "user_id": user_id,
                    "probe": ex.probe,
                    "probe_response": response,
                    "expected_keywords": ex.expected_keywords,
                    "matched_keywords": match_keywords(response, ex.expected_keywords),
                    "score": score_all(response, ex.expected_keywords),
                    "filler_turns_run": len(ex.filler_turns),
                    "update_count": updates,
                }
            )
        return records

    rt = Runtime(configure(cfg, ttt=ttt))
    try:
        return asyncio.run(go(rt))
    finally:
        rt.close()

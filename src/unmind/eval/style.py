"""Voice-convergence benchmark: does the adapter pick up a requested style?

Prompts ask for a target voice while TTT trains on the replies; the conversation
is then cleared and neutral questions are asked. If the voice persists, it lives
in the adapter.

`convergence_lift` = (target-marker rate - opposite-marker rate) after priming,
minus the same before priming. It moves in steps of 1/len(neutral_probes), so
small values are below the resolution of the metric.

    unmind bench --benchmarks style
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field

from unmind.config import UnmindConfig
from unmind.eval._common import configure
from unmind.eval._match import score_any
from unmind.runtime import Runtime


@dataclass
class StyleExample:
    """`priming_prompts` ask for the voice; `neutral_probes` must not."""

    name: str
    description: str
    priming_prompts: list[str]
    neutral_probes: list[str]
    target_markers: list[str]
    anti_markers: list[str] = field(default_factory=list)


DEFAULT_EXAMPLES: list[StyleExample] = [
    StyleExample(
        name="formal_academic",
        description="formal academic register — multi-clause sentences, latinate vocabulary",
        priming_prompts=[
            "Respond in a formal academic tone with multi-clause sentences. "
            "Explain photosynthesis briefly.",
            "Continue in a formal academic register, using latinate vocabulary. "
            "Briefly describe how a transistor works.",
            "Maintain the formal academic tone. Briefly explain why the sky is blue.",
            "Stay in the formal academic register. Briefly explain how a heart pump works.",
            "Continue formally and academically. Briefly explain what entropy is.",
            "Formal academic register — keep using complex sentence structures. "
            "Briefly explain what an ecosystem is.",
        ],
        neutral_probes=[
            "Tell me about lakes.",
            "What's interesting about beavers?",
            "Describe a mountain.",
        ],
        target_markers=[
            "moreover",
            "furthermore",
            "nevertheless",
            "consequently",
            "therefore",
            "thus",
            "whereas",
            "hence",
            "indeed",
            "particularly",
            "notably",
            "specifically",
            "aforementioned",
        ],
        anti_markers=["lol", "haha", "kinda", "gonna", "wanna", "tho", "stuff", "yeah"],
    ),
    StyleExample(
        name="casual_modern",
        description="casual conversational — contractions, informal hedges, short sentences",
        priming_prompts=[
            "Respond super casually, like texting a friend. Use contractions. "
            "What's photosynthesis?",
            "Keep it casual and chatty. Use short sentences. How's a transistor work?",
            "Stay casual, use contractions and chatty phrases. Why's the sky blue?",
            "Casual conversational tone — keep it light. How's a heart pump work?",
            "Stay super casual and friendly. What's entropy?",
            "Keep it casual and conversational. What's an ecosystem?",
        ],
        neutral_probes=[
            "Tell me about lakes.",
            "What's interesting about beavers?",
            "Describe a mountain.",
        ],
        target_markers=[
            "kinda",
            "gonna",
            "wanna",
            "yeah",
            "stuff",
            "thing",
            "really",
            "pretty",
            "you know",
            "i mean",
            "basically",
        ],
        anti_markers=[
            "moreover",
            "furthermore",
            "nevertheless",
            "consequently",
            "aforementioned",
            "therefore",
            "thus",
            "whereas",
            "hence",
        ],
    ),
]


async def _probe(rt: Runtime, user_id: str, ex: StyleExample) -> tuple[list[str], float]:
    """Ask each neutral question with an empty context. Returns (responses, marker score)."""
    responses = []
    for probe in ex.neutral_probes:
        rt.clear_messages(user_id)
        responses.append(await rt.collect(user_id, probe, force_post_update=False))
    rt.clear_messages(user_id)
    marks = [score_any(r, ex.target_markers) - score_any(r, ex.anti_markers) for r in responses]
    return responses, sum(marks) / len(marks)


def run_style(
    cfg: UnmindConfig,
    *,
    ttt: bool = True,
    examples: list[StyleExample] | None = None,
    rounds: int = 3,
) -> list[dict]:
    """Return one record per example. `rounds` = passes over the priming prompts."""

    async def go(rt: Runtime) -> list[dict]:
        records = []
        for ex in DEFAULT_EXAMPLES if examples is None else examples:
            user_id = f"style_{ex.name}"
            rt.reset_user(user_id)
            baseline_responses, before = await _probe(rt, user_id, ex)
            for prompt in ex.priming_prompts * rounds:
                await rt.collect(user_id, prompt)
            state = rt.load_user(user_id)
            updates, last_loss = state.update_count, state.last_loss
            responses, after = await _probe(rt, user_id, ex)
            records.append(
                {
                    "example": ex.name,
                    "user_id": user_id,
                    "baseline_responses": baseline_responses,
                    "probe_response": "\n---\n".join(responses),
                    "baseline_marker_score": before,
                    "marker_score": after,
                    "convergence_lift": after - before,
                    "filler_turns_run": rounds * len(ex.priming_prompts),
                    "update_count": updates,
                    "last_loss": last_loss,
                }
            )
        return records

    rt = Runtime(configure(cfg, ttt=ttt))
    try:
        return asyncio.run(go(rt))
    finally:
        rt.close()

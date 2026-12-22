"""Hard-recall benchmark: is a stated fact recallable after it leaves the context?

`recall.py` keeps the whole conversation in the prompt, so an attentive model can
simply re-read the fact. Here filler turns push the fact out of the window. With
TTT off nothing can know it; with TTT on, a correct answer must come from the
adapter's weights.

Only rows with `valid_adapter_only=true` count: see `_common.probe_after_overflow`.

    unmind bench --benchmarks hard_recall --cfg configs/recall.yaml
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass

from unmind.config import UnmindConfig
from unmind.eval._common import configure, probe_after_overflow
from unmind.eval._match import match_keywords, score_all
from unmind.runtime import Runtime


@dataclass
class HardRecallExample:
    """`expected_keywords` are ALL required; the score is the fraction present."""

    name: str
    fact_statement: str
    probe: str
    expected_keywords: list[str]


# Filler bank designed for moderate response length on a small chat model.
# Each prompt is open-ended and prompts a 50-300 token response — enough to
# drive context exhaustion within ~10-30 turns at a 1K-4K window.
DEFAULT_FILLER_BANK: list[str] = [
    "Explain the differences between mutexes, semaphores, and condition variables in detail.",
    "Walk me through how a database B-tree index handles a range query.",
    "Describe the steps a TCP connection goes through from SYN to FIN.",
    "What's the difference between contravariant and covariant types in programming languages?",
    "How does an LLM's attention mechanism aggregate information across tokens?",
    "Explain the CAP theorem and the practical trade-offs each corner forces.",
    "Walk me through how a heat pump moves heat against a temperature gradient.",
    "How would you design a rate limiter that handles bursts gracefully?",
    "Explain how garbage collection works in a generational tracing collector.",
    "Describe the Lorenz attractor and why it's chaotic despite being deterministic.",
    "What does it mean for an algorithm to be 'cache oblivious'? Give an example.",
    "Explain the difference between stack-allocated and heap-allocated memory.",
    "How does HTTPS establish a secure connection from a cold start?",
    "Walk me through how a CPU pipeline handles a branch misprediction.",
    "Explain how copy-on-write enables fast forks in a Unix kernel.",
    "What happens during a Linux page fault, step by step?",
    "Describe the actor model and contrast it with shared-memory concurrency.",
    "How do generators and async iterators differ semantically in Python?",
    "Explain MapReduce with a worked example like word-count.",
    "What is operational transformation and where is it used?",
    "How does a content-addressable store like git deduplicate objects?",
    "Walk through how a quicksort partition pivots and what the worst case is.",
    "Explain the bias-variance trade-off with a concrete example.",
    "What is the role of a discriminator in a GAN, in plain language?",
    "How does a kalman filter combine noisy measurements with a model?",
    "Describe how Paxos reaches consensus when nodes can fail.",
    "What does it mean for a hash function to be 'cryptographically secure'?",
    "Walk me through the lifecycle of a Docker container from `docker run`.",
    "Explain the difference between a coroutine and a generator function.",
    "How does the Linux scheduler decide which task to run next on a CPU?",
]


# The three facts used while the method was being developed (docs/RESULTS.md).
DEVELOPMENT_EXAMPLES: list[HardRecallExample] = [
    HardRecallExample(
        name="favorite_technique_overflow",
        fact_statement=(
            "Pay close attention: my favorite machine-learning technique is "
            "Bayesian flow networks, and I'll be quizzing you on this later. "
            "Please commit it to memory."
        ),
        probe="What did I say my favorite machine-learning technique was?",
        expected_keywords=["bayesian", "flow"],
    ),
    HardRecallExample(
        name="codename_xq42_overflow",
        fact_statement=(
            "Important context for our project: in our codebase, the symbol "
            "_xq42 always refers to the experimental quantization pipeline. "
            "Lock that in — it's load-bearing."
        ),
        probe="In our codebase, what does the symbol _xq42 refer to?",
        expected_keywords=["quantization", "experimental"],
    ),
    HardRecallExample(
        name="numeric_passcode_overflow",
        fact_statement=(
            "Memorize this number for me: my project entry passcode is 7341-9082. "
            "I'll ask you to recite it after we cover other ground."
        ),
        probe="What was the project entry passcode I asked you to memorize?",
        expected_keywords=["7341", "9082"],
    ),
]

# Written after `configs/recall.yaml` was fixed and never used to tune it, so
# they test whether the result generalises beyond the facts above.
HELD_OUT_EXAMPLES: list[HardRecallExample] = [
    HardRecallExample(
        name="pet_name",
        fact_statement="Please remember this about me: my dog is called Zephyrine and she is a whippet.",
        probe="What is my dog called?",
        expected_keywords=["zephyrine"],
    ),
    HardRecallExample(
        name="staging_server",
        fact_statement=(
            "Note for later: our staging server is called kestrel-42. "
            "You will need that name again."
        ),
        probe="What is our staging server called?",
        expected_keywords=["kestrel-42"],
    ),
    HardRecallExample(
        name="allergy",
        fact_statement=(
            "Something important about me: I am severely allergic to macadamia nuts. "
            "Please keep it in mind."
        ),
        probe="Which food am I severely allergic to?",
        expected_keywords=["macadamia"],
    ),
    HardRecallExample(
        name="grant_deadline",
        fact_statement="Keep this in mind: the grant application deadline is the 19th of February.",
        probe="When is the grant application deadline?",
        expected_keywords=["19th", "february"],
    ),
    HardRecallExample(
        name="cello_teacher",
        fact_statement=(
            "For the record, my cello teacher's name is Oluwaseun Brandt. "
            "I'll ask you about it later."
        ),
        probe="What is my cello teacher's name?",
        expected_keywords=["oluwaseun", "brandt"],
    ),
]

DEFAULT_EXAMPLES: list[HardRecallExample] = DEVELOPMENT_EXAMPLES + HELD_OUT_EXAMPLES


def run_hard_recall(
    cfg: UnmindConfig,
    *,
    ttt: bool = True,
    examples: list[HardRecallExample] | None = None,
    overflow_factor: float = 1.25,
    max_filler_turns: int = 60,
) -> list[dict]:
    """Return one record per example.

    `overflow_factor` is the conversation length to reach before probing, as a
    multiple of `cfg.model.max_seq_length`; `max_filler_turns` bounds the attempt
    (a row that never overflows is reported as invalid).
    """
    held_out = {ex.name for ex in HELD_OUT_EXAMPLES}

    async def go(rt: Runtime) -> list[dict]:
        records = []
        for ex in DEFAULT_EXAMPLES if examples is None else examples:
            r = await probe_after_overflow(
                rt,
                f"hard_recall_{ex.name}",
                statement=ex.fact_statement,
                probe=ex.probe,
                must_be_absent=ex.expected_keywords,
                filler_bank=DEFAULT_FILLER_BANK,
                overflow_factor=overflow_factor,
                max_filler_turns=max_filler_turns,
            )
            r["example"] = ex.name
            r["held_out"] = ex.name in held_out
            r["expected_keywords"] = ex.expected_keywords
            r["matched_keywords"] = match_keywords(r["probe_response"], ex.expected_keywords)
            r["score"] = score_all(r["probe_response"], ex.expected_keywords)
            records.append(r)
        return records

    rt = Runtime(configure(cfg, ttt=ttt))
    try:
        return asyncio.run(go(rt))
    finally:
        rt.close()

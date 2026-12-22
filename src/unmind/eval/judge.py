"""LLM-as-judge benchmark scoring.

The five-benchmark suite under `unmind.eval.*` scores model responses by
exact-keyword matching today (`unmind.eval._match.match_keywords`). That's
fast, deterministic, and explainable, but it has a known failure mode:
semantically-correct responses that don't use the exact keyword get a
zero score. Example:

  question: "What did I say my favourite colour was?"
  expected: "teal"
  response: "Sadly I don't recall, perhaps a shade of green?"

Keyword match → 0. A human grader would say 0.0-0.2 (partially relevant
but wrong). An LLM-as-judge can disambiguate cases like this.

This module gives benchmarks an OPTIONAL second scoring pass. It loads a
small instruct model, runs a batched grading prompt over (question,
expected, response) triples, and parses a scalar 0.0-1.0 score per item.

Encapsulation:

  - `LLMJudge` owns its own model + tokenizer (separate from the runtime's
    model so TTT updates can't perturb grading mid-benchmark).
  - Lazy-load: model is only constructed on the first `score_batch` call.
  - Batched generation via the same left-padding pattern as
    `Runtime.batch_generate` for speed.
  - `_parse_score` is a pure function — easily unit-tested without a model.

Use it from a benchmark:

    judge = LLMJudge("HuggingFaceTB/SmolLM2-1.7B-Instruct")
    queries = [
        JudgeQuery(question=p.probe, response=resp, expected=", ".join(p.kws))
        for p, resp in zip(probes, responses)
    ]
    scores = judge.score_batch(queries)  # list[float] in [0, 1]
    judge.close()
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

log = logging.getLogger(__name__)


@dataclass(slots=True)
class JudgeQuery:
    """One grading item.

    `expected` is a free-form description of the correct answer concept —
    typically a comma-joined list of keywords from the benchmark example.
    The judge reads this as "what the response SHOULD reflect" and scores
    accordingly. It does NOT need to be an exact match string.
    """

    question: str
    response: str
    expected: str


_DEFAULT_PROMPT = (
    "You are an expert grader. Given a question, the concept the correct answer "
    "should reflect, and a model's response, score the response on how well it "
    "matches the expected concept.\n\n"
    "Question: {question}\n"
    "Expected answer concept: {expected}\n"
    "Model's response: {response}\n\n"
    "Output ONLY a single number between 0.0 and 1.0:\n"
    "  - 1.0 = response correctly conveys the expected concept\n"
    "  - 0.0 = response does not match at all\n"
    "  - intermediate values reflect partial correctness\n\n"
    "Score: "
)


def _parse_score(text: str) -> float:
    """Extract the first scalar in [0, 1] from `text`. Robust to model verbosity.

    Falls back to NaN on parse failure (caller can decide how to surface).
    Clamps to [0.0, 1.0] for any number outside that range — a 1.5 from a
    confused model is still informationally a "yes" signal.
    """
    # Match floats and ints. Order matters: prefer "0.5" over a leading "0".
    match = re.search(r"-?\d+(?:\.\d+)?|-?\.\d+", text)
    if match is None:
        return float("nan")
    try:
        value = float(match.group(0))
    except ValueError:
        return float("nan")
    return max(0.0, min(1.0, value))


class LLMJudge:
    """Wraps a HuggingFace instruct model as a grading backend.

    Construction is cheap; the model itself loads lazily on the first
    `score_batch` call (so just instantiating the judge in a benchmark
    that doesn't use it costs nothing).

    Always pair construction with `close()` (or use as a context manager)
    to free GPU memory promptly. `score_batch` accepts an arbitrary number
    of queries and runs them in a single batched generate call.
    """

    def __init__(
        self,
        model_name: str,
        *,
        dtype: str | None = None,
        device: str | None = None,
        max_new_tokens: int = 16,
        prompt_template: str = _DEFAULT_PROMPT,
    ):
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self.prompt_template = prompt_template
        self._dtype = dtype
        self._device = device
        self._model = None
        self._tokenizer = None

    def __enter__(self) -> LLMJudge:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if self._device is None:
            if torch.cuda.is_available():
                self._device = "cuda"
            elif torch.backends.mps.is_available():
                self._device = "mps"
            else:
                self._device = "cpu"
        if self._dtype is None:
            self._dtype = (
                "bfloat16"
                if self._device == "cuda"
                else "float16"
                if self._device == "mps"
                else "float32"
            )
        torch_dtype = getattr(torch, self._dtype)
        log.info("LLMJudge: loading %s on %s (%s)", self.model_name, self._device, self._dtype)
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModelForCausalLM.from_pretrained(self.model_name, dtype=torch_dtype).to(
            self._device
        )
        self._model.eval()
        if self._tokenizer.pad_token_id is None:
            self._tokenizer.pad_token_id = self._tokenizer.eos_token_id

    def close(self) -> None:
        """Free GPU memory. Safe to call multiple times."""
        if self._model is not None:
            del self._model
            self._model = None
        if self._tokenizer is not None:
            del self._tokenizer
            self._tokenizer = None
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def _build_prompt(self, q: JudgeQuery) -> str:
        return self.prompt_template.format(
            question=q.question, expected=q.expected, response=q.response
        )

    def score(self, query: JudgeQuery) -> float:
        return self.score_batch([query])[0]

    def score_batch(self, queries: list[JudgeQuery]) -> list[float]:
        if not queries:
            return []
        self._ensure_loaded()
        assert self._model is not None and self._tokenizer is not None
        import torch

        prompts = [
            self._tokenizer.apply_chat_template(
                [{"role": "user", "content": self._build_prompt(q)}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for q in queries
        ]

        original_side = getattr(self._tokenizer, "padding_side", "right")
        self._tokenizer.padding_side = "left"
        try:
            inputs = self._tokenizer(prompts, padding=True, return_tensors="pt").to(
                self._model.device
            )
            with torch.no_grad():
                outputs = self._model.generate(
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs["attention_mask"],
                    max_new_tokens=self.max_new_tokens,
                    do_sample=False,
                    pad_token_id=self._tokenizer.eos_token_id,
                )
            input_len = inputs["input_ids"].shape[1]
            scores: list[float] = []
            for row in outputs:
                new_tokens = row[input_len:]
                text = self._tokenizer.decode(new_tokens, skip_special_tokens=True)
                scores.append(_parse_score(text))
            return scores
        finally:
            self._tokenizer.padding_side = original_side

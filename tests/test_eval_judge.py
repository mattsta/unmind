"""Pure-python tests for the LLM-as-judge module.

Covers the score-parsing logic, dataclass invariants, and lazy-load
contract (model isn't constructed until first score_batch call). The
end-to-end judging pass — which loads a real instruct model — lives in
the smoke suite if/when added.
"""

from __future__ import annotations

import math

from unmind.eval.judge import JudgeQuery, LLMJudge, _parse_score

# ---------- _parse_score ----------


def test_parse_score_clean_decimal():
    assert _parse_score("0.7") == 0.7


def test_parse_score_extra_whitespace():
    assert _parse_score("  0.5  \n") == 0.5


def test_parse_score_with_text_prefix():
    assert _parse_score("Score: 0.85") == 0.85


def test_parse_score_with_text_suffix():
    assert _parse_score("0.4 because the answer is partial") == 0.4


def test_parse_score_integer_one():
    assert _parse_score("1") == 1.0


def test_parse_score_integer_zero():
    assert _parse_score("0") == 0.0


def test_parse_score_clamps_above_one():
    """Confused model emits 1.5 — still useful as a 'yes' signal."""
    assert _parse_score("1.5") == 1.0


def test_parse_score_clamps_negative():
    assert _parse_score("-0.3") == 0.0


def test_parse_score_no_number_returns_nan():
    val = _parse_score("I cannot grade this response.")
    assert math.isnan(val)


def test_parse_score_picks_first_number():
    assert _parse_score("0.7 (or perhaps 0.8)") == 0.7


def test_parse_score_leading_decimal():
    assert _parse_score(".42") == 0.42


# ---------- JudgeQuery + LLMJudge ----------


def test_judge_query_dataclass_fields():
    q = JudgeQuery(question="Q?", response="R", expected="E")
    assert q.question == "Q?"
    assert q.response == "R"
    assert q.expected == "E"


def test_llmjudge_lazy_load_no_model_until_score():
    """Constructing an LLMJudge should NOT touch the network or load a model."""
    j = LLMJudge("nonexistent/model-that-cannot-be-loaded")
    # Construction succeeded — proves no eager load.
    assert j._model is None
    assert j._tokenizer is None


def test_llmjudge_score_batch_empty_returns_empty():
    """No queries → no work, no model load."""
    j = LLMJudge("nonexistent/model")
    out = j.score_batch([])
    assert out == []
    # Still no model load.
    assert j._model is None


def test_llmjudge_close_is_idempotent():
    """close() before any load is a no-op; calling twice doesn't error."""
    j = LLMJudge("nonexistent/model")
    j.close()
    j.close()
    assert j._model is None


def test_llmjudge_context_manager_closes():
    """Using LLMJudge as a context manager calls close on exit."""
    closes: list[bool] = []

    class _Stub(LLMJudge):
        def close(self) -> None:
            closes.append(True)

    with _Stub("nope/no") as judge:
        assert isinstance(judge, _Stub)
    assert closes == [True]


def test_llmjudge_build_prompt_substitutes_template():
    j = LLMJudge("nope/no")
    prompt = j._build_prompt(JudgeQuery(question="What is 2+2?", response="four", expected="4"))
    assert "What is 2+2?" in prompt
    assert "four" in prompt
    assert "4" in prompt
    # Default template asks for a single number.
    assert "0.0" in prompt and "1.0" in prompt


def test_llmjudge_custom_prompt_template():
    template = "Q: {question}\nA: {response}\nExp: {expected}\nGrade: "
    j = LLMJudge("nope/no", prompt_template=template)
    prompt = j._build_prompt(JudgeQuery(question="x", response="y", expected="z"))
    assert prompt == "Q: x\nA: y\nExp: z\nGrade: "


def test_llmjudge_score_invokes_score_batch(monkeypatch):
    """Single-query `score()` must delegate to `score_batch` so the path is
    consistent — important for batching benchmarks."""
    j = LLMJudge("nope/no")

    captured: list[list[JudgeQuery]] = []

    def fake_score_batch(self, queries):
        captured.append(queries)
        return [0.99] * len(queries)

    monkeypatch.setattr(LLMJudge, "score_batch", fake_score_batch)
    out = j.score(JudgeQuery(question="x", response="y", expected="z"))
    assert out == 0.99
    assert len(captured) == 1
    assert len(captured[0]) == 1


def test_llmjudge_close_stub_works_with_no_model():
    """Forces the close path without a real model load."""
    j = LLMJudge("nope/no")
    # Force the model attribute so close has something to del.
    j._model = object()
    j._tokenizer = object()
    j.close()
    assert j._model is None
    assert j._tokenizer is None


# ---------- nan handling ----------


def test_parse_score_returns_nan_marker():
    """Confirm the NaN-on-failure contract — caller should treat as 'unscored'."""
    val = _parse_score("")
    assert isinstance(val, float)
    assert math.isnan(val)

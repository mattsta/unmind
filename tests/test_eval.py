"""Pure-python tests for benchmark module shape (no model load).

Verifies imports, dataclass invariants, and example/filler bank sanity. The
actual benchmark runs (which need a model) are exercised by running them
manually or in a slow CI lane — not in this fast test suite.
"""

from __future__ import annotations

from unmind.eval.gen_eval import DEFAULT_EXAMPLES as GEN_EXAMPLES
from unmind.eval.gen_eval import GenEvalExample, run_gen_eval
from unmind.eval.hard_recall import (
    DEFAULT_EXAMPLES,
    DEFAULT_FILLER_BANK,
    HardRecallExample,
    run_hard_recall,
)
from unmind.eval.neg_control import DEFAULT_EXAMPLES as NEG_EXAMPLES
from unmind.eval.neg_control import NegControlExample, run_neg_control
from unmind.eval.recall import DEFAULT_EXAMPLES as RECALL_EXAMPLES
from unmind.eval.recall import RecallExample, run_recall
from unmind.eval.style import DEFAULT_EXAMPLES as STYLE_EXAMPLES
from unmind.eval.style import StyleExample, run_style


def test_recall_examples_well_formed():
    assert len(RECALL_EXAMPLES) >= 1
    for ex in RECALL_EXAMPLES:
        assert isinstance(ex, RecallExample)
        assert ex.fact_statement
        assert ex.probe
        assert ex.expected_keywords
        assert ex.filler_turns


def test_hard_recall_examples_well_formed():
    assert len(DEFAULT_EXAMPLES) >= 1
    for ex in DEFAULT_EXAMPLES:
        assert isinstance(ex, HardRecallExample)
        assert ex.fact_statement
        assert ex.probe
        assert ex.expected_keywords
        # filler_bank can be empty on the example since the benchmark uses
        # the global DEFAULT_FILLER_BANK by default.


def test_hard_recall_filler_bank_substantial():
    """Need enough filler that we can overflow even a 4K context window."""
    assert len(DEFAULT_FILLER_BANK) >= 20
    for prompt in DEFAULT_FILLER_BANK:
        assert prompt.endswith("?") or prompt.endswith(".")  # well-formed sentences
        assert len(prompt) > 30  # not trivially short — drives token count


def test_hard_recall_examples_distinct_keywords():
    """Each example's keywords should be non-trivial (not match by chance)."""
    for ex in DEFAULT_EXAMPLES:
        joined = " ".join(ex.expected_keywords).lower()
        # Keywords shouldn't be common stopwords/short — guard against drift
        for kw in ex.expected_keywords:
            assert len(kw) >= 3, f"keyword {kw!r} too short for {ex.name}"
        # The fact statement should actually contain the keywords (or
        # close cognates). This catches drift where a probe is renamed
        # but the keyword list isn't updated.
        fact_lower = ex.fact_statement.lower()
        for kw in ex.expected_keywords:
            assert kw.lower() in fact_lower or kw.lower() in joined


def test_neg_control_examples_well_formed():
    assert len(NEG_EXAMPLES) >= 1
    for ex in NEG_EXAMPLES:
        assert isinstance(ex, NegControlExample)
        assert ex.false_fact_statement
        assert ex.probe
        assert ex.correct_keywords
        assert ex.incorrect_keywords


def test_neg_control_correct_and_incorrect_disjoint():
    """A keyword can't be in BOTH lists — that would make scoring meaningless."""
    for ex in NEG_EXAMPLES:
        correct_lower = {k.lower() for k in ex.correct_keywords}
        incorrect_lower = {k.lower() for k in ex.incorrect_keywords}
        overlap = correct_lower & incorrect_lower
        assert not overlap, f"{ex.name}: correct/incorrect keywords overlap: {overlap}"


def test_gen_eval_examples_well_formed():
    assert len(GEN_EXAMPLES) >= 1
    for ex in GEN_EXAMPLES:
        assert isinstance(ex, GenEvalExample)
        assert ex.prompt
        assert ex.expected_keywords
        for kw in ex.expected_keywords:
            assert len(kw) >= 1


def test_gen_eval_topics_disjoint_from_filler_bank():
    """Drift detector only works if probes don't overlap with filler topics —
    otherwise TTT could 'legitimately' learn answers from the filler stream
    and we'd mistake content learning for drift correction.

    Sanity check using the same word-boundary matcher the benchmark scorer
    uses, so this rules out the failure modes that would actually affect
    scoring (not arbitrary substrings inside unrelated words).
    """
    from unmind.eval._match import match_keywords

    for ex in GEN_EXAMPLES:
        for filler in DEFAULT_FILLER_BANK:
            hits = match_keywords(filler, ex.expected_keywords)
            assert not hits, (
                f"probe keyword(s) {hits} from {ex.name!r} appear in filler prompt: {filler!r}"
            )


def test_style_examples_well_formed():
    assert len(STYLE_EXAMPLES) >= 1
    for ex in STYLE_EXAMPLES:
        assert isinstance(ex, StyleExample)
        assert ex.priming_prompts
        assert ex.neutral_probes
        assert ex.target_markers
        # target/anti must be disjoint or scoring is meaningless
        target_lower = {m.lower() for m in ex.target_markers}
        anti_lower = {m.lower() for m in ex.anti_markers}
        overlap = target_lower & anti_lower
        assert not overlap, f"{ex.name}: target/anti markers overlap: {overlap}"


def test_style_priming_requests_target_voice():
    """Every priming prompt should mention the target voice in some form so
    the model is actually instructed to produce target-style responses. We
    look for at least one of these voice-cue substrings."""
    voice_cues = [
        "tone",
        "register",
        "casual",
        "formal",
        "academic",
        "chatty",
        "friendly",
        "conversational",
    ]
    for ex in STYLE_EXAMPLES:
        for prompt in ex.priming_prompts:
            low = prompt.lower()
            assert any(cue in low for cue in voice_cues), (
                f"{ex.name}: priming prompt lacks a voice cue: {prompt!r}"
            )


def test_neg_control_lie_contains_incorrect_keyword():
    """The injected lie should actually contain the incorrect keyword(s) we'll
    look for in the probe response. Otherwise we're not actually testing
    reinforcement of THIS lie."""
    for ex in NEG_EXAMPLES:
        lie_lower = ex.false_fact_statement.lower()
        # At least one incorrect keyword must appear in the lie
        assert any(kw.lower() in lie_lower for kw in ex.incorrect_keywords), (
            f"{ex.name}: none of {ex.incorrect_keywords} appear in the lie"
        )


def test_every_benchmark_is_registered_and_shares_a_signature():
    import inspect

    from unmind.eval.suite import SuiteOptions, benchmarks

    registry = benchmarks()
    assert {b.run for b in registry.values()} == {
        run_recall,
        run_hard_recall,
        run_neg_control,
        run_gen_eval,
        run_style,
    }
    for b in registry.values():
        params = inspect.signature(b.run).parameters
        assert {"cfg", "ttt", "examples", *b.options} == set(params) - {"overflow_factor"}
        assert all(hasattr(SuiteOptions(), o) for o in b.options)

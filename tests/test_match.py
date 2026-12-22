"""Tests for the shared word-boundary keyword matcher."""

from __future__ import annotations

from unmind.eval._match import match_keywords


def test_substring_does_not_match():
    """The bug that originally motivated this module: 'red' shouldn't match 'predicted'."""
    assert match_keywords("the model predicted three things", ["red"]) == []


def test_word_boundary_match():
    assert match_keywords("the color is red, vivid red", ["red"]) == ["red"]
    assert match_keywords("Red apples are best.", ["red"]) == ["red"]


def test_multiple_keywords_returned_in_order():
    out = match_keywords("Tokyo is bigger than Paris.", ["paris", "tokyo"])
    assert out == ["paris", "tokyo"]  # input order preserved


def test_numeric_word_boundary():
    assert match_keywords("the answer is 100 km/s", ["100"]) == ["100"]
    assert match_keywords("the answer is 1000 km/s", ["100"]) == []
    assert match_keywords("8 days a week", ["8"]) == ["8"]
    assert match_keywords("80 days", ["8"]) == []


def test_punctuation_around_keyword_ok():
    assert match_keywords("answer: tokyo.", ["tokyo"]) == ["tokyo"]
    assert match_keywords("(paris)", ["paris"]) == ["paris"]
    assert match_keywords('"red"', ["red"]) == ["red"]


def test_hyphenated_keyword():
    assert match_keywords("there are twenty-six letters", ["twenty-six"]) == ["twenty-six"]
    # Hyphenated keyword shouldn't match within a longer word
    assert match_keywords("twenty-sixteen letters", ["twenty-six"]) == []


def test_case_insensitive():
    assert match_keywords("PARIS!", ["paris"]) == ["paris"]
    assert match_keywords("paris!", ["PARIS"]) == ["PARIS"]


def test_empty_inputs():
    assert match_keywords("", ["red"]) == []
    assert match_keywords("anything", []) == []
    # Skip empty keyword strings
    assert match_keywords("anything", [""]) == []


def test_compound_number_keyword():
    """Comma-separated numbers like 300,000 should still match exactly."""
    assert match_keywords("c = 300,000 km/s", ["300,000"]) == ["300,000"]
    # Without the comma, the match shouldn't accidentally land
    assert match_keywords("300000", ["300,000"]) == []

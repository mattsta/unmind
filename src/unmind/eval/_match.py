"""Shared keyword-matching utility for benchmark scoring.

Substring matching is unsafe on real model outputs — `"red"` matches
`"predicted"`, `"12"` matches `"120"`, etc., producing spurious score lifts.
This module uses non-word-boundary lookahead/lookbehind so a keyword only
counts as matched when it sits at a word boundary, regardless of surrounding
punctuation.

`match_keywords(text, keywords)` returns the matched keywords (case-
insensitively); single keywords with embedded punctuation like `"twenty-six"`
or `"300,000"` work correctly because `re.escape` makes the keyword literal
and the surrounding `(?<!\\w)` / `(?!\\w)` only fire on adjacent word
characters.
"""

from __future__ import annotations

import re


def match_keywords(text: str, keywords: list[str]) -> list[str]:
    """Return the keywords that appear in `text` at a word boundary.

    Case-insensitive. Order matches the input `keywords` list. Empty input
    returns an empty list. Examples:

        match_keywords("predicted", ["red"]) == []
        match_keywords("the color is red", ["red"]) == ["red"]
        match_keywords("100 km/s", ["100"]) == ["100"]
        match_keywords("the answer is 1000", ["100"]) == []
        match_keywords("twenty-six!", ["twenty-six"]) == ["twenty-six"]
    """
    matched: list[str] = []
    low = text.lower()
    for kw in keywords:
        if not kw:
            continue
        kw_low = kw.lower()
        pattern = rf"(?<!\w){re.escape(kw_low)}(?!\w)"
        if re.search(pattern, low):
            matched.append(kw)
    return matched


def score_all(text: str, keywords: list[str]) -> float:
    """Fraction of `keywords` present. For facts made of several required parts,
    e.g. `["7341", "9082"]`."""
    return len(match_keywords(text, keywords)) / len(keywords) if keywords else 0.0


def score_any(text: str, alternatives: list[str]) -> float:
    """1.0 if any alternative is present. For interchangeable spellings of one
    answer, e.g. `["4", "four"]`, where requiring all would cap a correct
    response at 0.5."""
    return 1.0 if match_keywords(text, alternatives) else 0.0

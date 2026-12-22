"""Tests for RAG-over-replay.

Pure-python: ranking + formatting are deterministic and have zero model
dependency. End-to-end "does it improve recall" is empirical work for the
benchmark suite.
"""

from __future__ import annotations

import pytest

from unmind.memory_reader import (
    TokenOverlapReader,
    _tokenize,
    format_as_system_context,
    make_reader,
    select_top_k,
)
from unmind.state import ReplayEntry, Turn, TurnPair

# ---------- _tokenize ----------


def test_tokenize_lowercases_and_filters_stopwords():
    assert _tokenize("The Quick Brown Fox") == ["quick", "brown", "fox"]


def test_tokenize_keeps_alphanumeric_strips_punctuation():
    assert _tokenize("hello, world! 123") == ["hello", "world", "123"]


def test_tokenize_underscore_kept():
    assert _tokenize("snake_case_id") == ["snake_case_id"]


def test_tokenize_empty():
    assert _tokenize("") == []
    assert _tokenize("the and of") == []  # all stopwords


# ---------- helpers ----------


def _entry(user: str, asst: str, *, seq: int = 0, weight: float = 1.0) -> ReplayEntry:
    return ReplayEntry(
        pair=TurnPair(
            user_turn=Turn(role="user", content=user),
            assistant_turn=Turn(role="assistant", content=asst),
        ),
        weight=weight,
        seq=seq,
    )


# ---------- TokenOverlapReader ----------


def test_overlap_ranks_high_match_first():
    reader = TokenOverlapReader()
    entries = [
        _entry("I love red boats", "Red boats are nice", seq=1),
        _entry("My favorite color is teal", "Teal is great", seq=2),
        _entry("Programming is fun", "Yes, very fun", seq=3),
    ]
    ranked = reader.rank("What was my favorite color?", entries)
    # The teal entry should rank first — "color" matches.
    assert ranked[0][1].seq == 2


def test_overlap_excludes_zero_score_entries():
    reader = TokenOverlapReader()
    entries = [
        _entry("apple banana", "fruit", seq=1),
        _entry("car truck", "vehicle", seq=2),
    ]
    ranked = reader.rank("apple", entries)
    # Only the apple entry has overlap.
    assert len(ranked) == 1
    assert ranked[0][1].seq == 1


def test_overlap_empty_query_returns_nothing():
    reader = TokenOverlapReader()
    entries = [_entry("hi", "hello", seq=1)]
    assert reader.rank("", entries) == []
    assert reader.rank("the and of", entries) == []  # all stopwords


def test_overlap_empty_entries_returns_nothing():
    reader = TokenOverlapReader()
    assert reader.rank("apple", []) == []


def test_overlap_normalization_handles_long_entries():
    """A long entry with one matching token shouldn't dominate a short
    entry with two matching tokens — Jaccard-flavoured cosine normalises."""
    reader = TokenOverlapReader()
    long_entry = _entry(
        "long " + " ".join(["padding"] * 50) + " teal",
        "asst",
        seq=1,
    )
    short_entry = _entry("teal color preference", "noted", seq=2)
    ranked = reader.rank("What is my color teal preference?", [long_entry, short_entry])
    # Short entry should outrank long entry.
    assert ranked[0][1].seq == 2


# ---------- select_top_k ----------


def test_select_top_k_truncates():
    reader = TokenOverlapReader()
    entries = [_entry("alpha", "x", seq=i) for i in range(5)] + [
        _entry("alpha beta gamma", "y", seq=99)
    ]  # higher overlap
    top = select_top_k(reader, "alpha", entries, k=3)
    assert len(top) == 3


def test_select_top_k_zero_returns_empty():
    reader = TokenOverlapReader()
    entries = [_entry("alpha", "x", seq=1)]
    assert select_top_k(reader, "alpha", entries, k=0) == []


def test_select_top_k_negative_returns_empty():
    reader = TokenOverlapReader()
    entries = [_entry("alpha", "x", seq=1)]
    assert select_top_k(reader, "alpha", entries, k=-3) == []


def test_select_top_k_fewer_than_k_returns_all_scoring():
    reader = TokenOverlapReader()
    entries = [_entry("alpha beta", "x", seq=1)]
    top = select_top_k(reader, "alpha", entries, k=10)
    assert len(top) == 1


# ---------- format_as_system_context ----------


def test_format_empty_entries_returns_empty_string():
    assert format_as_system_context([]) == ""


def test_format_includes_user_and_assistant_lines():
    entries = [
        _entry("hello", "hi back", seq=1),
        _entry("what is teal", "a colour", seq=2),
    ]
    text = format_as_system_context(entries)
    assert "User said: hello" in text
    assert "You replied: hi back" in text
    assert "User said: what is teal" in text
    assert "[1]" in text and "[2]" in text


def test_format_custom_header():
    entries = [_entry("x", "y", seq=1)]
    text = format_as_system_context(entries, header="Custom header here:")
    assert text.startswith("Custom header here:")


# ---------- make_reader ----------


def test_make_reader_token_overlap():
    r = make_reader("token_overlap")
    assert isinstance(r, TokenOverlapReader)


def test_make_reader_unknown_raises():
    with pytest.raises(ValueError, match="unknown memory reader"):
        make_reader("totally-bogus")

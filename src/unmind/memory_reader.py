"""RAG-over-replay — surface past turns into generation.

A `MemoryReader` ranks replay-buffer entries by similarity to the current
user message and returns the top-K as system-message context. Net effect:
the model gets to "read its own past turns" at decode time, not just as
training material. Useful when:

  - The user asks about something they mentioned many turns ago (long-horizon
    recall) and TTT hasn't yet absorbed it deeply;
  - You want a hybrid LoRA + RAG setup — the adapter slowly absorbs while
    retrieved context handles the long tail.

Design:

  - **Strategy pattern**: `MemoryReader` is a Protocol. The default
    implementation is `TokenOverlapReader` — pure-stdlib, deterministic,
    no extra dependencies. Future readers (embedding-based, BM25,
    learned-rerankers) can plug in without changing the runtime.
  - **Pure ranking**: `rank()` returns `[(score, entry), ...]` — the
    runtime decides how many to take and how to format them. No I/O, no
    model dependency.
  - **No state mutation**: ranking + formatting are read-only over the
    replay buffer. Safe to call from any context.

The runtime gates on `cfg.generate.memory_top_k`. 0 (default) disables
retrieval; values >= 1 retrieve and prepend that many entries.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Protocol, runtime_checkable

from .state import ReplayEntry

# Minimal stopword list — common conversational filler that doesn't
# discriminate between turns. Aggressive filtering hurts recall on short
# prompts; conservative is right.
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "and",
        "or",
        "but",
        "if",
        "then",
        "else",
        "of",
        "to",
        "in",
        "on",
        "at",
        "by",
        "for",
        "with",
        "from",
        "as",
        "this",
        "that",
        "these",
        "those",
        "i",
        "me",
        "my",
        "you",
        "your",
        "he",
        "she",
        "it",
        "we",
        "they",
        "do",
        "does",
        "did",
        "have",
        "has",
        "had",
        "can",
        "could",
        "would",
        "should",
        "will",
        "shall",
        "may",
        "might",
        "must",
        "what",
        "when",
        "where",
        "why",
        "how",
        "who",
        "which",
        "no",
        "not",
    }
)
_TOKEN_PATTERN = re.compile(r"[A-Za-z0-9_]+")


def _tokenize(text: str) -> list[str]:
    """Lowercase + alphanumeric tokens minus stopwords. Stable + cheap."""
    return [t for t in _TOKEN_PATTERN.findall(text.lower()) if t not in _STOPWORDS]


@runtime_checkable
class MemoryReader(Protocol):
    """Strategy for ranking replay entries against a query."""

    name: str

    def rank(
        self,
        query: str,
        entries: Iterable[ReplayEntry],
    ) -> list[tuple[float, ReplayEntry]]:
        """Return entries with similarity scores, highest first.

        Entries with score 0.0 should be dropped (no overlap → no signal).
        """


class TokenOverlapReader:
    """Score by Jaccard-flavoured token overlap, ignoring stopwords.

    For each entry, we tokenize `user_turn + assistant_turn` and compute
    `|q ∩ e| / sqrt(|q| * |e|)` — cosine over set indicator vectors. Cheap,
    no model required, and surprisingly robust for short conversational
    queries. Empty-token cases score 0.

    Why not raw |intersection|? On a buffer where everything mentions one
    common topic, raw overlap rewards verbose entries. The cosine
    normalization keeps the rankings stable regardless of entry length.
    """

    name = "token_overlap"

    def rank(
        self,
        query: str,
        entries: Iterable[ReplayEntry],
    ) -> list[tuple[float, ReplayEntry]]:
        q_tokens = set(_tokenize(query))
        if not q_tokens:
            return []
        q_size = len(q_tokens)
        scored: list[tuple[float, ReplayEntry]] = []
        for e in entries:
            text = f"{e.pair.user_turn.content} {e.pair.assistant_turn.content}"
            e_tokens = set(_tokenize(text))
            if not e_tokens:
                continue
            overlap = len(q_tokens & e_tokens)
            if overlap == 0:
                continue
            score = overlap / (q_size * len(e_tokens)) ** 0.5
            scored.append((score, e))
        scored.sort(key=lambda t: t[0], reverse=True)
        return scored


def select_top_k(
    reader: MemoryReader,
    query: str,
    entries: Iterable[ReplayEntry],
    k: int,
) -> list[ReplayEntry]:
    """Convenience: rank + truncate. Returns just the entries (sorted).

    `k <= 0` returns an empty list. If fewer than `k` entries score above
    zero, returns however many did — never pads.
    """
    if k <= 0:
        return []
    ranked = reader.rank(query, entries)
    return [e for _, e in ranked[:k]]


def format_as_system_context(
    entries: list[ReplayEntry],
    *,
    header: str = "Relevant prior context from this user (most-relevant first):",
) -> str:
    """Render retrieved entries as a single string suitable for a system message.

    Returns an empty string when `entries` is empty — caller should skip
    prepending anything in that case.
    """
    if not entries:
        return ""
    lines = [header]
    for i, e in enumerate(entries, start=1):
        lines.append(f"[{i}] User said: {e.pair.user_turn.content}")
        lines.append(f"    You replied: {e.pair.assistant_turn.content}")
    return "\n".join(lines)


def make_reader(name: str) -> MemoryReader:
    """Factory: build a reader by name. Single source for runtime + tests."""
    if name == "token_overlap":
        return TokenOverlapReader()
    raise ValueError(f"unknown memory reader {name!r}; expected one of: token_overlap")

"""Prompt windowing: fit a conversation into a token budget by evicting old turns.

This is a benchmark-validity dependency, not only a performance one. Recall
benchmarks claim "the fact left the prompt"; that is only true if this function
never returns a prompt over budget while more than one turn remains.
"""

from __future__ import annotations

from typing import Any, NamedTuple

Message = dict[str, str]


class FittedPrompt(NamedTuple):
    text: str
    tokens: int
    evicted_turns: int


def count_tokens(tokenizer: Any, messages: list[Message]) -> int:
    """Token count of `messages` rendered through the live chat template."""
    return _ntok(tokenizer, _render(tokenizer, messages))


def fit_prompt(
    tokenizer: Any, messages: list[Message], budget: int, *, fast: bool = True
) -> FittedPrompt:
    """Render `messages` to a prompt of at most `budget` tokens.

    Evicts the OLDEST non-system turns first. System messages and the most
    recent turn are always kept, so a single turn larger than the budget is
    returned over budget rather than silently dropped.

    `fast` skips most of the render+tokenize passes: it first drops turns by
    summed CONTENT tokens, which under-counts the rendered total (no role
    headers), so it can never evict too much. The exact loop then finishes the
    job, giving both modes the same terminal guarantee.
    """
    text = _render(tokenizer, messages)
    n = _ntok(tokenizer, text)
    if n <= budget:
        return FittedPrompt(text, n, 0)

    system = [m for m in messages if m.get("role") == "system"]
    rest = [m for m in messages if m.get("role") != "system"]
    evicted = 0

    if fast:
        content = [
            len(tokenizer(m.get("content", ""), add_special_tokens=False)["input_ids"])
            for m in rest
        ]
        estimate = (_ntok(tokenizer, _render(tokenizer, system)) if system else 0) + sum(content)
        while evicted < len(rest) - 1 and estimate > budget:
            estimate -= content[evicted]
            evicted += 1
        rest = rest[evicted:]
        text = _render(tokenizer, system + rest)
        n = _ntok(tokenizer, text)

    while n > budget and len(rest) > 1:
        rest = rest[1:]
        evicted += 1
        text = _render(tokenizer, system + rest)
        n = _ntok(tokenizer, text)
    return FittedPrompt(text, n, evicted)


def _render(tokenizer: Any, messages: list[Message]) -> str:
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def _ntok(tokenizer: Any, text: str) -> int:
    return len(tokenizer(text, return_tensors=None)["input_ids"])

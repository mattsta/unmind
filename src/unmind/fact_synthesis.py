"""Self-supervised (query -> fact) synthesis (the 'retrieval path' objective).

The empirical finding (docs/RESULTS.md "Mechanism"): per-turn SFT trains
`P(response | prompt)` and NTP trains the fact tokens only from their own
context — neither builds a `probe-shaped-query -> fact` mapping, so a
user-stated fact isn't recallable after it leaves the window. Training
synthesized `(question, answer)` pairs with the ANSWER as the SFT target fixes
that; the first positive recall (docs/RESULTS.md) came from exactly this.

Fidelity is the lever now. The model paraphrases multi-word facts ("a Bayesian
approach" instead of "Bayesian flow networks"), and a paraphrased target never
matches the probe. So we enforce VERBATIM answers: snap each answer to the
literal span in the user's message, and DROP any pair whose answer is not a
substring (no heuristic salvage — explicit-over-implicit). A content-free
fallback guarantees the fact is still trained as a target when the model's Q/A
generation produces nothing usable.

Pure-ish utility: one greedy `model.generate` + deterministic string work. No
state, no optimizer — `Runtime` decides when to call it and how to train on it.
"""

from __future__ import annotations

import re

import torch

_INSTRUCTION = (
    "The user just told you something. Write up to {n} concise question-and-answer "
    "pairs that would let you recall the key fact(s) later, even with no other "
    "context. Copy the exact wording of the fact from the user's message as the "
    "answer — do not paraphrase, expand, or summarise. Format EXACTLY as repeated "
    "lines:\n"
    "Q: <question>\n"
    "A: <answer>\n\n"
    'User said: "{msg}"'
)

# Content-free fallback probe — deliberately carries NO benchmark phrasing, so
# enabling synthesis never teaches to a specific probe's wording.
_FALLBACK_PROBE = "What did the user just tell me to remember?"

# A `Q:` line followed by its `A:`; the answer may span continuation lines that
# do NOT start a new `Q:`/`A:`. Case-insensitive; prose between pairs is skipped.
_QA_RE = re.compile(
    r"Q:\s*(?P<q>[^\n]+?)\s*\n+\s*A:\s*(?P<a>[^\n]+(?:\n(?!\s*[QA]:)[^\n]+)*)",
    re.IGNORECASE,
)

# Wrapping quotes/backticks/whitespace a model tends to add around a span.
_WRAP = "".join(['"', "'", "`", " ", "\t"])


def _clean(s: str) -> str:
    """Collapse whitespace and strip wrapping quotes/backticks. Keeps internal
    and trailing punctuation (so a question keeps its '?')."""
    return " ".join(s.split()).strip(_WRAP)


def parse_qa(text: str, max_pairs: int) -> list[tuple[str, str]]:
    """Extract `(question, answer)` pairs from a model's `Q:/A:` output.

    Tolerant of surrounding prose, multi-line answers, and wrapping quotes.
    Dedups on the normalised pair (first-seen order) and drops empties. Returns
    at most `max_pairs`.
    """
    out: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for m in _QA_RE.finditer(text):
        q = _clean(m.group("q"))
        a = _clean(m.group("a"))
        if not q or not a:
            continue
        key = (q.lower(), a.lower())
        if key in seen:
            continue
        seen.add(key)
        out.append((q, a))
        if len(out) >= max_pairs:
            break
    return out


def snap_answer(answer: str, user_message: str) -> str | None:
    """Return the literal, case-preserving span of `user_message` equal to
    `answer` (case-insensitive), or `None` if `answer` is not a substring.

    Mandatory-or-drop: there is no heuristic salvage. A pair whose answer the
    model paraphrased (not a verbatim span) returns `None` and is dropped, so a
    rehearsed/trained target is ALWAYS the user's exact phrasing.
    """
    a = answer.strip(_WRAP).rstrip(".,;:!?").strip(_WRAP)
    if not a:
        return None
    idx = user_message.lower().find(a.lower())
    if idx == -1:
        return None
    return user_message[idx : idx + len(a)]


def _salient_span(user_message: str) -> str:
    """Best-effort fact span for the fallback pair: a quoted span, else a
    numeric/code-like token, else the trimmed whole message (always verbatim)."""
    msg = user_message.strip()
    quoted = re.search(r"['\"](.+?)['\"]", msg)
    if quoted and quoted.group(1).strip():
        return quoted.group(1).strip()
    numeric = re.search(r"\b[\w-]*\d[\w-]*\b", msg)  # has a digit (passcode, codename, year)
    if numeric:
        return numeric.group(0)
    return msg


def synthesize_qa_pairs(
    model,
    tokenizer,
    user_message: str,
    *,
    max_pairs: int = 2,
    max_new_tokens: int = 96,
    prompt_max_tokens: int = 1024,
    verbatim_answers: bool = True,
    fallback_on_empty: bool = True,
) -> list[tuple[str, str]]:
    """Distil `user_message` into up to `max_pairs` `(question, answer)` pairs.

    Greedy single generation (deterministic). With `verbatim_answers`, each
    answer is snapped to the literal user span or the pair is dropped. With
    `fallback_on_empty`, when nothing usable survives, returns one content-free
    `(generic probe, salient verbatim span)` pair (NO extra model call). The
    caller puts the model in inference mode and trains on the result.
    """
    msgs = [{"role": "user", "content": _INSTRUCTION.format(n=max_pairs, msg=user_message)}]
    prompt_text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(
        prompt_text, return_tensors="pt", truncation=True, max_length=prompt_max_tokens
    ).to(model.device)
    prompt_len = int(inputs["input_ids"].shape[1])

    with torch.no_grad():
        out = model.generate(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_new_tokens=max_new_tokens,
            do_sample=False,  # deterministic synthesis (reproducible benchmarks)
            pad_token_id=tokenizer.eos_token_id,
        )
    text = tokenizer.decode(out[0][prompt_len:], skip_special_tokens=True)

    pairs: list[tuple[str, str]] = []
    for q, a in parse_qa(text, max_pairs):
        if verbatim_answers:
            snapped = snap_answer(a, user_message)
            if snapped is None:
                continue  # paraphrase — drop (fallback covers the empty case)
            pairs.append((q, snapped))
        else:
            pairs.append((q, a))

    if not pairs and fallback_on_empty:
        return [(_FALLBACK_PROBE, _salient_span(user_message))]
    return pairs

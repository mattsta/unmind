"""Reverse-loop prompt rewriting.

The forward TTT loop adapts the model to the user. The reverse loop
adapts the user (their prompts) to the model: before generation, rewrite
the user's message into a form the current adapter is best-positioned to
handle. Net effect: a zero-grad alternative to TTT for cases where
adapter drift is too risky.

Design:

  - Pure function: `rewrite_message(model, tokenizer, message, ...) -> str`.
    Takes the live model + tokenizer and a single user message; returns
    a rewritten version. No side effects, no state mutation.
  - Conservative by default: instruction asks for clarification only,
    not paraphrase or summary, so the rewrite is faithful to user intent.
  - Defensive parsing: model output is text, often with preamble like
    "Sure, here's the rewrite: ..." — `_extract_rewrite` strips common
    wrappers and falls back to the raw response if the parse fails.
  - Bounded: `max_new_tokens` (default 96) caps cost. If the rewrite is
    longer than the original by more than `max_growth_factor`, the
    original is returned (the rewrite "ran away" — not a useful signal).

Usage from Runtime is optional — gated by `cfg.generate.rewrite_prompt`.
The original user message stays in `state.turns` and the replay buffer;
only the prompt fed to `model.generate` for THIS turn uses the rewrite.
"""

from __future__ import annotations

import logging
from typing import Any

import torch

log = logging.getLogger(__name__)


_DEFAULT_REWRITE_INSTRUCTION = (
    "Rewrite the user's message below so that the intent is unambiguous "
    "and any vague references are made specific. Preserve the original "
    "meaning. Do NOT add new requirements. Do NOT answer the message. "
    "Output ONLY the rewritten message, with no preamble or quotation "
    "marks."
)


def rewrite_message(
    model: Any,
    tokenizer: Any,
    message: str,
    *,
    max_new_tokens: int = 96,
    max_growth_factor: float = 4.0,
    instruction: str = _DEFAULT_REWRITE_INSTRUCTION,
) -> str:
    """Use `model` to rewrite `message`. Returns the rewrite or the original.

    The rewrite call uses deterministic decoding (`do_sample=False`,
    `temperature=1.0`) — for a canonicalization step, sampling adds noise
    without value. Inference mode only: no gradients computed.

    Falls back to the original message when:
      - the model emits an empty / whitespace-only output;
      - the rewrite is more than `max_growth_factor` times longer than
        the original (rewrite "ran away" — usually means the model started
        answering instead of rewriting);
      - any exception occurs during generation.

    Caller should run the model in inference mode (no adapter training
    flags); this function does NOT toggle backend modes — that's the
    runtime's job.
    """
    if not message.strip():
        return message
    try:
        chat = [
            {"role": "user", "content": f"{instruction}\n\nOriginal:\n{message}"},
        ]
        prompt_text = tokenizer.apply_chat_template(
            chat, tokenize=False, add_generation_prompt=True
        )
        inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)
        prompt_tokens = int(inputs["input_ids"].shape[1])
        with torch.no_grad():
            output_ids = model.generate(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=1.0,
                pad_token_id=tokenizer.eos_token_id,
            )
        new_tokens = output_ids[0][prompt_tokens:]
        text = tokenizer.decode(new_tokens, skip_special_tokens=True)
    except Exception as e:
        log.warning("prompt_rewrite generate failed (%s); falling back to original", e)
        return message

    rewritten = _extract_rewrite(text)
    if not rewritten.strip():
        return message
    if len(rewritten) > len(message) * max_growth_factor:
        log.info(
            "prompt_rewrite output exceeded %.1fx original length; falling back",
            max_growth_factor,
        )
        return message
    return rewritten


def _extract_rewrite(raw_output: str) -> str:
    """Strip common preambles / quote wrappers from the model's response.

    The instruction asks for "no preamble or quotation marks" but small
    instruct models often add them anyway. We trim:
      - leading "Rewrite:", "Rewritten message:", "Here's the rewrite:" etc.
      - leading/trailing single or double quotes
      - leading/trailing whitespace
    """
    text = raw_output.strip()
    # Common prefix patterns — case-insensitive single-line matches.
    prefixes = [
        "rewrite:",
        "rewritten:",
        "rewritten message:",
        "rewritten version:",
        "here's the rewrite:",
        "here is the rewrite:",
        "here's the rewritten message:",
        "here is the rewritten message:",
    ]
    lower = text.lower()
    for prefix in prefixes:
        if lower.startswith(prefix):
            text = text[len(prefix) :].lstrip()
            break
    # Strip wrapping quotes — exact pairs only so we don't drop legitimate
    # interior quotes.
    if len(text) >= 2 and text[0] == text[-1] and text[0] in ("'", '"'):
        text = text[1:-1]
    return text.strip()

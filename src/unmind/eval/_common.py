"""Pieces shared by the benchmark modules."""

from __future__ import annotations

from unmind.config import UnmindConfig
from unmind.prompt_window import count_tokens
from unmind.runtime import Runtime


def configure(cfg: UnmindConfig, *, ttt: bool) -> UnmindConfig:
    """Copy `cfg` with the settings every benchmark needs.

    Greedy decode makes an on/off difference reproducible rather than a sampling
    draw. Benchmarks drive turns synchronously, so synthesis may run inline.
    """
    cfg = cfg.model_copy(deep=True)
    cfg.trigger.pre = "never"
    cfg.trigger.post = "always" if ttt else "never"
    cfg.generate.do_sample = False
    cfg.synthesis.require_async = False
    return cfg


async def probe_after_overflow(
    rt: Runtime,
    user_id: str,
    *,
    statement: str,
    probe: str,
    must_be_absent: list[str],
    filler_bank: list[str],
    overflow_factor: float,
    max_filler_turns: int,
) -> dict:
    """State something, bury it under filler turns, then ask about it.

    `valid_adapter_only` is the field that makes a score meaningful: true only
    if the conversation overflowed AND none of `must_be_absent` occurs in the
    exact prompt the model received. Otherwise the probe measured reading, not
    memory.
    """
    rt.reset_user(user_id)
    await rt.collect(user_id, statement)
    state = rt.load_user(user_id)
    window = rt.cfg.model.max_seq_length
    target = int(window * overflow_factor)

    filler_turns = 0
    tokens = count_tokens(rt.tokenizer, state.messages())
    while tokens < target and filler_turns < max_filler_turns:
        await rt.collect(user_id, filler_bank[filler_turns % len(filler_bank)])
        filler_turns += 1
        tokens = count_tokens(rt.tokenizer, state.messages())

    # Read before the probe trains: these describe the adapter being probed.
    updates, last_loss = state.update_count, state.last_loss
    response = await rt.collect(user_id, probe, force_post_update=False)
    prompt = state.diag.prompt_text.lower()
    in_prompt = any(k.lower() in prompt for k in must_be_absent)
    return {
        "user_id": user_id,
        "statement": statement,
        "probe": probe,
        "probe_response": response,
        "filler_turns_run": filler_turns,
        "max_seq_length": window,
        "tokens_at_probe": tokens,
        "context_overflow_ratio": tokens / window,
        "overflowed": tokens >= target,
        "fact_in_prompt": in_prompt,
        "valid_adapter_only": tokens >= target and not in_prompt,
        "update_count": updates,
        "last_loss": last_loss,
    }

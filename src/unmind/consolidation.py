"""Tier-to-tier distillation ("sleep cycle" consolidation).

The motivating idea: in multi-tier mode, the `ephemeral` tier drifts fast
on per-conversation content, while the `warm` tier should accumulate
slower, more reliable per-user signal. To move learning from fast to slow,
we run a *distillation* step:

    1. Sample N representative prompts from the user's replay buffer.
    2. Generate "teacher" responses with the src_tier active. These reflect
       what the fast tier has learned to produce.
    3. Train dst_tier on the (prompt, teacher_response) pairs via the same
       response-masked SFT loss the runtime uses for normal updates.
    4. The src_tier is unchanged; dst_tier moves toward producing
       src-like responses on representative inputs.

This is a pure read-then-train operation on the Runtime — it doesn't add
new turns to the conversation, doesn't touch persistent state outside
weight updates, and the Runtime's normal `_save_active` persists results.

SOLID notes:
- The module owns ONE responsibility: cross-tier distillation. Sampling,
  generation, and training all delegate to existing Runtime primitives;
  this module only orchestrates them.
- The function `consolidate` is a free function taking a Runtime — it
  doesn't subclass or wrap the runtime, so it's trivially testable in
  isolation and composable with future variants (e.g. distillation with
  external teacher models, distillation with verifier filtering).
- No I/O beyond what the runtime already does; persistence is the
  caller's choice via `rt.save_active()` afterward (Runtime.consolidate
  handles this for the public API path).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch

from .generation import hit_length_cap
from .losses import build_sft_batch, render_pair_for_sft
from .train_step import update

if TYPE_CHECKING:
    from .runtime import Runtime


@dataclass
class ConsolidationConfig:
    """Knobs for one consolidation run.

    Defaults aim for "do something sensible without much tuning":
    - 8 samples is enough to be more than stochastic, few enough to keep
      total wall time under ~30s on a small instruct model on MPS.
    - max_new_tokens=128 keeps teacher generation bounded.
    - max_steps_per_update reuses the runtime's train cfg for consistency.

    `confidence_threshold`: when set, drop
    any (prompt, teacher_response) pair whose teacher's mean surprise (in
    nats/token) exceeds the threshold BEFORE training. Lower threshold =
    stricter — only confident teacher outputs survive. `None` (default)
    disables filtering entirely. Tune against
    `unmind bench --benchmarks neg_control` to find a threshold that drops hallucinations
    without starving the training step.
    """

    n_samples: int = 8
    max_new_tokens: int = 128
    temperature: float = 0.0  # deterministic teacher generation by default
    do_sample: bool = False
    confidence_threshold: float | None = None


@dataclass
class ConsolidationResult:
    user_id: str
    src_tier: str
    dst_tier: str
    n_samples: int  # accepted samples that drove training
    samples_filtered: int  # rejected by confidence_threshold
    teacher_prompts: list[str]  # accepted prompts (post-filter)
    teacher_responses: list[str]  # accepted responses (post-filter)
    teacher_surprises: list[float]  # mean surprise per accepted response (nats/tok)
    losses: list[float]
    final_loss: float | None
    generation_ms: float
    training_ms: float

    def summary(self) -> dict[str, Any]:
        """JSON-friendly dict (drops large prompt/response fields)."""
        mean_surprise = (
            sum(self.teacher_surprises) / len(self.teacher_surprises)
            if self.teacher_surprises
            else None
        )
        return {
            "user_id": self.user_id,
            "src_tier": self.src_tier,
            "dst_tier": self.dst_tier,
            "n_samples": self.n_samples,
            "samples_filtered": self.samples_filtered,
            "n_losses": len(self.losses),
            "final_loss": self.final_loss,
            "mean_teacher_surprise": mean_surprise,
            "generation_ms": self.generation_ms,
            "training_ms": self.training_ms,
        }

    def detailed(self, response_chars: int = 200) -> dict[str, Any]:
        """Full record, with responses truncated for readability."""
        out = self.summary()
        out["losses"] = self.losses
        out["teacher_prompts"] = list(self.teacher_prompts)
        out["teacher_responses"] = [
            (r[:response_chars] + ("..." if len(r) > response_chars else ""))
            for r in self.teacher_responses
        ]
        out["teacher_surprises"] = list(self.teacher_surprises)
        return out


def consolidate(
    rt: Runtime,
    user_id: str,
    *,
    src_tier: str,
    dst_tier: str,
    config: ConsolidationConfig | None = None,
) -> ConsolidationResult:
    """Distill `src_tier`'s learning into `dst_tier` for one user.

    Steps:
      1. Validate state — runtime must be tiered, both tiers attached,
         src != dst, replay buffer non-empty.
      2. Sample up to `config.n_samples` user prompts from the replay
         buffer (capped at the buffer's actual size; the function is a
         no-op when the buffer is empty).
      3. With src_tier solo-active, generate a deterministic response
         per sampled prompt — these are the "teacher" outputs.
      4. With dst_tier in training mode, build an SFT batch from the
         (prompt, teacher_response) pairs and run one update cycle
         (`cfg.train.max_steps_per_update` SGD steps).
      5. Restore inference-active state (all tiers); persist via
         `rt.save_active()`.

    Returns a `ConsolidationResult` with per-step losses, generation +
    training timings, and the actual (prompt, response) pairs that
    drove the update.

    Edge cases:
      - Empty replay buffer → no-op result with `n_samples=0` and empty
        losses list. Distillation needs material to chew on; we don't
        invent prompts.
      - src_tier == dst_tier → ValueError (would be a no-op gradient
        descent of the model on its own output, which can collapse).
      - Either tier not attached → ValueError.
    """
    if not rt.is_tiered:
        raise ValueError("consolidate() requires multi-tier runtime; cfg.lora.tiers is None")
    assert rt.stack is not None

    cfg = config or ConsolidationConfig()

    if src_tier == dst_tier:
        raise ValueError(f"src_tier and dst_tier must differ, got both = {src_tier!r}")
    attached = rt.stack.attached_tiers
    for t in (src_tier, dst_tier):
        if t not in attached:
            raise ValueError(f"tier {t!r} is not attached; attached tiers: {attached}")

    # Step 1 — make user active so replay buffer + state are loaded.
    rt.load_user(user_id)
    state = rt.state
    assert state is not None

    # When src_tier has a per-tier buffer, sample from it (it's the
    # most representative source of "what the teacher has been training on").
    # Otherwise fall back to the global buffer.
    sample_buffer = state.replay_for(src_tier)

    if len(sample_buffer) == 0 or cfg.n_samples <= 0:
        return ConsolidationResult(
            user_id=user_id,
            src_tier=src_tier,
            dst_tier=dst_tier,
            n_samples=0,
            samples_filtered=0,
            teacher_prompts=[],
            teacher_responses=[],
            teacher_surprises=[],
            losses=[],
            final_loss=None,
            generation_ms=0.0,
            training_ms=0.0,
        )

    n_sampled = min(cfg.n_samples, len(sample_buffer))
    sampled = sample_buffer.sample(n_sampled)
    candidate_prompts = [tp.user_turn.content for tp in sampled]

    # Step 2 — teacher generation with src_tier solo-active. We also compute
    # mean surprise per response (nats/token) for the verifier-gated filter.
    rt.stack.set_inference_active([src_tier])
    rt.backend.for_inference()
    teacher_outputs: list[tuple[str, float, bool]] = []
    gen_t0 = time.perf_counter()
    for prompt in candidate_prompts:
        teacher_outputs.append(_generate_teacher_response(rt, prompt, cfg))
    generation_ms = (time.perf_counter() - gen_t0) * 1000

    # Step 2b — verifier-gated filter. When the
    # threshold is set, drop responses whose teacher surprise exceeds it.
    if cfg.confidence_threshold is not None:
        threshold = cfg.confidence_threshold
        accepted_idx = [i for i, (_, s, _) in enumerate(teacher_outputs) if s <= threshold]
    else:
        accepted_idx = list(range(len(teacher_outputs)))

    # An empty reply has nothing to teach but silence.
    accepted_idx = [i for i in accepted_idx if teacher_outputs[i][0].strip()]

    user_prompts = [candidate_prompts[i] for i in accepted_idx]
    teacher_responses = [teacher_outputs[i][0] for i in accepted_idx]
    teacher_surprises = [teacher_outputs[i][1] for i in accepted_idx]
    teacher_complete = [teacher_outputs[i][2] for i in accepted_idx]
    samples_filtered = len(candidate_prompts) - len(accepted_idx)

    # If filtering left us with nothing, bail with a no-op result so the
    # caller can see what happened (samples_filtered != 0 vs 0 is the signal).
    if not user_prompts:
        rt.activate_all()
        return ConsolidationResult(
            user_id=user_id,
            src_tier=src_tier,
            dst_tier=dst_tier,
            n_samples=0,
            samples_filtered=samples_filtered,
            teacher_prompts=[],
            teacher_responses=[],
            teacher_surprises=[],
            losses=[],
            final_loss=None,
            generation_ms=generation_ms,
            training_ms=0.0,
        )

    # Step 3 — train dst_tier on (prompt, teacher_response) pairs.
    optimizer = rt.activate_for_training(dst_tier)
    rt.backend.for_training()
    pairs: list[tuple[str, str]] = []
    for prompt, response, complete in zip(
        user_prompts, teacher_responses, teacher_complete, strict=True
    ):
        history = [{"role": "user", "content": prompt}]
        pairs.append(render_pair_for_sft(rt.tokenizer, history, response, complete=complete))

    batch = build_sft_batch(
        rt.tokenizer,
        pairs,
        max_length=rt.cfg.model.max_seq_length,
        device=rt.model.device,
    )
    train_t0 = time.perf_counter()
    # Use the dst_tier's resolved TrainStepConfig (per-tier overrides apply).
    train_cfg = rt.train_config_for(dst_tier)
    losses = update(rt.model, optimizer, batch, train_cfg)
    training_ms = (time.perf_counter() - train_t0) * 1000

    # Bookkeeping: consolidation IS a training event from the user's
    # perspective. Bump update_count and last_loss on shared state.
    state.update_count += 1
    if losses:
        state.last_loss = losses[-1]

    # Step 4 — restore inference and persist.
    rt.activate_all()
    rt.save_active()

    return ConsolidationResult(
        user_id=user_id,
        src_tier=src_tier,
        dst_tier=dst_tier,
        n_samples=len(user_prompts),
        samples_filtered=samples_filtered,
        teacher_prompts=user_prompts,
        teacher_responses=teacher_responses,
        teacher_surprises=teacher_surprises,
        losses=[float(loss) for loss in losses],
        final_loss=float(losses[-1]) if losses else None,
        generation_ms=generation_ms,
        training_ms=training_ms,
    )


def _generate_teacher_response(
    rt: Runtime, prompt: str, cfg: ConsolidationConfig
) -> tuple[str, float, bool]:
    """One-shot teacher generation with the currently-active tier(s).

    Returns `(response_text, mean_surprise_nats_per_token, complete)`, where
    `complete` is False if the reply was cut off by `max_new_tokens`. Mean surprise
    is the negative-log-probability averaged over the generated tokens —
    a direct measure of how confident the active adapters were in their
    output. Used by the verifier-gated filter to drop low-confidence
    teacher generations before they distill into the destination tier.

    Bypasses the runtime's TextIteratorStreamer to keep the consolidation
    code simple and synchronous — we don't need streaming here, we just
    need the final text + a confidence number.
    """
    import math as _math

    msgs = [{"role": "user", "content": prompt}]
    prompt_text = rt.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inputs = rt.tokenizer(prompt_text, return_tensors="pt").to(rt.model.device)
    prompt_tokens = int(inputs["input_ids"].shape[1])

    with torch.no_grad():
        out = rt.model.generate(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_new_tokens=cfg.max_new_tokens,
            temperature=cfg.temperature if cfg.do_sample else 1.0,
            do_sample=cfg.do_sample,
            pad_token_id=rt.tokenizer.eos_token_id,
            output_logits=True,
            return_dict_in_generate=True,
        )
    sequences = out.sequences
    new_tokens = sequences[0][prompt_tokens:]
    text = rt.tokenizer.decode(new_tokens, skip_special_tokens=True)

    # Compute mean surprise: -log p(chosen_token) averaged over generated
    # tokens. `out.logits` is the RAW (unwarped) per-step distribution — the
    # verifier gate must read true perplexity, not a temperature/top_p-warped
    # proxy, so it drops genuinely low-confidence teacher
    # generations rather than ones merely flattened by sampling settings.
    step_logits = getattr(out, "logits", None)
    log_probs: list[float] = []
    if step_logits and len(new_tokens) > 0:
        for step_idx, step_logit in enumerate(step_logits):
            if step_idx >= len(new_tokens):
                break
            token_id = int(new_tokens[step_idx].item())
            logits = step_logit[0].float()  # batch dim
            log_softmax = torch.nn.functional.log_softmax(logits, dim=-1)
            log_probs.append(float(log_softmax[token_id].item()))
    mean_neg_log_p = -sum(log_probs) / len(log_probs) if log_probs else _math.nan
    return text, mean_neg_log_p, not hit_length_cap(rt.model, new_tokens)

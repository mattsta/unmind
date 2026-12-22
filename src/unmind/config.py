"""Configuration — pydantic-validated single source of truth for all hyperparameters.

Every knob lives here. Modules consume sub-configs by reference; nothing else
should hold mutable defaults.

Validation philosophy: fail FAST and LOUD. Every numeric knob carries a
`Field(...)` bound so an out-of-range value raises a `ValidationError` at
construction time — before the expensive base-model load — rather than
surfacing as an opaque torch/peft error deep in a training step. Cross-field
invariants (e.g. `primary_tier` must be one of `tiers`) are enforced by
`@model_validator`.
"""

from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator


class BackendConfig(BaseModel):
    """Selects the model+LoRA implementation stack.

    - `auto` probes for CUDA + a working unsloth install; falls back to `hf`.
    - `unsloth` forces unsloth's FastLanguageModel (CUDA / ROCm / Intel only).
    - `hf` uses transformers + peft directly. Supports CUDA, MPS, and CPU.
    """

    kind: Literal["auto", "unsloth", "hf", "mlx"] = "auto"
    device: Literal["auto", "cuda", "mps", "cpu"] = "auto"


class ModelConfig(BaseModel):
    name: str = "unsloth/Llama-3.2-1B-Instruct"
    max_seq_length: int = Field(default=4096, ge=1)
    load_in_4bit: bool = True  # ignored by HF backend on non-CUDA devices
    dtype: str | None = None  # None → backend picks (bf16 cuda, fp16 mps, fp32 cpu)


class TierTrainOverrideConfig(BaseModel):
    """Per-tier optional overrides for `TrainStepConfig` fields.

    Each field defaults to `None` meaning "inherit the global value from
    `cfg.train`". Set any subset to specialise a tier (e.g. ephemeral with
    higher LR + fewer steps; cold with lower LR + more steps).
    """

    learning_rate: float | None = Field(default=None, gt=0)
    max_steps_per_update: int | None = Field(default=None, ge=1)
    weight_decay: float | None = Field(default=None, ge=0)
    grad_clip: float | None = Field(default=None, ge=0)
    optimizer: Literal["adamw_8bit", "adamw"] | None = None


class LoRATierConfig(BaseModel):
    """Per-tier hyperparameters for hierarchical adapter mode.

    Used by `LoRAConfig.tiers` to configure the AdapterStack.
    """

    r: int = Field(default=16, ge=1)
    lora_alpha: int = Field(default=32, ge=1)
    lora_dropout: float = Field(default=0.0, ge=0, lt=1)
    target_modules: list[str] = Field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )
    bias: Literal["none", "all", "lora_only"] = "none"
    # Inference-time additive scaling for this tier's LoRA contribution. peft's
    # natural scaling is `lora_alpha / r`; the effective forward scaling for a
    # tier active for inference is `(lora_alpha / r) * inference_weight`. 1.0 is
    # a no-op (the natural scaling). Applied by AdapterStack on every
    # `set_inference_active` and reset to the natural scaling for training.
    inference_weight: float = Field(default=1.0, ge=0)
    # Per-tier training overrides — fields with `None` inherit from `cfg.train`.
    # E.g. an "ephemeral" tier might use `train.learning_rate=5e-4,
    # train.max_steps_per_update=2` while "cold" uses `train.learning_rate=1e-5,
    # train.max_steps_per_update=8`.
    train: TierTrainOverrideConfig = Field(default_factory=TierTrainOverrideConfig)
    # Auto-reset on load. When True, every `load_user` for this tier
    # discards any persisted weights + optimizer state AND clears the tier's
    # private replay buffer, reverting to peft's pristine init. Intended for
    # the canonical "ephemeral" tier — fresh each session. The first save
    # after reset overwrites the on-disk record so the reset is durable across
    # runs. Defaults False (persistent behaviour).
    auto_reset_on_load: bool = False
    # Per-tier replay buffer. When set, this
    # tier gets its own private replay buffer using the supplied config —
    # post-update writes to it, replay sampling for this tier draws from it,
    # and the tier's `mix_ratio` governs the replay fraction for that tier.
    # When `None` (default), the tier shares the global `cfg.replay` buffer
    # AND the global `mix_ratio`. Useful pattern: ephemeral with a small
    # reservoir-policy buffer per session, cold with a larger
    # importance-policy buffer accumulating across sessions.
    replay: "ReplayConfig | None" = None


class LoRAConfig(BaseModel):
    r: int = Field(default=16, ge=1)
    lora_alpha: int = Field(default=32, ge=1)
    lora_dropout: float = Field(default=0.0, ge=0, lt=1)
    target_modules: list[str] = Field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )
    bias: Literal["none", "all", "lora_only"] = "none"
    use_gradient_checkpointing: Literal["unsloth", "true", "false"] = "unsloth"
    # Seeds LoRA initialisation on every backend. With greedy decode and
    # `cfg.replay.seed` set, this makes a run reproducible.
    random_state: int = 3407
    # QLoRA mode. When True AND the base model is
    # actually loaded in 4-bit (CUDA-only), the runtime calls peft's
    # `prepare_model_for_kbit_training` before attaching adapters. That
    # call sets `requires_grad=False` on the quantized base, casts
    # layer-norms / lm_head to fp32 for numerical stability, and arms
    # gradient-checkpointing input grad hooks. Without it, training on
    # 4-bit bases tends to NaN or stall after many micro-updates.
    # Has no effect when load_in_4bit doesn't take (e.g. on MPS / CPU)
    # — the runtime will warn rather than fail silently.
    qlora: bool = False
    # Hierarchical adapters. When None, the runtime
    # uses the single-adapter path. When set, each tier becomes a
    # separately-trainable LoRA, summed at the forward pass.
    tiers: dict[str, LoRATierConfig] | None = None
    # When `tiers` is set, this names the tier post-update writes to by
    # default. Pre-update uses the same default. Callers can override via
    # `Runtime.turn(target_tier=...)`. Must be one of `tiers` keys (validated).
    primary_tier: str = "default"

    @model_validator(mode="after")
    def _check_primary_tier(self) -> "LoRAConfig":
        if self.tiers is not None and self.primary_tier not in self.tiers:
            raise ValueError(
                f"primary_tier={self.primary_tier!r} is not one of the configured "
                f"tiers {sorted(self.tiers)}. Set cfg.lora.primary_tier to a tier key."
            )
        return self


class TrainStepConfig(BaseModel):
    learning_rate: float = Field(default=1e-4, gt=0)
    optimizer: Literal["adamw_8bit", "adamw"] = "adamw_8bit"
    # Post/pre-update loss objective.
    #   "sft"  — response-masked SFT: trains P(response | prompt); the prompt
    #            (incl. user-stated facts) is masked to -100. Matches the
    #            inference objective; good for VOICE/behaviour adaptation.
    #   "ntp"  — next-token-prediction over the WHOLE rendered turn: every
    #            token, including the user's statement, is a training target.
    #            Use when you want the user's facts to be encoded as emittable
    #            tokens (fact-memory), not just response style. See
    #            docs/RESULTS.md "Mechanism" — SFT alone does not yield
    #            adapter-only fact recall because the fact is never a target.
    loss: Literal["sft", "ntp"] = "sft"
    weight_decay: float = Field(default=0.0, ge=0)
    grad_clip: float = Field(default=1.0, ge=0)
    max_steps_per_update: int = Field(default=4, ge=1)
    # When True, post-update + save run in a background
    # task. `Runtime.turn` returns to the caller as soon as generation
    # completes; the next turn (for any user) awaits the prior post-update
    # before proceeding, since a single Runtime-wide model lock serializes all
    # model access. Default False keeps simple synchronous semantics. Useful
    # when users do non-trivial work between turns (typing, reading) — the GPU
    # can fold updates into that idle time.
    async_post_update: bool = False


class TriggerConfig(BaseModel):
    pre: Literal["never", "always", "every_n", "surprise", "confidence"] = "never"
    post: Literal["never", "always", "every_n", "surprise", "confidence"] = "always"
    every_n: int = Field(default=4, ge=1)
    # Fire when surprise (mean -log p(token), nats/token) >= threshold.
    # Surprise is computed from the model's TRUE (unwarped) next-token
    # distribution, so the threshold is a genuine perplexity figure
    # independent of cfg.generate.temperature / top_p.
    surprise_threshold: float = Field(default=1.5, ge=0)
    # Fire ONLY when surprise <= threshold — verifier-gated post-update.
    # Lower = stricter; only update on responses the model emitted with high
    # confidence. Tune against `unmind bench --benchmarks neg_control` results before relying on it.
    confidence_threshold: float = Field(default=1.0, ge=0)


class GenerateConfig(BaseModel):
    max_new_tokens: int = Field(default=512, ge=1)
    temperature: float = Field(default=0.7, gt=0)
    top_p: float = Field(default=0.9, gt=0, le=1)
    do_sample: bool = True
    # Generation prompt window. The rendered chat prompt is
    # capped to this many tokens before `model.generate`; the OLDEST
    # non-system turns are evicted first until it fits. `None` defaults to
    # `cfg.model.max_seq_length - max_new_tokens` so generation never exceeds
    # the model's usable context. Set a small value (e.g. 512) to force the
    # earliest turns out of the window — this is what makes the hard_recall /
    # neg_control "the fact left the context" condition real rather than
    # nominal. System messages are always retained.
    max_prompt_tokens: int | None = Field(default=None, ge=1)
    # Use the O(N) prefix-estimate fast path in prompt-window eviction instead
    # of re-rendering+re-tokenizing once per evicted turn (O(N*E)). The fast
    # path under-estimates (content tokens only), then a correction loop drops
    # oldest turns until the rendered prompt is <= budget — same terminal
    # guarantee as the exact loop, so it can never under-evict and silently
    # re-admit a fact (validity-preserving). False = the exact per-eviction loop.
    fit_prompt_fast: bool = True
    # Reverse loop. When True, the runtime rewrites
    # each user message via a short generation pass before the main
    # generate call. The original message stays in state.turns + replay;
    # only the in-flight prompt to `model.generate` uses the rewrite.
    # Adds latency (one extra forward+decode per turn). Useful as a
    # zero-grad alternative to TTT or as a complement (canonicalize,
    # then generate).
    rewrite_prompt: bool = False
    rewrite_max_new_tokens: int = Field(default=96, ge=1)
    # RAG-over-replay. When > 0, the runtime ranks the
    # user's replay buffer by similarity to the current message and prepends
    # the top-K matches as a system message before generation. 0 disables
    # retrieval entirely. Combine with TTT for hybrid adapter-plus-context
    # recall.
    memory_top_k: int = Field(default=0, ge=0)
    memory_reader: Literal["token_overlap"] = "token_overlap"


class ReplayConfig(BaseModel):
    buffer_size: int = Field(default=32, ge=1)
    # Share of replay turns mixed into each update batch. The runtime draws a
    # probabilistic replay count whose long-run mean makes the ACHIEVED replay
    # fraction equal `mix_ratio` (e.g. 0.25 → ~25% of trained examples are
    # replay, aggregated over turns), rather than flooring to a fixed count.
    # 0 disables replay mixing entirely.
    mix_ratio: float = Field(default=0.25, ge=0, lt=1)
    # Eviction + sampling policy. Validated against the
    # `REPLAY_POLICIES` registry rather than a closed Literal, so a policy
    # registered by a plugin (REPLAY_POLICIES.register(...)) is accepted here
    # with no edit to this field. Built-ins: fifo (default), reservoir,
    # importance, recency.
    policy: str = "fifo"
    # Sharpness knob for `importance` policy; ignored otherwise.
    # 1.0 = linear weighting; >1 sharpens; <1 flattens; 0 = uniform.
    importance_temperature: float = Field(default=1.0, ge=0)
    # Random seed for buffer-internal RNG (eviction tie-breaking + sampling)
    # AND the replay-mix count draw. `None` = nondeterministic. Set explicitly
    # for reproducible benchmarks.
    seed: int | None = None

    @field_validator("policy")
    @classmethod
    def _check_policy(cls, v: str) -> str:
        from unmind.replay_policy import REPLAY_POLICIES

        if v not in REPLAY_POLICIES:
            raise ValueError(
                f"unknown replay policy {v!r}; registered: {REPLAY_POLICIES.names()}. "
                "Register a custom policy via REPLAY_POLICIES.register(name, factory)."
            )
        return v


class HypernetConfig(BaseModel):
    """Forward-only adaptation via a hypernetwork (C1, single-tier only).

    When `enabled`, after each turn the runtime computes a summary embedding of
    the history, runs a `Hypernet` to PREDICT a LoRA `(A, B)` delta, and blends
    it onto the active adapter at strength `alpha` — NO backprop. This is the
    seam for forward-only adaptation as an alternative to per-turn SGD; set
    `cfg.trigger.post=never` to rely on it alone.

    A freshly-built `Hypernet` is zero-initialised (predicts zeros → no-op), so
    enabling it without a trained hypernet is harmless. Training the hypernet on
    SGD-derived (summary, delta) pairs is the research task this seam unblocks.

    Constraints today: single-tier only (raises if `cfg.lora.tiers` is set) and
    incompatible with `cfg.train.async_post_update` (the blend mutates shared
    weights in the foreground turn).
    """

    enabled: bool = False
    target_layer: str = "q_proj"  # which projection's LoRA pairs to blend onto
    alpha: float = Field(default=1.0, ge=0)  # blend strength: existing + alpha*delta
    hidden_dim: int = Field(default=256, ge=1)  # hypernet MLP width
    embedding_max_tokens: int = Field(default=1024, ge=1)  # summary truncation


class FactSynthesisConfig(BaseModel):
    """Self-supervised (query → fact) augmentation — the 'build a retrieval path'
    objective (see docs/RESULTS.md "Mechanism").

    SFT and NTP both fail to make a user-stated fact recallable after it leaves
    the context, because the fact is never trained as the TARGET of a
    probe-shaped query. When `enabled`, each post-update additionally distils
    the user's turn — via the model itself — into up to `max_pairs`
    `(question → answer)` pairs and SFT-trains on them (answer = target). A
    later probe-shaped question then maps to the fact.

    Adds one short generation per qualifying turn (latency). Off by default.
    """

    enabled: bool = False
    max_pairs: int = Field(default=2, ge=1)  # QA pairs synthesised per turn
    max_new_tokens: int = Field(default=96, ge=1)  # cap on the synthesis generation
    min_user_chars: int = Field(default=12, ge=0)  # skip trivially short user turns
    # Latency invariant. Synthesis adds a generation to the post-update; with
    # async_post_update that generation runs in the BACKGROUND (off the
    # streamed-response path). require_async makes that a construction-time
    # guarantee: Runtime raises if synthesis.enabled and not
    # cfg.train.async_post_update. Set False to deliberately accept synchronous
    # synthesis latency (mirrors the hypernet incompatibility check).
    require_async: bool = True
    # Verbatim fidelity: snap each synthesized answer to the literal span in
    # the user message; DROP the pair if the answer is not a substring (no
    # heuristic salvage). Guarantees every trained fact is the user's exact
    # phrasing — the multi-word-recall fix. False keeps the model's answer
    # (ablation).
    verbatim_answers: bool = True
    # When the model emits 0 usable pairs, synthesize one content-free
    # (generic-probe -> verbatim user span) pair with NO extra model call, so
    # the fact is still trained as a target. The probe is deliberately generic
    # (no benchmark phrasing).
    fallback_on_empty: bool = True
    # Rehearse synth (query -> fact) pairs across turns by admitting them to the
    # replay buffer (off = trained once then evicted by later turns' SGD). On =
    # admitted to replay_for(target_tier) at `replay_weight` (importance WEIGHT,
    # NOT an OS-pin — distinct from the `Runtime.pin_replay()` curation method).
    # The high weight only takes effect under `cfg.replay.policy='importance'`
    # (it resists eviction + oversamples); FIFO/reservoir/recency ignore weight,
    # so pair pin_replay with the importance policy for it to matter. This is
    # the lever that lifted recall 0.33 -> 1.00 (docs/RESULTS.md).
    pin_replay: bool = False
    replay_weight: float = Field(default=4.0, gt=0)  # importance weight for admitted synth entries


class MonitorConfig(BaseModel):
    """Adapter-health watcher (D-tier, self-managing interface).

    After every update the runtime feeds the loss (and, when a Frobenius
    ceiling is set, the active adapter's delta norm) to a `DriftMonitor`,
    which emits `monitor`/`alert` TurnEvents when training looks unhealthy —
    surfacing instability instead of letting it show up only as degraded
    generations later (visibility principle).

    Defaults are safe + quiet: enabled, but only the free NaN/Inf-loss check is
    active until you set a threshold. `max_loss` / `frobenius_ceiling = None`
    mean "no threshold". `nan_policy='halt'` raises to stop the loop on a
    NaN/Inf loss instead of just warning.
    """

    enabled: bool = True
    max_loss: float | None = Field(default=None, gt=0)
    frobenius_ceiling: float | None = Field(default=None, gt=0)
    nan_policy: Literal["warn", "halt"] = "warn"


class StorageConfig(BaseModel):
    root: str = "./.unmind_state"


class TelemetryConfig(BaseModel):
    """Optional per-turn JSONL event log.

    When `event_log_path` is set, every TurnEvent except generate.token is
    appended as a single JSON object per line. The file is opened in append
    mode so multiple sessions accumulate. Useful for offline analysis of
    benchmark runs without re-executing them.
    """

    event_log_path: str | None = None
    include_response_text: bool = True


def resolve_train_config(
    base: TrainStepConfig,
    override: TierTrainOverrideConfig | None,
) -> TrainStepConfig:
    """Apply non-None fields from `override` onto a copy of `base`.

    Used by Runtime to specialise a tier's optimizer + step loop while keeping
    the global `cfg.train` as the source-of-truth fallback. `override=None`
    (or an override with all fields None) returns `base` unchanged.
    """
    if override is None:
        return base
    updates: dict[str, object] = {}
    for field in (
        "learning_rate",
        "max_steps_per_update",
        "weight_decay",
        "grad_clip",
        "optimizer",
    ):
        value = getattr(override, field)
        if value is not None:
            updates[field] = value
    if not updates:
        return base
    return base.model_copy(update=updates)


class UnmindConfig(BaseModel):
    backend: BackendConfig = Field(default_factory=BackendConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    lora: LoRAConfig = Field(default_factory=LoRAConfig)
    train: TrainStepConfig = Field(default_factory=TrainStepConfig)
    trigger: TriggerConfig = Field(default_factory=TriggerConfig)
    generate: GenerateConfig = Field(default_factory=GenerateConfig)
    replay: ReplayConfig = Field(default_factory=ReplayConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)
    telemetry: TelemetryConfig = Field(default_factory=TelemetryConfig)
    monitor: MonitorConfig = Field(default_factory=MonitorConfig)
    hypernet: HypernetConfig = Field(default_factory=HypernetConfig)
    synthesis: FactSynthesisConfig = Field(default_factory=FactSynthesisConfig)

    @model_validator(mode="after")
    def _warn_qlora_without_4bit(self) -> "UnmindConfig":
        if self.lora.qlora and not self.model.load_in_4bit:
            import logging

            logging.getLogger(__name__).warning(
                "cfg.lora.qlora=True but cfg.model.load_in_4bit=False — "
                "prepare_model_for_kbit_training only takes effect on a 4-bit "
                "base. qlora will be a no-op on this configuration."
            )
        return self

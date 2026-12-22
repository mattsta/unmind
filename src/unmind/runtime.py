"""Turn orchestrator — the central loop.

Owns the model + tokenizer and the active user's state, and drives
pre-update → generate → post-update → save for each turn.

Two modes, decided by `cfg.lora.tiers`:

- **single-tier (default)**: one LoRA per user, stored at `<root>/<user>/adapter/`.
- **multi-tier**: an `AdapterStack` holds N named LoRAs, summed at the forward
  pass and trained one at a time, stored at `<root>/<user>/adapters/<tier>/`.

Internally a "tier" of `None` means the single adapter, so both modes share one
set of optimizer / pristine-weight / load / reset paths.

Concurrency: there is one model and one set of weights per process, so a single
runtime-wide `asyncio.Lock` serializes every turn, for every user. Blocking work
runs on worker threads that are always waited for before the lock is released.

Related modules: `generation` (streaming), `prompt_window` (eviction),
`lifecycle` (snapshot/rollback/graduate/export), `consolidation`, `unlearn`.
"""

import asyncio
import contextlib
import logging
import math
import random
import shutil
import time
from collections.abc import AsyncIterator
from pathlib import Path

import torch
from peft.utils import get_peft_model_state_dict, set_peft_model_state_dict

from . import lifecycle, storage, triggers
from .adapter_stack import AdapterStack, TierLoRAConfig, TierSpec
from .backends import select_backend
from .config import LoRAConfig, ReplayConfig, TrainStepConfig, UnmindConfig, resolve_train_config
from .events import TurnEvent
from .generation import StreamingGeneration
from .losses import build_ntp_batch, build_sft_batch, render_pair_for_sft
from .monitor import DriftMonitor
from .prompt_window import FittedPrompt, fit_prompt
from .seeding import seeded_init
from .state import Turn, UserState
from .telemetry import JSONLTelemetry
from .train_step import make_optimizer, update
from .workers import run_to_completion

log = logging.getLogger(__name__)

# LoRA fields shared by `LoRAConfig` and `LoRATierConfig`.
_LORA_SHAPE_FIELDS = ("r", "lora_alpha", "lora_dropout", "target_modules", "bias")


def _truncate(text: str, n: int) -> str:
    """Trim long strings for stats / list_replay output."""
    if len(text) <= n:
        return text
    return text[: max(n - 1, 0)] + "…"


def _require_no_running_loop(name: str, alternative: str) -> None:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return
    raise RuntimeError(
        f"{name} called from inside a running event loop; "
        f"use `await {alternative}` instead from async code."
    )


class Runtime:
    """One loaded model serving any number of users, one turn at a time.

    Public attributes (treat as read-only):
        cfg, root, backend, model, tokenizer
        active_user: user whose adapter is live in the model, or None.
        state: that user's `UserState`, or None.
        stack: the `AdapterStack` in multi-tier mode, else None.
        committed_user: set when the live base is one user's graduated base.
    """

    def __init__(self, cfg: UnmindConfig):
        self.cfg = cfg
        self._check_config(cfg)
        self.root = Path(cfg.storage.root)
        self.root.mkdir(parents=True, exist_ok=True)

        self.active_user: str | None = None
        self.state: UserState | None = None
        self.stack: AdapterStack | None = None
        self.committed_user = self._owner_of_base(cfg.model.name)
        self._stale_base_reason: str | None = None

        self._model_lock = asyncio.Lock()
        # At most one can exist: it holds the model lock until it finishes.
        self._pending_post_task: asyncio.Task | None = None
        # Seeded from cfg.replay.seed so benchmark mix fractions reproduce.
        self._mix_rng = random.Random(cfg.replay.seed)

        self.pre_trigger = triggers.from_config(cfg.trigger, "pre")
        self.post_trigger = triggers.from_config(cfg.trigger, "post")
        self._monitor = DriftMonitor(cfg.monitor) if cfg.monitor.enabled else None
        self._telemetry: JSONLTelemetry | None = None
        if cfg.telemetry.event_log_path:
            self._telemetry = JSONLTelemetry(
                cfg.telemetry.event_log_path,
                include_response_text=cfg.telemetry.include_response_text,
            )

        # Keyed by tier name, or None for the single adapter.
        self._optimizers: dict[str | None, torch.optim.Optimizer] = {}
        self._pristine: dict[str | None, dict] = {}

        # The backend attaches the first adapter; in multi-tier mode that is
        # the primary tier, so it must be built with that tier's shape.
        self.backend = select_backend(
            cfg.model_copy(update={"lora": self.lora_config_for(self._primary_tier)})
        )
        self.model = self.backend.model
        self.tokenizer = self.backend.tokenizer
        self._init_adapters()

        # Zero-initialised, so a no-op until trained.
        self._hypernet = self._build_hypernet() if cfg.hypernet.enabled else None

    @staticmethod
    def _check_config(cfg: UnmindConfig) -> None:
        """Cross-section constraints, checked before the expensive model load."""
        if cfg.hypernet.enabled and cfg.lora.tiers:
            raise ValueError(
                "cfg.hypernet is single-tier only; disable cfg.lora.tiers or cfg.hypernet."
            )
        if cfg.hypernet.enabled and cfg.train.async_post_update:
            raise ValueError(
                "cfg.hypernet is incompatible with cfg.train.async_post_update "
                "(the forward-only blend mutates shared weights in the foreground turn)."
            )
        if (
            cfg.synthesis.enabled
            and cfg.synthesis.require_async
            and not cfg.train.async_post_update
        ):
            raise ValueError(
                "cfg.synthesis.enabled requires cfg.train.async_post_update=True so the "
                "synthesis generation runs off the streamed-response critical path. Set "
                "cfg.synthesis.require_async=False to deliberately accept synchronous "
                "synthesis latency."
            )

    def _owner_of_base(self, model_name: str) -> str | None:
        """The user whose graduated base `model_name` points at, if any."""
        path = Path(model_name).resolve()
        if path.name == "base" and path.parent.parent == self.root.resolve():
            return path.parent.name
        return None

    @property
    def is_tiered(self) -> bool:
        return self.stack is not None

    # ---------- adapters ----------

    @property
    def _primary_tier(self) -> str | None:
        return self.cfg.lora.primary_tier if self.cfg.lora.tiers else None

    @property
    def _tier_keys(self) -> list[str | None]:
        return list(self.stack.attached_tiers) if self.stack is not None else [None]

    def lora_config_for(self, tier: str | None) -> LoRAConfig:
        """Effective LoRA settings for `tier` (`None` = the single adapter)."""
        if tier is None:
            return self.cfg.lora
        spec = self.cfg.lora.tiers[tier]
        return self.cfg.lora.model_copy(
            update={
                "tiers": None,
                **{name: getattr(spec, name) for name in _LORA_SHAPE_FIELDS},
            }
        )

    def train_config_for(self, tier: str | None) -> TrainStepConfig:
        """`cfg.train` with the tier's overrides (if any) applied."""
        if tier is None or not self.cfg.lora.tiers:
            return self.cfg.train
        return resolve_train_config(self.cfg.train, self.cfg.lora.tiers[tier].train)

    def replay_config_for(self, tier: str | None) -> ReplayConfig:
        """The tier's private replay config if it has one, else `cfg.replay`.

        Mirrors `UserState.replay_for`, so a buffer and the mix ratio that
        governs it always come from the same place.
        """
        if tier is not None and self.cfg.lora.tiers:
            own = self.cfg.lora.tiers[tier].replay
            if own is not None:
                return own
        return self.cfg.replay

    def resolve_tier(self, target_tier: str | None) -> str | None:
        """Tier an update writes to: the argument, else the primary tier."""
        if self.stack is None:
            return None
        tier = target_tier or self.cfg.lora.primary_tier
        if tier not in self.stack.attached_tiers:
            raise ValueError(
                f"target_tier {tier!r} not attached; attached: {self.stack.attached_tiers}"
            )
        return tier

    def attach_fresh_adapters(self, base_model: torch.nn.Module) -> None:
        """Wrap a bare base model with newly initialised adapters (see `graduate`)."""
        self.model = self.backend.rewrap(base_model, self.lora_config_for(self._primary_tier))
        self.backend.model = self.model
        self._init_adapters()

    def _init_adapters(self) -> None:
        """Build the stack (multi-tier) and record each adapter's initial weights."""
        self.stack = None
        if self.cfg.lora.tiers:
            with seeded_init(self.cfg.lora.random_state):
                self.stack = self._build_stack()
        self._pristine = {
            tier: {k: v.detach().clone() for k, v in self.adapter_state(tier).items()}
            for tier in self._tier_keys
        }
        self._optimizers = {}
        self.activate_all()

    def _build_stack(self) -> AdapterStack:
        specs = [
            TierSpec(
                name=name,
                lora=TierLoRAConfig(**{f: getattr(tier, f) for f in _LORA_SHAPE_FIELDS}),
                inference_weight=tier.inference_weight,
            )
            for name, tier in self.cfg.lora.tiers.items()
        ]
        primary = self.cfg.lora.primary_tier
        if primary != "default":
            # peft names the first adapter "default" and has no rename.
            from peft import LoraConfig

            spec = next(s for s in specs if s.name == primary)
            self.model.add_adapter(primary, LoraConfig(**vars(spec.lora), task_type="CAUSAL_LM"))
            self.model.set_adapter(primary)
            self.model.delete_adapter("default")
        stack = AdapterStack(model=self.model, tiers=specs, primary_tier=primary)
        stack.attach_remaining()
        return stack

    def adapter_state(self, tier: str | None = None) -> dict[str, torch.Tensor]:
        """Live LoRA tensors of one adapter, keyed without the adapter name."""
        # peft targets the adapter called "default" unless told otherwise,
        # regardless of which one is active — always name it.
        return get_peft_model_state_dict(self.model, adapter_name=tier or "default")

    def _set_adapter_state(self, tier: str | None, tensors: dict[str, torch.Tensor]) -> None:
        set_peft_model_state_dict(self.model, tensors, adapter_name=tier or "default")

    def load_adapter_from(self, adapter_dir: Path, *, tier: str | None = None) -> None:
        """Overwrite one live adapter with the weights saved in `adapter_dir`."""
        tensors = storage.load_adapter_weights(adapter_dir)
        if tensors is None:
            raise FileNotFoundError(f"no adapter weights in {adapter_dir}")
        self._set_adapter_state(tier, tensors)

    def activate_for_training(self, tier: str | None) -> torch.optim.Optimizer:
        """Make one adapter trainable and return its optimizer."""
        if self.stack is not None:
            self.stack.train_tier(tier)
        return self._optimizers[tier]

    def activate_all(self) -> None:
        """Restore the inference default: every attached tier, summed."""
        if self.stack is not None:
            self.stack.set_inference_active(self.stack.attached_tiers)

    _ALL = object()

    def reset_optimizers(self, tier: str | None | object = _ALL) -> None:
        """Replace optimizers with fresh ones: all of them, or just `tier`'s."""
        for t in self._tier_keys if tier is self._ALL else [tier]:
            if self.stack is not None:
                self.stack.train_tier(t)  # scopes requires_grad to this tier
            self._optimizers[t] = make_optimizer(self.model, self.train_config_for(t))
        self.activate_all()

    # ---------- telemetry / shutdown ----------

    def _record(self, ev: TurnEvent, user_id: str) -> TurnEvent:
        """Log `ev` to telemetry (if configured) and return it for yielding."""
        if self._telemetry is not None:
            self._telemetry.emit(ev, user_id=user_id, state=self.state)
        return ev

    def close(self) -> None:
        """Release file handles. Does not wait for background updates; see `aclose`."""
        t = self._pending_post_task
        if t is not None and not t.done():
            log.warning(
                "Runtime.close(): a background post-update task is still in "
                "flight — work may be lost. Use `await rt.aclose()` or "
                "`await rt.flush(user)` to wait first."
            )
        if self._telemetry is not None:
            self._telemetry.close()
            self._telemetry = None

    async def aclose(self) -> None:
        """Wait for any background post-update, then close. Idempotent."""
        await self._await_pending_post_task()
        self.close()

    def _assert_no_pending(self, op: str) -> None:
        """Refuse a synchronous mutation while a background post-update runs."""
        t = self._pending_post_task
        if t is not None and not t.done():
            raise RuntimeError(
                f"{op}: a background post-update is still in flight. "
                "await rt.flush(user) or rt.aclose() before mutating model "
                "state (or set cfg.train.async_post_update=False)."
            )

    # ---------- turns ----------

    async def turn(
        self,
        user_id: str,
        message: str,
        *,
        force_pre_update: bool | None = None,
        force_post_update: bool | None = None,
        target_tier: str | None = None,
    ) -> AsyncIterator[TurnEvent]:
        """Drive a single turn, yielding a `TurnEvent` for every stage.

        `target_tier` selects the adapter tier updates write to (multi-tier
        only; defaults to `cfg.lora.primary_tier`).

        If the turn fails or the caller stops iterating before the response is
        complete, generation is stopped and the turn is removed from history,
        so the conversation never holds a user message without a reply.
        """
        storage.validate_name(user_id)
        # The background task holds the model lock; wait before acquiring.
        await self._await_pending_post_task()
        await self._model_lock.acquire()
        lock_transferred = False
        user_turn: Turn | None = None
        try:
            t0 = time.perf_counter()
            yield self._record(TurnEvent(stage="user_load", kind="start"), user_id)
            await run_to_completion(self._ensure_active, user_id)
            yield self._complete("user_load", t0, user_id)

            state = self.state
            assert state is not None
            tier = self.resolve_tier(target_tier)
            user_turn = state.append_turn("user", message)

            do_pre = self.pre_trigger(state) if force_pre_update is None else force_pre_update
            if do_pre:
                t0 = time.perf_counter()
                yield self._record(TurnEvent(stage="pre_update", kind="start"), user_id)
                loss = await run_to_completion(self._do_pre_update, state, tier)
                yield self._complete(
                    "pre_update", t0, user_id, loss=loss, info=self._update_info(state, tier)
                )

            # aclosing: when our own generator is closed early, the inner one
            # must finish its cleanup before we release the lock.
            async with contextlib.aclosing(self._stream_generate(state, user_id)) as events:
                async for ev in events:
                    yield ev

            do_post = (
                self.post_trigger(state, surprise=state.diag.surprise)
                if force_post_update is None
                else force_post_update
            )
            if do_post and self.cfg.train.async_post_update:
                self._pending_post_task = asyncio.create_task(
                    self._post_and_save_in_background(state, tier, user_id)
                )
                lock_transferred = True  # the task releases the lock
                yield self._record(
                    TurnEvent(
                        stage="post_update",
                        kind="queued",
                        info={"target_tier": tier} if tier else {},
                    ),
                    user_id,
                )
            else:
                async with contextlib.aclosing(
                    self._post_and_save(state, tier, user_id, do_post=do_post)
                ) as events:
                    async for ev in events:
                        yield ev
        except BaseException as exc:
            # No yields here: during generator close Python forbids them.
            if user_turn is not None and self.state is not None:
                turns = self.state.turns
                if turns and turns[-1] is user_turn:
                    turns.pop()
            if self._telemetry is not None:
                self._telemetry.emit(
                    TurnEvent(
                        stage="turn", kind="aborted", info={"error": f"{type(exc).__name__}: {exc}"}
                    ),
                    user_id=user_id,
                )
            raise
        finally:
            if not lock_transferred:
                self._model_lock.release()

        yield self._record(TurnEvent(stage="turn", kind="complete"), user_id)

    def _complete(self, stage, t0: float, user_id: str, **fields) -> TurnEvent:
        return self._record(
            TurnEvent(
                stage=stage,
                kind="complete",
                duration_ms=(time.perf_counter() - t0) * 1000,
                **fields,
            ),
            user_id,
        )

    async def _post_and_save(
        self, state: UserState, tier: str | None, user_id: str, *, do_post: bool
    ) -> AsyncIterator[TurnEvent]:
        """Post-update (if `do_post`), hypernet blend, save. Shared by both modes."""
        if do_post:
            t0 = time.perf_counter()
            yield self._record(TurnEvent(stage="post_update", kind="start"), user_id)
            loss = await run_to_completion(self._do_post_update, state, tier)
            yield self._complete(
                "post_update", t0, user_id, loss=loss, info=self._update_info(state, tier)
            )
            for alert in state.diag.alerts:
                yield self._record(
                    TurnEvent(stage="monitor", kind="alert", info=alert.as_dict()), user_id
                )

        # Independent of the post trigger: it is the alternative to per-turn SGD.
        if self._hypernet is not None:
            t0 = time.perf_counter()
            info = await run_to_completion(self._apply_hypernet, state)
            yield self._complete("hypernet", t0, user_id, info=info)

        t0 = time.perf_counter()
        yield self._record(TurnEvent(stage="save", kind="start"), user_id)
        await run_to_completion(self.save_active)
        yield self._complete("save", t0, user_id)

    async def _post_and_save_in_background(
        self, state: UserState, tier: str | None, user_id: str
    ) -> None:
        """Run `_post_and_save` after `turn()` returned. Owns the model lock.

        There is no caller to raise to, so failures go to the log and telemetry.
        A failed update still saves: the turn itself must not be lost.
        """
        stage = "post_update"
        try:
            for do_post in (True, False):
                try:
                    async for ev in self._post_and_save(state, tier, user_id, do_post=do_post):
                        stage = ev.stage
                    break
                except Exception as e:
                    log.exception("background %s failed for %s", stage, user_id)
                    self._record(
                        TurnEvent(
                            stage=stage,
                            kind="complete",
                            info={"async": True, "error": f"{type(e).__name__}: {e}"},
                        ),
                        user_id,
                    )
        finally:
            self._model_lock.release()
            if self._pending_post_task is asyncio.current_task():
                self._pending_post_task = None

    async def _await_pending_post_task(self) -> None:
        """Wait for the background post-update, if any."""
        task = self._pending_post_task
        if task is not None and not task.done():
            # Shielded: cancelling the waiter must not cancel the update.
            await asyncio.shield(task)

    async def collect(self, user_id: str, message: str, **kwargs) -> str:
        """Run a turn and return the response text. Accepts `turn()`'s keywords."""
        parts: list[str] = []
        async for ev in self.turn(user_id, message, **kwargs):
            if ev.stage == "generate" and ev.kind == "token":
                parts.append(ev.text or "")
        return "".join(parts)

    def turn_sync(self, user_id: str, message: str, **kwargs) -> str:
        """`collect()` for callers without an event loop (scripts, notebooks).

        Always waits for the post-update, even with `async_post_update`: the
        event loop ends with this call and would otherwise cancel it.
        """
        _require_no_running_loop("turn_sync", "rt.collect(...)")

        async def run() -> str:
            response = await self.collect(user_id, message, **kwargs)
            await self._await_pending_post_task()
            return response

        return asyncio.run(run())

    async def flush(self, user_id: str) -> None:
        """Wait for background work, then persist `user_id` if they are active."""
        await self._await_pending_post_task()
        async with self._model_lock:
            if self.active_user == user_id:
                await run_to_completion(self.save_active)

    def flush_sync(self, user_id: str) -> None:
        """`flush()` for callers without an event loop."""
        _require_no_running_loop("flush_sync", "rt.flush(...)")
        asyncio.run(self.flush(user_id))

    def load_user(self, user_id: str) -> UserState:
        """Make `user_id` active (saving the previous user) and return their state."""
        self._assert_no_pending("load_user")
        self._ensure_active(user_id)
        assert self.state is not None
        return self.state

    def batch_generate(
        self,
        histories: list[list[dict[str, str]]],
        *,
        max_new_tokens: int | None = None,
    ) -> list[str]:
        """Stateless batched generation against the current model state.

        Each item in `histories` is a chat-format list of `{role, content}`
        dicts (e.g. from `state.messages()`). Returns the assistant response
        for each — stripped of the prompt and any special tokens — in input
        order.

        **Stateless**: does NOT fire pre/post triggers, does NOT mutate any
        user's persisted state, does NOT append turns. The active adapter
        weights are used as-is. Intended for benchmarks where many
        independent probes can be evaluated against one model snapshot in a
        single GPU call.

        **Tokenization**: switches the tokenizer to left-padding for the
        duration of this call so generated tokens land at the right of the
        batch. The previous padding side is restored on exit so subsequent
        `turn()` / training calls (which expect right-padding for SFT
        losses) aren't affected.
        """
        if not histories:
            return []
        self.backend.for_inference()

        # Window each history to the prompt budget so long probes don't
        # overflow the model's context (same policy as turn()).
        prompts = [self.fit_prompt(h).text for h in histories]

        original_side = getattr(self.tokenizer, "padding_side", "right")
        self.tokenizer.padding_side = "left"
        try:
            if self.tokenizer.pad_token_id is None:
                # Many causal LM tokenizers leave pad_token unset; eos is the
                # safe default for generation (we mask it with attention_mask).
                self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
            inputs = self.tokenizer(
                prompts,
                padding=True,
                return_tensors="pt",
            ).to(self.model.device)

            with torch.no_grad():
                output_ids = self.model.generate(
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs["attention_mask"],
                    max_new_tokens=max_new_tokens or self.cfg.generate.max_new_tokens,
                    **self._sampling_kwargs(),
                )

            # Each row's first `max_input_len` tokens are the (left-padded)
            # prompt; the rest is generated. Slice and decode.
            max_input_len = inputs["input_ids"].shape[1]
            responses: list[str] = []
            for row in output_ids:
                new_tokens = row[max_input_len:]
                text = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
                responses.append(text.strip())
            return responses
        finally:
            self.tokenizer.padding_side = original_side

    def stats(self, user_id: str) -> dict:
        """JSON-friendly snapshot of the active user (`loaded: False` for anyone else)."""
        s = self.state
        if self.active_user != user_id or s is None:
            return {"loaded": False, "user_id": user_id}
        out: dict = {
            "loaded": True,
            "user_id": s.user_id,
            "turns": len(s.turns),
            **self._replay_stats(s.replay),
            "update_count": s.update_count,
            "last_loss": s.last_loss,
            "backend": self.backend.kind,
            "device": self.backend.device_type,
            "tiered": self.is_tiered,
        }
        if self.stack is None:
            opt = storage.optimizer_state_path(self.root, user_id)
            out["optimizer_state_present"] = opt.exists()
            out["optimizer_state_bytes"] = opt.stat().st_size if opt.exists() else 0
            return out

        tiers: dict = {}
        for tier in self.stack.attached_tiers:
            opt = storage.tier_optimizer_state_path(self.root, user_id, tier)
            own_buffer = s.tier_replays.get(tier)
            tiers[tier] = {
                "param_count": self.stack.tier_param_count(tier),
                "optimizer_state_present": opt.exists(),
                "optimizer_state_bytes": opt.stat().st_size if opt.exists() else 0,
                "adapter_present": storage.tier_adapter_exists(self.root, user_id, tier),
                **(
                    self._replay_stats(own_buffer)
                    if own_buffer is not None
                    else {"replay_shared": True}
                ),
            }
        out["primary_tier"] = self.cfg.lora.primary_tier
        out["active_for_inference"] = self.stack.active_for_inference
        out["tiers"] = tiers
        return out

    @staticmethod
    def _replay_stats(buf) -> dict:
        return {
            "replay_size": len(buf),
            "replay_policy": buf.policy_name,
            "replay_pinned": sum(1 for e in buf.entries() if e.pinned),
        }

    def reset_user(self, user_id: str) -> None:
        """Delete everything stored for a user, on disk and in memory. Irreversible.

        If this runtime is running on the user's graduated base, their merged
        weights stay in the loaded model, so further turns are refused until
        the process is restarted on a clean base.
        """
        self._assert_no_pending("reset_user")
        path = storage.user_dir(self.root, user_id)  # validates before deleting
        if self.active_user == user_id:
            self.active_user = None
            self.state = None
            for tier in self._tier_keys:
                self._set_adapter_state(tier, self._pristine[tier])
            self._optimizers = {}
            self.activate_all()
        if path.exists():
            shutil.rmtree(path)
        if self.committed_user == user_id:
            self._stale_base_reason = (
                f"the loaded base still contains user {user_id!r}'s graduated weights, "
                "which were just deleted. Restart on the original base model."
            )
            log.warning("reset_user: %s", self._stale_base_reason)

    def list_replay(self, user_id: str, *, tier: str | None = None) -> list[dict]:
        """Return a snapshot of every replay entry for `user_id`.

        Each entry is a plain dict with `seq`, `weight`, `pinned`, and the
        truncated `user` / `assistant` text. Useful for the REPL `/replay`
        command and for offline analysis.

        `tier` selects which buffer to read. Tiers configured with a
        per-tier replay buffer expose their own pairs; tiers without one
        share the global buffer (the default `tier=None` reads the global).
        """
        self.load_user(user_id)
        assert self.state is not None
        rb = self.state.replay_for(tier)
        return [
            {
                "seq": e.seq,
                "weight": float(e.weight),
                "pinned": e.pinned,
                "user": _truncate(e.pair.user_turn.content, 80),
                "assistant": _truncate(e.pair.assistant_turn.content, 80),
            }
            for e in rb.entries()
        ]

    def pin_replay(
        self,
        user_id: str,
        *,
        seqs: list[int] | None = None,
        last_n: int | None = None,
        tier: str | None = None,
    ) -> list[int]:
        """Pin replay entries — exempt from policy eviction.

        Provide either `seqs` (specific stable identifiers from `list_replay`)
        or `last_n` (the most-recently-added N entries). Returns the list of
        seqs that were successfully pinned. Persists immediately.

        `tier` routes to a per-tier buffer when configured.
        """
        if (seqs is None) == (last_n is None):
            raise ValueError("provide exactly one of `seqs` or `last_n`")
        self.load_user(user_id)
        assert self.state is not None
        rb = self.state.replay_for(tier)
        pinned: list[int] = []
        if last_n is not None:
            pinned = rb.pin_recent(last_n)
        else:
            assert seqs is not None
            for s in seqs:
                if rb.pin(s):
                    pinned.append(s)
        if pinned:
            self.save_active()
        return pinned

    def unpin_replay(
        self,
        user_id: str,
        *,
        seqs: list[int] | None = None,
        all: bool = False,
        tier: str | None = None,
    ) -> int:
        """Unpin entries. Pass `seqs=[...]` for specific items or `all=True` to clear every pin.

        Returns the count of entries actually unpinned. `tier` routes to
        the per-tier buffer when one is configured.
        """
        if (seqs is None) == (not all):
            raise ValueError("provide exactly one of `seqs=...` or `all=True`")
        self.load_user(user_id)
        assert self.state is not None
        rb = self.state.replay_for(tier)
        if all:
            n = rb.unpin_all()
        else:
            assert seqs is not None
            n = sum(1 for s in seqs if rb.unpin(s))
        if n:
            self.save_active()
        return n

    # ---------- adapter lifecycle (see lifecycle.py) ----------

    def export_merged(
        self,
        user_id: str,
        output_path: str | Path,
        *,
        tier: str | None = None,
        push_to_hub: str | None = None,
        hub_private: bool = True,
        hub_token: str | None = None,
    ) -> dict:
        """Save a standalone model with the user's adapter merged into the base.

        Non-destructive, and loadable by any Hugging Face tool without unmind.
        In multi-tier mode `tier` picks what is merged: a tier name, `"all"`
        (every tier summed), or `None` for the primary tier.

        `push_to_hub="<owner>/<repo>"` also uploads the result, after the local
        save. Repos are created PRIVATE unless `hub_private=False`: merged
        weights can reproduce what the user said. The token is `hub_token`, else
        `HF_TOKEN`, else the cached Hugging Face login.
        """
        return lifecycle.export_merged(
            self,
            user_id,
            output_path,
            tier=tier,
            push_to_hub=push_to_hub,
            hub_private=hub_private,
            hub_token=hub_token,
        )

    def graduate(self, user_id: str, *, mode: str = "collapse", tier: str | None = None) -> dict:
        """Permanently merge adapter weights into a per-user base model.

        - `mode="collapse"` (default): merge the adapter, or every tier summed.
        - `mode="single"` with `tier`: merge only that tier. The others keep
          weights that were learned against the old base, so their effect shifts.

        Every adapter is snapshotted first (`pre_graduate_<timestamp>`), the
        merged base is written to `<user>/base/`, fresh adapters are attached,
        and replay plus counters are cleared. Afterwards this Runtime serves
        only `user_id`; loading anyone else raises.
        """
        return lifecycle.graduate(self, user_id, mode=mode, tier=tier)

    def snapshot(self, user_id: str, snapshot_name: str) -> dict:
        """Save the current adapter(s) under `<user>/snapshots/<name>/`.

        Raises `FileExistsError` rather than overwrite an existing snapshot.
        Snapshots are never deleted automatically.
        """
        return lifecycle.snapshot(self, user_id, snapshot_name)

    def list_snapshots(self, user_id: str) -> list[dict]:
        """Every snapshot saved for `user_id`, newest first."""
        return storage.list_snapshots(self.root, user_id)

    def rollback(self, user_id: str, snapshot_name: str, *, tier: str | None = None) -> dict:
        """Restore an adapter from a snapshot; its optimizer state starts fresh.

        A multi-tier runtime restores one tier (`tier`, default primary), and
        can read single-tier snapshots into it. A single-tier runtime cannot
        read a multi-tier snapshot. The snapshot itself is kept.
        """
        return lifecycle.rollback(self, user_id, snapshot_name, tier=tier)

    def consolidate(
        self,
        user_id: str,
        *,
        src_tier: str,
        dst_tier: str,
        n_samples: int = 8,
        max_new_tokens: int = 128,
        confidence_threshold: float | None = None,
    ) -> dict:
        """Distill `src_tier` into `dst_tier` for one user.

        Sleep-cycle distillation: sample `n_samples` user prompts from the
        replay buffer, generate teacher responses with `src_tier` active,
        then train `dst_tier` on the (prompt, teacher_response) pairs.
        Net effect: `dst_tier` learns to mimic `src_tier`'s outputs on
        representative inputs, without any new ground-truth labels.

        With `confidence_threshold` set, teacher
        responses with mean surprise > threshold are filtered out before
        training. This prevents distilling low-confidence (likely
        hallucinatory) outputs into the destination tier.

        Multi-tier mode only — raises ValueError on a single-tier runtime.
        See `unmind.consolidation` for the algorithm details.

        Args:
            user_id: per-user state key.
            src_tier: tier whose drift is being distilled (the "teacher").
            dst_tier: tier that will learn from src.
            n_samples: how many replay-buffer entries to use as prompts.
                Capped at the buffer's actual size; 0 / empty buffer is a
                no-op.
            max_new_tokens: cap on each teacher generation length.
            confidence_threshold: when set, drop teacher responses with
                mean surprise (nats/token) above this threshold. None
                disables filtering.

        Returns a JSON-friendly summary with timings, loss trajectory,
        the (truncated) prompts + teacher responses that drove the
        update, and `samples_filtered` count.
        """
        from .consolidation import ConsolidationConfig, consolidate

        cfg = ConsolidationConfig(
            n_samples=n_samples,
            max_new_tokens=max_new_tokens,
            confidence_threshold=confidence_threshold,
        )
        result = consolidate(self, user_id, src_tier=src_tier, dst_tier=dst_tier, config=cfg)
        return result.detailed()

    def unlearn(
        self,
        user_id: str,
        *,
        user_message: str,
        assistant_message: str,
        target_tier: str | None = None,
        n_ascent_steps: int = 4,
        n_rehearsal_steps: int = 4,
        rehearsal_n_samples: int = 8,
        force: bool = False,
    ) -> dict:
        """Counterfactually undo a specific (user, assistant) pair.

        Locates the pair in turn history, removes any matching replay
        entries, runs gradient-ascent on the pair to push its loss up,
        then optional rehearsal-descent on the (cleaned) replay buffer to
        restore unrelated capability. Persists via `_save_active`.

        Use when a specific turn's content needs to be forgotten — privacy
        request, retracted information, accidental hallucination training.

        Args:
            user_id: per-user state key.
            user_message, assistant_message: exact-match content of the
                target pair. Auditable: `state.turns` is NOT mutated, so
                the conversation history of the unlearn event is preserved.
            target_tier: in multi-tier mode, which tier's adapter to ascend
                + rehearse. None defaults to `cfg.lora.primary_tier`.
            n_ascent_steps: gradient-ascent steps on the target.
            n_rehearsal_steps: gradient-descent steps on cleaned replay.
            rehearsal_n_samples: how many replay entries to use as
                rehearsal material.

        Returns a JSON-friendly summary with target loss before/after,
        rehearsal loss before/after, and the count of replay entries removed.
        """
        from .unlearn import UnlearnConfig, unlearn

        cfg = UnlearnConfig(
            n_ascent_steps=n_ascent_steps,
            n_rehearsal_steps=n_rehearsal_steps,
            rehearsal_n_samples=rehearsal_n_samples,
            force=force,
        )
        result = unlearn(
            self,
            user_id,
            user_message=user_message,
            assistant_message=assistant_message,
            target_tier=target_tier,
            config=cfg,
        )
        # Persist only when something actually changed — a safety short-circuit
        # (pair not found, no replay removed, no ascent) must not rewrite state.
        if result.found or result.replay_entries_removed or result.ascent_steps_taken:
            self.save_active()
        return result.summary()

    def clear_messages(self, user_id: str) -> dict:
        """Drop conversation turns and replay buffers; KEEP adapter weights.

        `update_count` and `last_loss` are kept too: they describe the adapter's
        training history, which survives. Returns what was cleared.
        """
        state = self.load_user(user_id)
        cleared = {
            "turns": len(state.turns),
            "replay": len(state.replay),
            "tier_replays": {name: len(b) for name, b in state.tier_replays.items()},
        }
        state.turns.clear()
        for buf in (state.replay, *state.tier_replays.values()):
            buf.clear()
        storage.save_state(self.root, state)
        return cleared

    # ---------- user switching ----------

    def _ensure_active(self, user_id: str) -> None:
        if self.active_user == user_id:
            return
        self._check_base_fits(user_id)
        self.save_active()
        # Until the load succeeds nobody is active. Otherwise a failed load
        # would leave a half-loaded adapter that the next save writes to disk.
        self.active_user = None
        self.state = None
        state = self._load_user(user_id)
        self.state = state
        self.active_user = user_id

    def _check_base_fits(self, user_id: str) -> None:
        """Refuse to run a user on a base that is not theirs."""
        storage.validate_name(user_id)
        if self._stale_base_reason:
            raise RuntimeError(self._stale_base_reason)
        if self.committed_user is not None:
            if self.committed_user != user_id:
                raise RuntimeError(
                    f"this Runtime runs on user {self.committed_user!r}'s graduated base and "
                    f"cannot serve {user_id!r}. Use a separate Runtime on the original base."
                )
        elif storage.has_graduated_base(self.root, user_id):
            raise RuntimeError(
                f"user {user_id!r} has a graduated base; their adapter is only valid on it. "
                "Create the Runtime with cfg.model.name = "
                "unmind.storage.resolve_base_model(root, user_id, cfg.model.name)."
            )

    def _load_user(self, user_id: str) -> UserState:
        """Load state, weights and optimizers. Adapters with nothing saved are
        reset to their initial weights, never left with the previous user's."""
        tiers = self.cfg.lora.tiers or {}
        state = storage.load_state(
            self.root,
            user_id,
            self.cfg.replay,
            tier_replay_cfgs={n: t.replay for n, t in tiers.items() if t.replay is not None},
        )
        if self.stack is not None and storage.migrate_legacy_to_tier(
            self.root, user_id, self._primary_tier
        ):
            log.info("migrated %s/adapter/ → %s/adapters/%s/", user_id, user_id, self._primary_tier)

        fresh: set[str | None] = set()
        for tier in self._tier_keys:
            if tier is not None and tiers[tier].auto_reset_on_load:
                self._discard_tier_on_disk(state, user_id, tier)
            adapter_dir = (
                storage.adapter_path(self.root, user_id)
                if tier is None
                else storage.tier_adapter_path(self.root, user_id, tier)
            )
            if (adapter_dir / "adapter_config.json").exists():
                # Clear error before an opaque tensor-shape failure.
                storage.validate_adapter_config_at(
                    adapter_dir,
                    self.lora_config_for(tier),
                    expected_base_model=self.cfg.model.name,
                    label=f"user {user_id}" + (f" tier {tier}" if tier else ""),
                )
                self.load_adapter_from(adapter_dir, tier=tier)
            else:
                self._set_adapter_state(tier, self._pristine[tier])
                fresh.add(tier)

        self.reset_optimizers()
        for tier in self._tier_keys:
            if tier not in fresh:
                self._restore_optimizer(user_id, tier)
        return state

    def _discard_tier_on_disk(self, state: UserState, user_id: str, tier: str) -> None:
        """Implement `auto_reset_on_load`: weights, optimizer and private replay."""
        tier_dir = storage.tier_adapter_path(self.root, user_id, tier)
        if tier_dir.exists():
            log.info(
                "tier %s for user %s: auto_reset_on_load → discarding persisted weights + replay",
                tier,
                user_id,
            )
            shutil.rmtree(tier_dir)
        if tier in state.tier_replays:
            state.tier_replays[tier].clear()
        storage.tier_replay_path(self.root, user_id, tier).unlink(missing_ok=True)

    def _restore_optimizer(self, user_id: str, tier: str | None) -> None:
        """Load saved Adam moments; start fresh (with a warning) if they don't fit."""
        try:
            saved = (
                storage.load_optimizer_state(self.root, user_id)
                if tier is None
                else storage.load_tier_optimizer_state(self.root, user_id, tier)
            )
            if saved is not None:
                self._optimizers[tier].load_state_dict(saved)
        except Exception as e:
            log.warning(
                "optimizer state on disk for user %s%s could not be restored (%s: %s); "
                "starting Adam state fresh.",
                user_id,
                f" tier {tier}" if tier else "",
                type(e).__name__,
                e,
            )
            self.reset_optimizers(tier)

    def save_active(self) -> None:
        """Persist the active user. No-op when nobody is active.

        Weights and optimizer go first and `meta.json` (which carries
        `update_count`) last, so a crash mid-save never advertises updates that
        the weights on disk do not contain.
        """
        if self.state is None or self.active_user is None:
            return
        user_id = self.active_user
        for tier, opt in self._optimizers.items():
            if tier is None:
                storage.save_adapter(self.root, user_id, self.model)
                storage.save_optimizer_state(self.root, user_id, opt)
            else:
                self.stack.save_tier(tier, storage.tier_adapter_path(self.root, user_id, tier))
                storage.save_tier_optimizer_state(self.root, user_id, tier, opt)
        self.activate_all()
        storage.save_state(self.root, self.state)

    # ---------- generation ----------

    def prompt_budget(self) -> int:
        """Most prompt tokens a turn may use.

        `cfg.generate.max_prompt_tokens`, or whatever `max_seq_length` leaves
        after reserving `max_new_tokens`.
        """
        budget = self.cfg.generate.max_prompt_tokens
        if budget is None:
            budget = self.cfg.model.max_seq_length - self.cfg.generate.max_new_tokens
        return max(int(budget), 1)

    def fit_prompt(self, messages: list[dict[str, str]]) -> FittedPrompt:
        """Render `messages`, evicting the oldest turns to fit `prompt_budget()`."""
        return fit_prompt(
            self.tokenizer,
            messages,
            self.prompt_budget(),
            fast=self.cfg.generate.fit_prompt_fast,
        )

    def _sampling_kwargs(self) -> dict:
        g = self.cfg.generate
        kwargs = {"do_sample": g.do_sample, "pad_token_id": self.tokenizer.eos_token_id}
        if g.do_sample:  # transformers warns about sampling knobs under greedy decode
            kwargs |= {"temperature": g.temperature, "top_p": g.top_p}
        return kwargs

    def _with_memory(self, state: UserState, messages: list[dict], user_id: str) -> list[dict]:
        """RAG-over-replay (`cfg.generate.memory_top_k`): prepend the best matches."""
        from .memory_reader import format_as_system_context, make_reader, select_top_k

        k = self.cfg.generate.memory_top_k
        entries = state.replay.entries()
        if k <= 0 or not entries:
            return messages
        reader = make_reader(self.cfg.generate.memory_reader)
        top = select_top_k(reader, messages[-1]["content"], entries, k)
        context = format_as_system_context(top)
        if not context:
            return messages
        self._record(
            TurnEvent(
                stage="generate",
                kind="rewrite",
                info={
                    "memory_retrieval": True,
                    "k_returned": len(top),
                    "k_requested": k,
                    "reader": reader.name,
                },
            ),
            user_id,
        )
        return [{"role": "system", "content": context}, *messages]

    async def _with_rewrite(self, messages: list[dict], user_id: str) -> list[dict]:
        """Reverse loop (`cfg.generate.rewrite_prompt`): rewrite the last user
        message for this prompt only. History and replay keep the original."""
        if not self.cfg.generate.rewrite_prompt:
            return messages
        from .prompt_rewrite import rewrite_message

        original = messages[-1]["content"]
        t0 = time.perf_counter()
        rewritten = await run_to_completion(
            rewrite_message,
            self.model,
            self.tokenizer,
            original,
            max_new_tokens=self.cfg.generate.rewrite_max_new_tokens,
        )
        self._record(
            TurnEvent(
                stage="generate",
                kind="rewrite",
                text=rewritten,
                duration_ms=(time.perf_counter() - t0) * 1000,
                info={
                    "original_length": len(original),
                    "rewrite_length": len(rewritten),
                    "rewritten": rewritten != original,
                },
            ),
            user_id,
        )
        return [*messages[:-1], {"role": "user", "content": rewritten}]

    async def _stream_generate(self, state: UserState, user_id: str) -> AsyncIterator[TurnEvent]:
        """Stream a response, then append it to history as the assistant turn."""
        self.backend.for_inference()
        messages = self._with_memory(state, state.messages(), user_id)
        messages = await self._with_rewrite(messages, user_id)

        prompt = self.fit_prompt(messages)
        state.diag.prompt_text = prompt.text  # benchmarks check what was really sent
        inputs = self.tokenizer(prompt.text, return_tensors="pt").to(self.model.device)

        t0 = time.perf_counter()
        yield self._record(
            TurnEvent(
                stage="generate",
                kind="start",
                tokens=prompt.tokens,
                info={"evicted_turns": prompt.evicted_turns} if prompt.evicted_turns else {},
            ),
            user_id,
        )
        generation = StreamingGeneration(
            self.model,
            self.tokenizer,
            inputs,
            max_new_tokens=self.cfg.generate.max_new_tokens,
            **self._sampling_kwargs(),
        )
        try:
            async for chunk in generation.chunks():
                yield TurnEvent(stage="generate", kind="token", text=chunk)  # not logged
        finally:
            await generation.aclose()

        state.diag.surprise = generation.mean_surprise()
        state.append_turn("assistant", generation.response, complete=not generation.truncated)
        yield self._complete(
            "generate",
            t0,
            user_id,
            tokens=generation.token_count,
            surprise=state.diag.surprise,
            info={"truncated": True} if generation.truncated else {},
        )

    # ---------- updates ----------

    def _pairs_from(self, history: list[dict[str, str]], reply: Turn) -> list[tuple[str, str]]:
        """The training pair for one reply; none if it is empty (nothing to learn
        except to say nothing)."""
        if not reply.content.strip():
            return []
        return [
            render_pair_for_sft(self.tokenizer, history, reply.content, complete=reply.complete)
        ]

    def _do_pre_update(self, state: UserState, target_tier: str | None = None) -> float | None:
        idx = self._most_recent_complete_pair_index(state)
        if idx is None:
            return None
        history = state.messages()[:idx]
        asst = state.turns[idx]
        current = self._pairs_from(history, asst)
        replay = self._replay_pairs(
            state, k=self._replay_k(len(current), target_tier), target_tier=target_tier
        )
        self._stash_mix(
            state, len(current), len(replay), self.replay_config_for(target_tier).mix_ratio
        )
        return self._run_update(current + replay, state, target_tier=target_tier)

    def _do_post_update(self, state: UserState, target_tier: str | None = None) -> float | None:
        if len(state.turns) < 2:
            return None
        asst = state.turns[-1]
        user = state.turns[-2]
        if asst.role != "assistant" or user.role != "user":
            return None
        history = state.messages()[:-1]
        current = self._pairs_from(history, asst)
        # (query -> fact) synthesis: distil the user's turn into probe-shaped
        # SFT pairs so the fact is trained as a TARGET, building the retrieval
        # path that plain SFT/NTP miss (docs/RESULTS.md "Mechanism").
        synth = self._synthesize_pairs(state, user.content) if self.cfg.synthesis.enabled else []
        replay = self._replay_pairs(
            state, k=self._replay_k(len(current), target_tier), target_tier=target_tier
        )
        self._stash_mix(
            state, len(current), len(replay), self.replay_config_for(target_tier).mix_ratio
        )
        state.diag.batch_mix["synth_pairs"] = len(synth)
        state.diag.batch_mix["synth_ms"] = round(state.diag.synth_ms, 1)
        loss = self._run_update(current + synth + replay, state, target_tier=target_tier)
        # Rehearse the synthesized (query -> fact) pairs across turns so the
        # fact isn't trained-once-then-evicted by later turns' SGD (pin-the-fact).
        if self.cfg.synthesis.enabled and self.cfg.synthesis.pin_replay:
            self._admit_synth_replay(state, target_tier)
        # Use the post-update SFT loss as the entry's `weight` — high loss
        # means the model was surprised by this turn, making it more
        # informative replay material under `ImportancePolicy`. FIFO and
        # Reservoir ignore the weight; the default 1.0 fallback keeps their
        # behaviour unaffected. The write goes to the per-tier
        # buffer when one is configured for `target_tier`, else the global.
        weight = loss if loss is not None and math.isfinite(loss) else 1.0
        if asst.content.strip():
            state.replay_for(target_tier).add(user, asst, weight=weight)
        return loss

    def _synthesize_pairs(self, state: UserState, user_message: str) -> list[tuple[str, str]]:
        """Distil `user_message` into probe-shaped (query, fact) SFT pairs.

        Returns rendered (prompt_text, response_text) pairs where the response
        is the verbatim fact — so training puts the fact in the target. Stashes
        the raw (query, fact) pairs on `state.diag.synth_pairs` (for pin_replay
        admission) and the synthesis wall-time on `state.diag.synth_ms` (for
        the post_update telemetry / latency visibility). Empty for short turns
        or when nothing usable survives (and fallback is off).
        """
        state.diag.synth_pairs = []
        state.diag.synth_ms = 0.0
        if len(user_message) < self.cfg.synthesis.min_user_chars:
            return []
        from .fact_synthesis import synthesize_qa_pairs

        self.backend.for_inference()
        t0 = time.perf_counter()
        qa = synthesize_qa_pairs(
            self.model,
            self.tokenizer,
            user_message,
            max_pairs=self.cfg.synthesis.max_pairs,
            max_new_tokens=self.cfg.synthesis.max_new_tokens,
            prompt_max_tokens=self.cfg.model.max_seq_length,
            verbatim_answers=self.cfg.synthesis.verbatim_answers,
            fallback_on_empty=self.cfg.synthesis.fallback_on_empty,
        )
        state.diag.synth_ms = (time.perf_counter() - t0) * 1000
        state.diag.synth_pairs = list(qa)
        out: list[tuple[str, str]] = []
        for q, a in qa:
            p, r = render_pair_for_sft(self.tokenizer, [{"role": "user", "content": q}], a)
            out.append((p, r))
        return out

    @staticmethod
    def _norm_fact(s: str) -> str:
        return " ".join(s.lower().split())

    def _admit_synth_replay(self, state: UserState, target_tier: str | None) -> None:
        """Admit the turn's synthesized (query -> fact) pairs to the replay
        buffer so they rehearse on subsequent post-updates (pin-the-fact).

        Uses a high importance `replay_weight` (not OS-level pinning) so under
        ImportancePolicy the fact resists eviction AND is oversampled, without
        risking the all-slots-pinned refusal or evicting the very fact it's
        meant to keep. Dedups by NORMALISED ANSWER-SPAN against the buffer (not
        by pair) so the same fact isn't admitted twice across turns and doesn't
        double-weight against the real (user, assistant) turn entry.
        """
        raw_qa = state.diag.synth_pairs
        if not raw_qa:
            return
        buf = state.replay_for(target_tier)
        seen = {self._norm_fact(e.pair.assistant_turn.content) for e in buf.entries()}
        added = 0
        deduped = 0
        weight = self.cfg.synthesis.replay_weight
        for q, a in raw_qa:
            na = self._norm_fact(a)
            if na in seen:
                deduped += 1
                continue
            buf.add(Turn("user", q), Turn("assistant", a), weight=weight)
            seen.add(na)
            added += 1
        state.diag.batch_mix["synth_replay_added"] = added
        state.diag.batch_mix["synth_replay_deduped"] = deduped

    def _run_update(
        self,
        pairs,
        state: UserState,
        *,
        target_tier: str | None = None,
    ) -> float | None:
        state.diag.alerts = []
        if not pairs:
            return None
        self.backend.for_training()
        if self.cfg.train.loss == "ntp":
            # Whole-turn next-token-prediction: every token (incl. the user's
            # statement) is a target, so user facts become emittable tokens
            # rather than masked context (see docs/RESULTS.md "Mechanism").
            batch = build_ntp_batch(
                self.tokenizer,
                [p + r for p, r in pairs],
                max_length=self.cfg.model.max_seq_length,
                device=self.model.device,
            )
        else:
            batch = build_sft_batch(
                self.tokenizer,
                pairs,
                max_length=self.cfg.model.max_seq_length,
                device=self.model.device,
            )

        tier = self.resolve_tier(target_tier)
        optimizer = self.activate_for_training(tier)
        losses = update(self.model, optimizer, batch, self.train_config_for(tier))
        last = losses[-1]
        # Non-finite steps are skipped by `train_step`, so only count an update
        # that changed the weights, and only record a meaningful loss.
        applied = [x for x in losses if math.isfinite(x)]
        if applied:
            state.update_count += 1
            state.last_loss = applied[-1]

        # D-tier health watch — observe BEFORE restoring the inference set so
        # the active-for-training tier's params are still the ones in scope for
        # the Frobenius norm. Alerts are stashed for turn() to emit; a NaN under
        # nan_policy='halt' raises here (propagates out of to_thread → turn()).
        if self._monitor is not None:
            norm = self._active_adapter_norm() if self._monitor.needs_delta_norm else None
            alerts = self._monitor.observe(
                loss=last, adapter_delta_norm=norm, update_count=state.update_count
            )
            state.diag.alerts = alerts
            for a in alerts:
                log.warning("DriftMonitor[%s]: %s", a.kind, a.message)
            if self.cfg.monitor.nan_policy == "halt" and any(a.kind == "nan_loss" for a in alerts):
                self.activate_all()
                raise RuntimeError(f"DriftMonitor halt (nan_policy=halt): {alerts[0].message}")

        self.activate_all()  # the next generate uses every tier, not just this one
        return last

    def _active_adapter_norm(self) -> float:
        """Frobenius norm of the currently-trainable LoRA params (the tier just
        updated). Cheap: sum of squared norms over requires_grad params."""
        total = 0.0
        for p in self.model.parameters():
            if p.requires_grad:
                total += float(p.detach().float().pow(2).sum().item())
        return math.sqrt(total)

    # ---------- forward-only adaptation (hypernet, C1) ----------

    def _build_hypernet(self):
        """Construct a zero-init Hypernet sized to the active adapter's target
        layer. Reads the live LoRA `(A, B)` shapes so dims always match."""
        from .hypernet import Hypernet, HypernetSpec

        target = self.cfg.hypernet.target_layer
        sd = self.adapter_state()
        a_key = next((k for k in sd if target in k and ".lora_A." in k), None)
        b_key = next((k for k in sd if target in k and ".lora_B." in k), None)
        if a_key is None or b_key is None:
            raise ValueError(
                f"cfg.hypernet.target_layer={target!r} has no LoRA pair in the adapter; "
                f"target_modules are {self.cfg.lora.target_modules}."
            )
        a, b = sd[a_key], sd[b_key]
        rank, in_dim = int(a.shape[0]), int(a.shape[1])
        out_dim = int(b.shape[0])
        embedding_dim = int(self.model.get_input_embeddings().weight.shape[1])
        spec = HypernetSpec(
            target_layer=target,
            embedding_dim=embedding_dim,
            in_dim=in_dim,
            out_dim=out_dim,
            rank=rank,
            hidden_dim=self.cfg.hypernet.hidden_dim,
        )
        return Hypernet(spec)  # CPU; zero-init → predicts zeros until trained

    def _apply_hypernet(self, state: UserState) -> dict:
        """Predict a LoRA delta from the history summary and blend it onto the
        active adapter (forward-only, no backprop). Returns a telemetry dict."""
        from .hypernet import blend_lora, predict_lora_pair, summary_embedding

        emb = summary_embedding(
            self.model,
            self.tokenizer,
            state.messages(),
            max_tokens=self.cfg.hypernet.embedding_max_tokens,
        )
        delta_a, delta_b = predict_lora_pair(self._hypernet, emb)
        device = self.model.device
        delta_a = delta_a.to(device)
        delta_b = delta_b.to(device)
        target = self.cfg.hypernet.target_layer
        sd = self.adapter_state()
        blended = blend_lora(sd, target, delta_a, delta_b, alpha=self.cfg.hypernet.alpha)
        self._set_adapter_state(None, blended)
        # Count the pairs we actually blended (shape-matched, target-matching).
        n_pairs = sum(
            1
            for k, v in sd.items()
            if target in k
            and (
                (".lora_A." in k and v.shape == delta_a.shape)
                or (".lora_B." in k and v.shape == delta_b.shape)
            )
        )
        return {
            "target_layer": target,
            "alpha": self.cfg.hypernet.alpha,
            "blended_pairs": n_pairs,
            "delta_norm": float(delta_b.detach().float().norm().item()),
        }

    def _replay_pairs(
        self,
        state: UserState,
        k: int,
        *,
        target_tier: str | None = None,
    ) -> list[tuple[str, str]]:
        """Sample `k` replay pairs from the buffer that owns `target_tier`.

        When `target_tier` has a per-tier buffer configured via
        `cfg.lora.tiers.<n>.replay`, sample from it. Else (single-tier mode,
        or tiers without per-tier replay), draw from the global buffer.
        """
        if k <= 0:
            return []
        buffer = state.replay_for(target_tier)
        out: list[tuple[str, str]] = []
        for tp in buffer.sample(k):
            out += self._pairs_from([tp.user_turn.to_message()], tp.assistant_turn)
        return out

    def _replay_k(self, current_size: int, target_tier: str | None = None) -> int:
        """Probabilistic replay count whose long-run mean makes the ACHIEVED
        replay fraction equal the effective `mix_ratio`.

        For a batch with `current_size` fresh pairs and `k` replay pairs the
        replay fraction is `k / (current_size + k)`; setting that equal to `r`
        gives a target `k = current_size * r / (1 - r)`. We draw the integer
        floor and add one more with probability equal to the fractional part,
        so over many turns the aggregate replay fraction converges to `r`
        (e.g. 0.25 actually delivers ~25% replay, not the old floored ~50%).
        `mix_ratio` is validated `< 1`, so the denominator is always positive.
        """
        r = self.replay_config_for(target_tier).mix_ratio
        if r <= 0 or current_size <= 0:
            return 0
        target = current_size * r / (1.0 - r)
        k = int(target)
        if self._mix_rng.random() < (target - k):
            k += 1
        return k

    @staticmethod
    def _stash_mix(
        state: UserState, current_pairs: int, replay_pairs: int, mix_ratio: float
    ) -> None:
        """Record this update's achieved batch composition for telemetry.

        Surfaced on the pre/post_update.complete TurnEvent, so the achieved
        replay fraction can be checked against `mix_ratio` from the event log.
        """
        total = current_pairs + replay_pairs
        state.diag.batch_mix = {
            "current_pairs": current_pairs,
            "replay_pairs": replay_pairs,
            "replay_fraction": (replay_pairs / total) if total else 0.0,
            "mix_ratio_effective": mix_ratio,
        }

    def _update_info(self, state: UserState, target_tier: str | None) -> dict:
        """Merge the stashed mix composition with the target tier for an event."""
        info = dict(state.diag.batch_mix)
        if target_tier:
            info["target_tier"] = target_tier
        return info

    @staticmethod
    def _most_recent_complete_pair_index(state: UserState) -> int | None:
        for i in range(len(state.turns) - 1, 0, -1):
            if state.turns[i].role == "assistant" and state.turns[i - 1].role == "user":
                return i
        return None

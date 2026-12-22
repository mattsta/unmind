"""Streaming generation on a worker thread, with guaranteed cleanup.

`model.generate` blocks, so it runs on a thread that feeds a
`TextIteratorStreamer`. Two failure modes need care:

- **generate raises**: the streamer is never told the stream ended, so a reader
  would block until its timeout. The worker always closes the streamer.
- **the consumer stops early** (client disconnect, Ctrl-C): the worker would
  keep using the model after the runtime released its lock. `aclose()` asks
  generation to stop at the next token and waits for the thread to exit.
"""

from __future__ import annotations

import asyncio
import math
import threading
from collections.abc import AsyncIterator
from typing import Any

import torch
from transformers import StoppingCriteria, StoppingCriteriaList, TextIteratorStreamer

from .workers import run_to_completion

_DONE = object()


class _StopOnEvent(StoppingCriteria):
    def __init__(self, event: threading.Event) -> None:
        self._event = event

    def __call__(self, input_ids: torch.Tensor, scores: Any, **_: Any) -> torch.Tensor:
        return torch.full(
            (input_ids.shape[0],), self._event.is_set(), dtype=torch.bool, device=input_ids.device
        )


class StreamingGeneration:
    """One cancellable `model.generate` call.

    Usage: iterate `chunks()`, then read `response`, `token_count` and
    `mean_surprise()`. Always `await aclose()` in a `finally`.
    """

    def __init__(self, model: Any, tokenizer: Any, inputs: Any, **gen_kwargs: Any) -> None:
        self._prompt_tokens = int(inputs["input_ids"].shape[1])
        self._stop = threading.Event()
        # No timeout: the worker always ends the stream, and a first token can
        # legitimately take minutes (cold compile, long prompt on CPU).
        self._streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
        self._kwargs = {
            "input_ids": inputs["input_ids"],
            "attention_mask": inputs["attention_mask"],
            "streamer": self._streamer,
            "stopping_criteria": StoppingCriteriaList([_StopOnEvent(self._stop)]),
            # RAW next-token logits. `output_scores` would be warped by
            # temperature/top_p, making surprise depend on sampling settings.
            "output_logits": True,
            "return_dict_in_generate": True,
            **gen_kwargs,
        }
        self._model = model
        self._out: Any = None
        self._error: BaseException | None = None
        self._thread = threading.Thread(target=self._run, name="unmind-generate", daemon=True)
        self._parts: list[str] = []

    def _run(self) -> None:
        try:
            with torch.no_grad():
                self._out = self._model.generate(**self._kwargs)
        except BaseException as exc:
            self._error = exc
            # generate() only ends the stream on success. Signal the queue directly:
            # `end()` would first decode leftovers, which could itself raise.
            self._streamer.text_queue.put(self._streamer.stop_signal)

    async def chunks(self) -> AsyncIterator[str]:
        """Yield decoded text as it arrives. Re-raises any generation error."""
        self._thread.start()
        loop = asyncio.get_running_loop()
        while (chunk := await loop.run_in_executor(None, next, self._streamer, _DONE)) is not _DONE:
            self._parts.append(chunk)
            yield chunk
        await loop.run_in_executor(None, self._thread.join)
        if self._error is not None:
            raise self._error

    async def aclose(self) -> None:
        """Stop generation if still running and wait for the worker to exit."""
        self._stop.set()
        if self._thread.is_alive():
            await run_to_completion(self._thread.join)

    @property
    def response(self) -> str:
        return "".join(self._parts)

    @property
    def truncated(self) -> bool:
        """True if the reply stopped at `max_new_tokens` rather than by itself."""
        return self._out is not None and hit_length_cap(
            self._model, self._out.sequences[0][self._prompt_tokens :]
        )

    @property
    def token_count(self) -> int:
        if self._out is None:
            return 0
        return int(self._out.sequences.shape[1]) - self._prompt_tokens

    def mean_surprise(self) -> float:
        """Mean -log p(token) in nats over the generated tokens (0.0 if undefined)."""
        if self._out is None:
            return 0.0
        generated = self._out.sequences[0][self._prompt_tokens :]
        return mean_surprise(self._out.logits, generated)


def hit_length_cap(model: Any, generated: torch.Tensor) -> bool:
    """Whether generation ended without the model producing an end token."""
    eos = model.generation_config.eos_token_id
    ends = set(eos) if isinstance(eos, list | tuple) else {eos}
    return len(generated) == 0 or int(generated[-1]) not in ends


def mean_surprise(step_logits: Any, token_ids: torch.Tensor) -> float:
    """Mean negative log-likelihood of `token_ids` under per-step raw logits."""
    if not step_logits or len(token_ids) == 0:
        return 0.0
    n = min(len(step_logits), len(token_ids))
    nll = [-torch.log_softmax(step_logits[i][0].float(), dim=-1)[token_ids[i]] for i in range(n)]
    value = float(torch.stack(nll).mean())
    return value if math.isfinite(value) else 0.0

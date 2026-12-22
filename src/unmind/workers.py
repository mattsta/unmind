"""Run blocking model work off the event loop without losing track of it."""

from __future__ import annotations

import asyncio
import contextvars
import functools
from collections.abc import Callable


async def run_to_completion[**P, T](fn: Callable[P, T], *args: P.args, **kwargs: P.kwargs) -> T:
    """Like `asyncio.to_thread`, but cancellation waits for the thread to finish.

    A thread cannot be interrupted. With plain `to_thread`, cancelling a turn
    returns immediately and releases the model lock while the thread is still
    training, so the next turn would race it on the same weights. Here the
    cancellation is delivered only once the work is done.
    """
    call = functools.partial(contextvars.copy_context().run, fn, *args, **kwargs)
    future = asyncio.get_running_loop().run_in_executor(None, call)
    cancelled: asyncio.CancelledError | None = None
    while not future.done():
        try:
            await asyncio.shield(future)
        except asyncio.CancelledError as exc:
            cancelled = exc
        except BaseException:
            break  # re-raised by future.result() below
    if cancelled is not None:
        future.exception()  # mark retrieved
        raise cancelled
    return future.result()

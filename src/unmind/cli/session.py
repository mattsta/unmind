"""Opening a runtime for one user, with readable failures."""

from __future__ import annotations

import contextlib
import os
import time
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING

from rich.markup import escape

from unmind import storage
from unmind.config import UnmindConfig
from unmind.console import configure_logging, console, fail, humans_to_stderr

if TYPE_CHECKING:
    from unmind.runtime import Runtime

# Failures a user can act on. Anything else is a bug and keeps its traceback.
EXPECTED_ERRORS = (ValueError, RuntimeError, OSError, NotImplementedError)


def require_user(root: Path, user: str) -> None:
    """Exit unless `user` has state under `root`; a typo should not look like an empty user."""
    try:
        exists = storage.user_dir(root, user).is_dir()
    except ValueError as e:
        fail(escape(str(e)))
    if not exists:
        fail(
            f"no state for user [bold]{escape(user)}[/bold] under {root}",
            hint=f"`unmind users --state_root {root}` lists the users stored there",
        )


@contextlib.contextmanager
def expected_errors(action: str) -> Iterator[None]:
    try:
        yield
    except EXPECTED_ERRORS as e:
        fail(f"{action} failed: {type(e).__name__}: {escape(str(e))}")


@contextlib.contextmanager
def open_runtime(
    cfg: UnmindConfig, user: str, *, json_out: bool = False, must_exist: bool = True
) -> Iterator[tuple[Runtime, float]]:
    """Load the right base model for `user`, make them active, and clean up.

    Yields `(runtime, model_load_ms)`. Uses the user's graduated base when they
    have one. Adapter/config mismatches are reported before the model loads.
    """
    if json_out:
        humans_to_stderr()
    configure_logging()
    cfg = cfg.model_copy(deep=True)
    root = Path(cfg.storage.root)
    if must_exist:
        require_user(root, user)

    with expected_errors("startup"):
        base = storage.resolve_base_model(root, user, cfg.model.name)
        if base != cfg.model.name:
            console.print(f"[dim]·[/dim] using [cyan]{user}[/cyan]'s graduated base: {base}")
            cfg.model.name = base
        if not cfg.lora.tiers and storage.adapter_exists(root, user):
            storage.validate_adapter_config(root, user, cfg.lora, expected_base_model=base)

    if not Path(cfg.model.name).exists() and not os.environ.get("HF_TOKEN"):
        console.print(
            "[dim]· HF_TOKEN is not set: gated models will fail and downloads are rate-limited[/dim]"
        )
    console.print(f"[dim]·[/dim] loading model [cyan]{cfg.model.name}[/cyan]…")
    t0 = time.perf_counter()
    from unmind.runtime import Runtime  # torch import: only once we need it

    with expected_errors("model load"):
        rt = Runtime(cfg)
    try:
        load_ms = (time.perf_counter() - t0) * 1000
        console.print(f"[dim]· model ready ({load_ms / 1000:.1f}s)[/dim]")
        with expected_errors("user load"):
            rt.load_user(user)
        yield rt, load_ms
    finally:
        rt.close()

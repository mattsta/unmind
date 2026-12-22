"""Terminal output shared by the CLI and benchmarks.

Contract: stdout carries the result. When a command emits JSON, everything
meant for a human (progress, warnings, tables) goes to stderr, so
`unmind stats --user x | jq` always works.
"""

from __future__ import annotations

import json
import logging
import math
import sys
from typing import Any, NoReturn

from rich.console import Console
from rich.logging import RichHandler

console = Console(highlight=False)


def humans_to_stderr() -> None:
    """Reserve stdout for machine-readable output for the rest of the process."""
    console.stderr = True


def json_safe(obj: Any) -> Any:
    """Copy of `obj` with NaN/Inf as None: they are not valid JSON."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [json_safe(v) for v in obj]
    return obj


def emit_json(obj: Any) -> None:
    """Write `obj` to stdout as plain JSON: no colour, no wrapping."""
    sys.stdout.write(json.dumps(json_safe(obj), indent=2, ensure_ascii=False, default=str) + "\n")
    sys.stdout.flush()


def fail(message: str, *, hint: str | None = None, code: int = 1) -> NoReturn:
    """Print an error (Rich markup allowed) to stderr and exit non-zero."""
    err = Console(stderr=True, highlight=False)
    err.print(f"[red bold]error:[/red bold] {message}")
    if hint:
        err.print(f"[dim]hint: {hint}[/dim]")
    raise SystemExit(code)


def configure_logging() -> None:
    """Route `unmind` log records (warnings about drift, fallbacks, ...) through Rich."""
    logger = logging.getLogger("unmind")
    if any(isinstance(h, RichHandler) for h in logger.handlers):
        return
    handler = RichHandler(console=console, show_time=False, show_path=False, markup=False)
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False

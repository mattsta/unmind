"""Backend selection — a self-managing `BackendRegistry`.

A backend is registered with a factory + a `probe()` (can it load on this
host?) + auto-selection metadata. `select(cfg)` honours an explicit
`cfg.backend.kind` or, for `kind="auto"`, picks the highest-priority
auto-eligible backend whose probe passes. Adding a backend is a
`BACKENDS.register(...)` call — no edit to a dispatcher and no closed
`Literal` to grow inside this module (see docs/EXTENDING.md recipe 2).
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass

from unmind.backends.base import Backend
from unmind.config import UnmindConfig

log = logging.getLogger(__name__)


class UnsupportedBackendError(RuntimeError):
    """Raised when no usable backend matches the request (clear, typed)."""


@dataclass
class _Entry:
    factory: Callable[[UnmindConfig], Backend]
    probe: Callable[[], bool]
    auto_select: bool
    auto_priority: int


class BackendRegistry:
    """Registry of named backends + their host-capability probes."""

    def __init__(self) -> None:
        self._entries: dict[str, _Entry] = {}

    def register(
        self,
        kind: str,
        factory: Callable[[UnmindConfig], Backend],
        *,
        probe: Callable[[], bool],
        auto_select: bool = True,
        auto_priority: int = 0,
    ) -> None:
        """Register a backend.

        `probe()` returns whether this backend can load on the current host.
        `auto_select` marks it eligible for `kind="auto"`; `auto_priority`
        orders the auto candidates (higher wins).
        """
        self._entries[kind] = _Entry(factory, probe, auto_select, auto_priority)

    def kinds(self) -> list[str]:
        return sorted(self._entries)

    def can_load(self, kind: str) -> bool:
        entry = self._entries.get(kind)
        return bool(entry and entry.probe())

    def select(self, cfg: UnmindConfig) -> Backend:
        kind = cfg.backend.kind
        if kind == "auto":
            kind = self._auto_kind()
            log.info("auto-selected backend: %s", kind)
        entry = self._entries.get(kind)
        if entry is None:
            raise UnsupportedBackendError(
                f"unknown backend kind {kind!r}; registered: {self.kinds()}"
            )
        return entry.factory(cfg)

    def _auto_kind(self) -> str:
        candidates = sorted(
            (
                (e.auto_priority, kind)
                for kind, e in self._entries.items()
                if e.auto_select and e.probe()
            ),
            reverse=True,
        )
        if not candidates:
            raise UnsupportedBackendError(
                f"no auto-selectable backend can load on this host; registered: {self.kinds()}"
            )
        return candidates[0][1]


# ---------- probes (no heavy imports at module load) ----------


def _hf_probe() -> bool:
    return True  # transformers + peft run on CUDA / MPS / CPU


def _unsloth_probe() -> bool:
    import torch

    if not torch.cuda.is_available():
        return False
    try:
        import unsloth  # noqa: F401
    except (ImportError, RuntimeError, NotImplementedError) as e:
        log.warning("unsloth unavailable on CUDA host (%s); not auto-selectable", e)
        return False
    return True


def _mlx_probe() -> bool:
    import platform

    if platform.system() != "Darwin" or platform.machine() != "arm64":
        return False
    try:
        import mlx.core  # noqa: F401
    except ImportError:
        return False
    return True


# ---------- factories (late import so torch/unsloth/mlx load only when used) ----------


def _hf_factory(cfg: UnmindConfig) -> Backend:
    from unmind.backends.hf_backend import HFBackend

    return HFBackend(cfg)


def _unsloth_factory(cfg: UnmindConfig) -> Backend:
    from unmind.backends.unsloth_backend import UnslothBackend

    return UnslothBackend(cfg)


def _mlx_factory(cfg: UnmindConfig) -> Backend:
    from unmind.backends.mlx_backend import MLXBackend

    return MLXBackend(cfg)


BACKENDS = BackendRegistry()
# unsloth preferred on CUDA hosts; hf is the universal fallback. MLX is
# recognized (probe = Apple-Silicon + mlx installed) but NOT auto-selectable —
# its training path is not yet wired, so explicit opt-in surfaces a clear error
# rather than auto-selection silently breaking the loop.
BACKENDS.register("unsloth", _unsloth_factory, probe=_unsloth_probe, auto_priority=20)
BACKENDS.register("hf", _hf_factory, probe=_hf_probe, auto_priority=0)
BACKENDS.register("mlx", _mlx_factory, probe=_mlx_probe, auto_select=False, auto_priority=10)


def select_backend(cfg: UnmindConfig) -> Backend:
    """Module-level entry point used by Runtime — delegates to `BACKENDS`."""
    return BACKENDS.select(cfg)

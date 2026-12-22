"""Model-free tests for the BackendRegistry seam.

Exercises registration / probing / auto-selection / typed errors without
loading any model. The real hf + unsloth backends are covered by the smoke
suite; here we test the registry logic with fakes plus the live BACKENDS
metadata (kinds, the MLX recognized-but-unwired path).
"""

from __future__ import annotations

import pytest

from unmind.backends import BACKENDS, BackendRegistry, UnsupportedBackendError, select_backend
from unmind.config import BackendConfig, UnmindConfig


class _FakeBackend:
    def __init__(self, cfg):
        self.cfg = cfg
        self.kind = "fake"


def test_register_select_and_kinds():
    reg = BackendRegistry()
    reg.register("fake", lambda cfg: _FakeBackend(cfg), probe=lambda: True)
    assert reg.kinds() == ["fake"]
    cfg = UnmindConfig()
    cfg.backend.kind = "fake"  # mutate past the config Literal (test-only kind)
    got = reg.select(cfg)
    assert isinstance(got, _FakeBackend)


def test_can_load_reflects_probe():
    reg = BackendRegistry()
    reg.register("yes", lambda cfg: _FakeBackend(cfg), probe=lambda: True)
    reg.register("no", lambda cfg: _FakeBackend(cfg), probe=lambda: False)
    assert reg.can_load("yes") is True
    assert reg.can_load("no") is False
    assert reg.can_load("unregistered") is False


def test_unknown_kind_raises_typed_error():
    reg = BackendRegistry()
    reg.register("only", lambda cfg: _FakeBackend(cfg), probe=lambda: True)
    # Bypass the config Literal by hand-rolling a tiny stand-in cfg.
    cfg = UnmindConfig()
    cfg.backend.kind = "ghost"  # not registered
    with pytest.raises(UnsupportedBackendError, match="unknown backend"):
        reg.select(cfg)


def test_auto_picks_highest_priority_passing_probe():
    reg = BackendRegistry()
    reg.register("low", lambda cfg: _FakeBackend({"k": "low"}), probe=lambda: True, auto_priority=1)
    reg.register(
        "high", lambda cfg: _FakeBackend({"k": "high"}), probe=lambda: True, auto_priority=9
    )
    reg.register(
        "off",
        lambda cfg: _FakeBackend({"k": "off"}),
        probe=lambda: True,
        auto_priority=99,
        auto_select=False,
    )
    cfg = UnmindConfig(backend=BackendConfig(kind="auto"))
    got = reg.select(cfg)
    assert got.cfg["k"] == "high"  # highest auto_priority among auto-eligible


def test_auto_skips_failing_probes():
    reg = BackendRegistry()
    reg.register("a", lambda cfg: _FakeBackend({"k": "a"}), probe=lambda: False, auto_priority=9)
    reg.register("b", lambda cfg: _FakeBackend({"k": "b"}), probe=lambda: True, auto_priority=1)
    cfg = UnmindConfig(backend=BackendConfig(kind="auto"))
    assert reg.select(cfg).cfg["k"] == "b"  # a's probe failed → b


def test_auto_with_no_candidates_raises():
    reg = BackendRegistry()
    reg.register("a", lambda cfg: _FakeBackend(cfg), probe=lambda: False)
    cfg = UnmindConfig(backend=BackendConfig(kind="auto"))
    with pytest.raises(UnsupportedBackendError, match="no auto-selectable"):
        reg.select(cfg)


# ---------- live registry ----------


def test_live_registry_has_builtins():
    assert set(BACKENDS.kinds()) == {"hf", "unsloth", "mlx"}
    assert BACKENDS.can_load("hf") is True  # hf always loads


def test_mlx_is_recognized_but_not_auto_selectable():
    # mlx must never be auto-picked (its training path isn't wired); explicit
    # selection raises a clear, actionable NotImplementedError before any load.
    cfg = UnmindConfig(backend=BackendConfig(kind="mlx"))
    with pytest.raises(NotImplementedError, match="MLX backend"):
        select_backend(cfg)

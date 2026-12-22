"""Shared pytest fixtures and helpers.

Every test that needs disk space must use a project-local scratch directory
(provided by the `scratch_root` fixture). Nothing is allowed to write outside
the project tree — see `feedback_no_outside_writes.md`.

Tests that need the model use the `runtime` fixture, which spins up a small
SmolLM2 once per session. Pure-python tests (storage validation, telemetry
serialization) should depend only on `scratch_root` and stay model-free.
"""

from __future__ import annotations

import os
import shutil
import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest

# Paths inside the repo. Tests must NEVER write outside these.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCRATCH_ROOT = PROJECT_ROOT / "tests" / ".scratch"

# Redirect pytest's built-in `tmp_path` into the project tree too. Set at import
# time so it is in place before any fixture (or xdist worker) asks for a temp dir.
SCRATCH_ROOT.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("PYTEST_DEBUG_TEMPROOT", str(SCRATCH_ROOT))

# Tiny model that round-trips on CPU/MPS in seconds, not minutes.
SMOKE_MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"


def _cleanup(path: Path) -> None:
    """Remove path unless UNMIND_KEEP_SCRATCH is truthy (debug aid)."""
    if os.environ.get("UNMIND_KEEP_SCRATCH"):
        return
    if path.exists():
        shutil.rmtree(path, ignore_errors=True)


@pytest.fixture
def scratch_dir(request: pytest.FixtureRequest) -> Iterator[Path]:
    """Per-test scratch directory under tests/.scratch/<test-name>-<rand>.

    Auto-cleaned after the test unless UNMIND_KEEP_SCRATCH=1 is set, in which
    case it persists for inspection. The path is project-local — never `/tmp`
    or any system-wide path.
    """
    tag = uuid.uuid4().hex[:8]
    path = SCRATCH_ROOT / f"{request.node.name}-{tag}"
    path.mkdir(parents=True, exist_ok=True)
    try:
        yield path
    finally:
        _cleanup(path)


@pytest.fixture
def state_root(scratch_dir: Path) -> Path:
    """A `.unmind_state`-shaped root inside the per-test scratch dir."""
    root = scratch_dir / "state"
    root.mkdir(parents=True, exist_ok=True)
    return root


@pytest.fixture(scope="session")
def shared_runtime():
    """Session-scoped Runtime against SMOKE_MODEL.

    Heavy: loads the model once, reused across all tests in the session.
    Tests that mutate per-user state should use a fresh user_id (uuid hex)
    so they don't collide. Storage root is also session-scoped under
    tests/.scratch/_session_runtime-<rand>.
    """
    from unmind.config import (
        ModelConfig,
        StorageConfig,
        TrainStepConfig,
        UnmindConfig,
    )
    from unmind.runtime import Runtime

    # Unique per process: parallel workers (or two concurrent pytest runs) must
    # not share a state root, because teardown deletes it.
    session_root = SCRATCH_ROOT / f"_session_runtime-{uuid.uuid4().hex[:8]}"
    session_root.mkdir(parents=True, exist_ok=True)

    cfg = UnmindConfig(
        model=ModelConfig(name=SMOKE_MODEL, load_in_4bit=False, max_seq_length=1024),
        train=TrainStepConfig(
            optimizer="adamw",  # 8bit is CUDA-only; tests run on CPU/MPS
            max_steps_per_update=1,  # keep tests fast
        ),
        storage=StorageConfig(root=str(session_root)),
    )
    rt = Runtime(cfg)
    try:
        yield rt
    finally:
        rt.close()
        _cleanup(session_root)


@pytest.fixture
def fresh_user_id() -> str:
    """A unique per-test user id so concurrent or sequential tests don't share state."""
    return f"test_{uuid.uuid4().hex[:12]}"

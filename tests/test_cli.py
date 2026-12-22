"""CLI contract tests: exit codes, stdout/stderr split, REPL dispatch (no model load)."""

from __future__ import annotations

import json
import logging
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

import unmind
from unmind import storage
from unmind.cli import COMMANDS
from unmind.cli import main as cli_main
from unmind.cli.repl import COMMANDS as SLASH
from unmind.cli.repl import QuitSession, Repl
from unmind.config import ReplayConfig, UnmindConfig
from unmind.console import console

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def run(monkeypatch, capsys):
    """Run `unmind <args>` in-process. Returns (exit code, stdout, stderr)."""

    # Commands configure the `unmind` logger; undo that so later tests can capture logs.
    logger = logging.getLogger("unmind")
    monkeypatch.setattr(logger, "handlers", list(logger.handlers))
    monkeypatch.setattr(logger, "propagate", logger.propagate)
    monkeypatch.setattr(logger, "level", logger.level)

    def _run(*args: str):
        monkeypatch.setattr(sys, "argv", ["unmind", *args])
        monkeypatch.setattr(console, "stderr", False)
        try:
            cli_main()
            code = 0
        except SystemExit as e:
            code = e.code or 0
        out = capsys.readouterr()
        return code, out.out, out.err

    return _run


@pytest.fixture
def root(tmp_path):
    state = storage.load_state(tmp_path, "alice", ReplayConfig())
    state.append_turn("user", "hi")
    state.append_turn("assistant", "hello")
    state.update_count = 3
    storage.save_state(tmp_path, state)
    return tmp_path


def test_stats_and_users_print_pure_json(run, root):
    code, out, _ = run("stats", "--user", "alice", "--state_root", str(root))
    assert code == 0 and json.loads(out)["update_count"] == 3
    code, out, _ = run("users", "--state_root", str(root), "--json_out", "true")
    assert code == 0 and [u["user_id"] for u in json.loads(out)] == ["alice"]


@pytest.mark.parametrize(
    "args",
    [
        ("stats", "--user", "nobody"),
        ("stats", "--user", "../alice"),
        ("inspect", "--user", "alice"),  # exists but has no adapter
        ("diff", "--user_a", "alice", "--user_b", "nobody"),
        ("compress", "--user", "alice", "--rank", "4"),
        ("reset", "--user", "nobody", "--yes", "true"),
    ],
)
def test_failures_exit_nonzero_with_message_on_stderr(run, root, args):
    code, out, err = run(*args, "--state_root", str(root))
    assert code == 1 and out == "" and "error:" in err


def test_model_commands_reject_unknown_user_before_loading(run, root):
    code, _, err = run(
        "snapshot", "--user", "nobody", "--name", "x", "--cfg.storage.root", str(root)
    )
    assert code == 1 and "no state for user" in err


def test_reset_needs_matching_confirmation(run, root, monkeypatch):
    monkeypatch.setattr("builtins.input", lambda _: "yes")
    code, _, _ = run("reset", "--user", "alice", "--state_root", str(root))
    assert code == 1 and (root / "alice").exists()
    code, _, _ = run("reset", "--user", "alice", "--state_root", str(root), "--yes", "true")
    assert code == 0 and not (root / "alice").exists()


def test_bad_arguments_exit_2(run):
    assert run("chat")[0] == 2
    assert run("doctor", "--cfg.train.learning_rate", "-1")[0] == 2


@pytest.mark.parametrize("path", sorted(ROOT.glob("configs/**/*.yaml")), ids=lambda p: p.stem)
def test_shipped_configs_load_from_file_flag(run, path):
    UnmindConfig.model_validate(yaml.safe_load(path.read_text()))
    code, out, _ = run("bench", "--cfg", str(path), "--print_config")
    assert code == 0 and "learning_rate" in out


def test_every_command_is_documented():
    docs = (ROOT / "docs" / "CLI.md").read_text()
    for fn in COMMANDS:
        assert fn.__doc__, fn.__name__
        assert f"unmind {fn.__name__}" in docs, f"{fn.__name__} missing from docs/CLI.md"
    for name in SLASH:
        assert f"`{name}" in docs, f"{name} missing from docs/CLI.md"


# ---------- REPL ----------


class _FakeRuntime:
    def __init__(self, root):
        self.root, self.calls = root, []
        self.cfg = UnmindConfig()

    async def flush(self, user):
        self.calls.append("flush")

    def pin_replay(self, user, **kw):
        self.calls.append(kw)
        return kw.get("seqs") or [7]


async def test_slash_commands_dispatch(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(console, "stderr", False)
    rt = _FakeRuntime(tmp_path)
    repl = Repl(rt, "u", 0.0)
    await repl.dispatch("/pin last 2")
    await repl.dispatch("/pin 3 4")
    assert rt.calls == ["flush", {"last_n": 2}, "flush", {"seqs": [3, 4]}]
    await repl.dispatch("/pin x")
    await repl.dispatch("/nope")
    out = capsys.readouterr().out
    assert "usage: /pin" in out and "unknown command /nope" in out
    with pytest.raises(QuitSession):
        await repl.dispatch("/quit")


# ---------- package ----------


def test_exports_resolve_and_match_type_stubs():
    for name in unmind.__all__:
        assert getattr(unmind, name) is not None
    source = (ROOT / "src/unmind/__init__.py").read_text().split("if TYPE_CHECKING:")[1]
    for name in unmind.__all__:
        assert name in source, f"{name} missing from the TYPE_CHECKING imports"
    with pytest.raises(AttributeError):
        _ = unmind.nope


def test_offline_commands_do_not_import_torch(root):
    done = subprocess.run(
        [sys.executable, "-X", "importtime", "-m", "unmind", "users", "--state_root", str(root)],
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stderr
    imported = {line.rpartition("|")[2].strip() for line in done.stderr.splitlines()}
    assert "unmind.storage" in imported and "torch" not in imported

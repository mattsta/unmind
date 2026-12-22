"""Atomic per-user state persistence.

Layout:
    <root>/<user_id>/
        adapter/                 peft-format LoRA weights
        replay.msgpack           bounded replay buffer
        turns.msgpack            full conversation history
        meta.json                counters, last loss, schema version
        optimizer_state.pt       AdamW momentum + variance (carries across sessions)
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import re
import shutil
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import cast

import msgspec

from .config import LoRAConfig, ReplayConfig
from .replay_policy import make_policy
from .state import ReplayBuffer, ReplayEntry, Role, Turn, TurnPair, UserState

log = logging.getLogger(__name__)

SCHEMA_VERSION = 1

# Schema migrations: {from_version: fn(meta_dict) -> meta_dict}. Each entry
# upgrades meta by exactly one version and must bump `schema_version`. Applied
# in ascending order on load when an on-disk record predates SCHEMA_VERSION.
# Empty until the first breaking change — but the validation it enables is
# live now: load refuses state written by a NEWER unmind.
MIGRATIONS: dict[int, Callable[[dict], dict]] = {}


def _quarantine(path: Path, reason: Exception) -> None:
    """Move a corrupt artifact aside so a healthy default can replace it.

    A single unreadable byte must not brick a whole user. The bad file
    is renamed to `<name>.corrupt.<n>` and the failure logged loudly; the
    caller then falls back to defaults for that one artifact.
    """
    n = 0
    target = path.with_name(f"{path.name}.corrupt.{n}")
    while target.exists():
        n += 1
        target = path.with_name(f"{path.name}.corrupt.{n}")
    with contextlib.suppress(OSError):
        path.rename(target)
    log.error(
        "corrupt state artifact %s (%s: %s) — quarantined at %s; using defaults.",
        path,
        type(reason).__name__,
        reason,
        target,
    )


def _migrate_meta(meta: dict) -> dict:
    """Validate + migrate a loaded meta.json's schema_version.

    Refuses state written by a newer unmind (forward-incompatible); routes
    older state through the MIGRATIONS registry. Missing schema_version is
    treated as the current version (all shipped writers stamp it).
    """
    ver = int(meta.get("schema_version", SCHEMA_VERSION))
    if ver > SCHEMA_VERSION:
        raise RuntimeError(
            f"state was written by a newer unmind (schema_version={ver} > "
            f"{SCHEMA_VERSION}). Upgrade unmind, or use a fresh --user."
        )
    while ver < SCHEMA_VERSION:
        migrate = MIGRATIONS.get(ver)
        if migrate is None:
            raise RuntimeError(
                f"no migration registered from schema_version {ver} to {SCHEMA_VERSION}"
            )
        meta = migrate(meta)
        new_ver = int(meta.get("schema_version", ver + 1))
        if new_ver <= ver:
            raise RuntimeError(f"migration from schema_version {ver} did not advance the version")
        ver = new_ver
    return meta


class _TurnRec(msgspec.Struct):
    role: str
    content: str
    complete: bool = True

    @classmethod
    def of(cls, turn: Turn) -> _TurnRec:
        return cls(role=turn.role, content=turn.content, complete=turn.complete)

    def to_turn(self) -> Turn:
        return Turn(role=cast(Role, self.role), content=self.content, complete=self.complete)


class _PairRec(msgspec.Struct):
    """Legacy on-disk replay record (weight, pinned and seq were added later).

    Decoding is backward-compatible: old files (just `user_turn`,
    `assistant_turn`) decode with default weight=1.0, pinned=False, seq=0.
    On load we re-assign `seq` densely from the array index so reservoir /
    importance policies have a sensible monotonic timeline post-restore.
    """

    user_turn: _TurnRec
    assistant_turn: _TurnRec
    weight: float = 1.0
    pinned: bool = False
    seq: int = 0


# Identifiers that become directory names (user ids, tier names, snapshot names).
# An allow-list, because these reach `shutil.rmtree`: "..", "", "a/b" and
# absolute paths must never escape the state root.
_NAME_RE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.@+=-]{0,127}")


def validate_name(name: str, kind: str = "user id") -> str:
    """Return `name` if it is safe as a single path component, else raise ValueError.

    Every path helper in this module goes through here, so no caller (CLI, API,
    or `reset_user`) can address files outside `<root>/<user>`.
    """
    if not isinstance(name, str) or not _NAME_RE.fullmatch(name):
        raise ValueError(
            f"invalid {kind} {name!r}: use 1-128 characters from letters, digits and "
            "_ . @ + = - (it may not start with a dot or contain path separators)."
        )
    return name


def user_dir(root: Path, user_id: str) -> Path:
    """Directory holding everything persisted for `user_id`."""
    return root / validate_name(user_id)


def list_users(root: Path) -> list[str]:
    """User ids with persisted state under `root`, sorted."""
    if not root.is_dir():
        return []
    return sorted(
        d.name
        for d in root.iterdir()
        if d.is_dir()
        and _NAME_RE.fullmatch(d.name)
        and any((d / marker).exists() for marker in ("meta.json", "adapter", "adapters"))
    )


def adapter_path(root: Path, user_id: str) -> Path:
    return user_dir(root, user_id) / "adapter"


def adapter_exists(root: Path, user_id: str) -> bool:
    return (adapter_path(root, user_id) / "adapter_config.json").exists()


def graduated_base_path(root: Path, user_id: str) -> Path:
    """Per-user graduated base — written by Runtime.graduate, loaded on subsequent
    `unmind chat --user X` invocations as `cfg.model.name`."""
    return user_dir(root, user_id) / "base"


def resolve_base_model(root: Path, user_id: str, default: str) -> str:
    """Base model `user_id` must be loaded on: their graduated base, else `default`."""
    if has_graduated_base(root, user_id):
        return str(graduated_base_path(root, user_id).resolve())
    return default


def has_graduated_base(root: Path, user_id: str) -> bool:
    return (graduated_base_path(root, user_id) / "config.json").exists()


def snapshot_dir(root: Path, user_id: str, name: str) -> Path:
    """Archival snapshot directory under the user — used to preserve the
    pre-graduation adapter so the lineage isn't lost."""
    return user_dir(root, user_id) / "snapshots" / validate_name(name, "snapshot name")


def tier_replay_path(root: Path, user_id: str, tier: str) -> Path:
    """Per-tier replay buffer file. Lives under
    `<user>/replays/<tier>.msgpack` to avoid colliding with the global
    `replay.msgpack` used by tiers without per-tier configs.
    """
    return user_dir(root, user_id) / "replays" / f"{validate_name(tier, 'tier name')}.msgpack"


def tier_replays_dir(root: Path, user_id: str) -> Path:
    return user_dir(root, user_id) / "replays"


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        Path(tmp).replace(path)
    except Exception:
        with contextlib.suppress(OSError):
            Path(tmp).unlink()
        raise


def save_state(root: Path, state: UserState) -> None:
    udir = user_dir(root, state.user_id)
    udir.mkdir(parents=True, exist_ok=True)

    turns_blob = msgspec.msgpack.encode([_TurnRec.of(t) for t in state.turns])
    _atomic_write(udir / "turns.msgpack", turns_blob)

    _atomic_write(udir / "replay.msgpack", _encode_replay_buffer(state.replay))

    # Per-tier replay buffers. Tiers without an override don't appear
    # in `state.tier_replays`, so they don't get a file here — they share
    # the global buffer above.
    for tier_name, buf in state.tier_replays.items():
        _atomic_write(tier_replay_path(root, state.user_id, tier_name), _encode_replay_buffer(buf))

    meta = {
        "schema_version": SCHEMA_VERSION,
        "user_id": state.user_id,
        "update_count": state.update_count,
        "last_loss": state.last_loss,
        "replay_size": state.replay.size,
    }
    _atomic_write(udir / "meta.json", json.dumps(meta, indent=2).encode())


def _encode_replay_buffer(buf: ReplayBuffer) -> bytes:
    """Serialise one replay buffer to msgpack. Used for both the global
    buffer and any per-tier buffer."""
    return msgspec.msgpack.encode(
        [
            _PairRec(
                user_turn=_TurnRec.of(e.pair.user_turn),
                assistant_turn=_TurnRec.of(e.pair.assistant_turn),
                weight=e.weight,
                pinned=e.pinned,
                seq=e.seq,
            )
            for e in buf.entries()
        ]
    )


def _decode_replay_buffer(buf: ReplayBuffer, blob: bytes) -> None:
    """Decode a saved buffer's pairs into `buf` via `restore_entries`. The
    `buf` must be freshly constructed with the live policy; this function
    only populates it. Caps to `buf.size` if the on-disk file is larger
    than the current configured size."""
    recs = msgspec.msgpack.decode(blob, type=list[_PairRec])
    loaded: list[ReplayEntry] = []
    for r in recs:
        pair = TurnPair(
            user_turn=r.user_turn.to_turn(),
            assistant_turn=r.assistant_turn.to_turn(),
        )
        loaded.append(ReplayEntry(pair=pair, weight=r.weight, pinned=r.pinned, seq=r.seq))
    if len(loaded) > buf.size:
        # Pin-aware cap: pinned entries are never-evict, so a shrunk
        # buffer_size must retain them FIRST, then fill the rest with the most
        # recent unpinned entries — preserving insertion order among the kept.
        pinned = [e for e in loaded if e.pinned]
        if len(pinned) >= buf.size:
            if len(pinned) > buf.size:
                log.warning(
                    "replay buffer_size=%d is smaller than the %d pinned entries on "
                    "disk; dropping the oldest pinned to fit.",
                    buf.size,
                    len(pinned),
                )
            loaded = pinned[-buf.size :]
        else:
            remaining = buf.size - len(pinned)
            recent_unpinned = [e for e in loaded if not e.pinned][-remaining:]
            keep = {id(e) for e in pinned} | {id(e) for e in recent_unpinned}
            loaded = [e for e in loaded if id(e) in keep]
    buf.restore_entries(loaded)


def _build_buffer(replay_cfg: ReplayConfig) -> ReplayBuffer:
    """Construct a ReplayBuffer honouring `cfg.replay.policy` + `seed`."""
    import random as _random

    policy = make_policy(
        replay_cfg.policy,
        importance_temperature=replay_cfg.importance_temperature,
    )
    rng = _random.Random(replay_cfg.seed) if replay_cfg.seed is not None else None
    return ReplayBuffer(replay_cfg.buffer_size, policy=policy, rng=rng)


def load_state(
    root: Path,
    user_id: str,
    replay_cfg: ReplayConfig,
    *,
    tier_replay_cfgs: dict[str, ReplayConfig] | None = None,
) -> UserState:
    """Load a user's persisted state.

    `tier_replay_cfgs`: optional `{tier_name: ReplayConfig}` mapping.
    For each entry, builds a per-tier buffer using that config and loads
    its persisted pairs from `<user>/replays/<tier>.msgpack` if present.
    Tiers without entries here share the global `replay` buffer.
    """
    udir = user_dir(root, user_id)
    tier_replay_cfgs = tier_replay_cfgs or {}

    if not udir.exists():
        return UserState(
            user_id=user_id,
            replay=_build_buffer(replay_cfg),
            tier_replays={name: _build_buffer(rc) for name, rc in tier_replay_cfgs.items()},
        )

    meta_path = udir / "meta.json"
    update_count = 0
    last_loss = None
    if meta_path.exists():
        try:
            meta = _migrate_meta(json.loads(meta_path.read_text()))
            # `replay_size` from meta is informational only — buffer size is
            # owned by the live config, not the on-disk record.
            update_count = int(meta.get("update_count", 0))
            last_loss = meta.get("last_loss")
        except (ValueError, OSError) as e:
            # A corrupt/truncated meta.json must not brick the user; a
            # version mismatch (RuntimeError) is intentionally NOT caught here.
            _quarantine(meta_path, e)

    turns: list[Turn] = []
    turns_path = udir / "turns.msgpack"
    if turns_path.exists():
        try:
            recs = msgspec.msgpack.decode(turns_path.read_bytes(), type=list[_TurnRec])
            turns = [r.to_turn() for r in recs]
        except (msgspec.DecodeError, msgspec.ValidationError, OSError) as e:
            _quarantine(turns_path, e)

    replay = _build_buffer(replay_cfg)
    replay_path = udir / "replay.msgpack"
    if replay_path.exists():
        try:
            _decode_replay_buffer(replay, replay_path.read_bytes())
        except (msgspec.DecodeError, msgspec.ValidationError, OSError) as e:
            _quarantine(replay_path, e)

    # Per-tier buffers. Each configured tier gets a fresh buffer +
    # its persisted pairs (if any). Tiers without on-disk files start
    # empty — that matches "no history yet for this tier".
    tier_replays: dict[str, ReplayBuffer] = {}
    for tier_name, rc in tier_replay_cfgs.items():
        buf = _build_buffer(rc)
        path = tier_replay_path(root, user_id, tier_name)
        if path.exists():
            try:
                _decode_replay_buffer(buf, path.read_bytes())
            except (msgspec.DecodeError, msgspec.ValidationError, OSError) as e:
                _quarantine(path, e)
        tier_replays[tier_name] = buf

    return UserState(
        user_id=user_id,
        turns=turns,
        replay=replay,
        tier_replays=tier_replays,
        update_count=update_count,
        last_loss=last_loss,
    )


def write_adapter_dir(target: Path, peft_model, *, adapter_name: str | None = None) -> None:
    """Write one adapter to `target` in peft format, crash-safely.

    peft writes files in place, so a crash mid-save would leave a truncated
    `adapter_model.safetensors` where the user's only copy used to be. We save
    into a sibling staging dir and rename each file into position, weights
    first and `adapter_config.json` (the file that marks an adapter as present)
    last. Other files already in `target` (e.g. optimizer state) are untouched.

    peft nests non-default adapters under `<dir>/<adapter_name>/`; that is
    flattened so readers always see the same single-adapter layout.
    """
    target.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{target.name}.", dir=target.parent))
    try:
        if adapter_name is None:
            peft_model.save_pretrained(str(staging))
        else:
            peft_model.save_pretrained(str(staging), selected_adapters=[adapter_name])
        nested = staging / adapter_name if adapter_name else None
        source = nested if nested is not None and nested.is_dir() else staging
        files = [f for f in source.iterdir() if f.is_file()]
        for f in sorted(files, key=lambda f: (f.name == "adapter_config.json", f.name)):
            f.replace(target / f.name)
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def save_adapter(root: Path, user_id: str, peft_model) -> None:
    write_adapter_dir(adapter_path(root, user_id), peft_model)


def load_adapter_weights(adapter_dir: Path) -> dict | None:
    """Read an adapter's tensors onto CPU, or None if the dir holds no weights.

    Prefers safetensors; `.bin` files are read with `weights_only=True` so a
    shared or downloaded adapter cannot execute code when it is loaded.
    """
    safe = adapter_dir / "adapter_model.safetensors"
    if safe.exists():
        from safetensors.torch import load_file

        return load_file(str(safe), device="cpu")
    legacy_bin = adapter_dir / "adapter_model.bin"
    if legacy_bin.exists():
        import torch

        return torch.load(legacy_bin, map_location="cpu", weights_only=True)
    return None


def validate_adapter_config_at(
    adapter_dir: Path,
    lora_cfg: LoRAConfig,
    *,
    expected_base_model: str | None = None,
    label: str | None = None,
) -> dict:
    """Path-based pre-flight check before splatting saved LoRA weights.

    Hard mismatches raise `RuntimeError` BEFORE the tensor copy — without this,
    a stale adapter (different `r`, modified `target_modules`, ...) produces
    an opaque torch shape error deep inside peft. Soft mismatches log a
    warning per the visibility principle.

    Hard (raise):  r, target_modules (set comparison), bias.
    Soft (warn):   lora_alpha, lora_dropout, base_model_name_or_path.

    `label` is used in log lines (defaults to the adapter dir path). Returns
    the parsed adapter_config.json. If the dir has no config.json, returns
    an empty dict — the load path treats that as "no adapter".
    """
    cfg_path = adapter_dir / "adapter_config.json"
    if not cfg_path.exists():
        return {}
    saved = json.loads(cfg_path.read_text())
    where = label or str(adapter_dir)

    hard: list[str] = []

    saved_r = saved.get("r")
    if saved_r is not None and saved_r != lora_cfg.r:
        hard.append(f"r: saved={saved_r} live={lora_cfg.r}")

    saved_targets = saved.get("target_modules")
    if saved_targets is not None and set(saved_targets) != set(lora_cfg.target_modules):
        hard.append(
            f"target_modules: saved={sorted(saved_targets)} live={sorted(lora_cfg.target_modules)}"
        )

    saved_bias = saved.get("bias")
    if saved_bias is not None and saved_bias != lora_cfg.bias:
        hard.append(f"bias: saved={saved_bias!r} live={lora_cfg.bias!r}")

    if hard:
        raise RuntimeError(
            "saved adapter is incompatible with the live LoRAConfig — "
            "tensor shapes won't match.\n  "
            + "\n  ".join(hard)
            + f"\nadapter dir: {adapter_dir}\n"
            + "fix: pass --user <fresh-name>, or run /reset in the chat REPL "
            + "to wipe and rebuild this user's adapter."
        )

    saved_alpha = saved.get("lora_alpha")
    if saved_alpha is not None and saved_alpha != lora_cfg.lora_alpha:
        log.warning(
            "lora_alpha drift on %s: saved=%s live=%s — effective scaling "
            "(alpha/r) changed; updates will mix two regimes.",
            where,
            saved_alpha,
            lora_cfg.lora_alpha,
        )

    saved_dropout = saved.get("lora_dropout")
    if saved_dropout is not None and saved_dropout != lora_cfg.lora_dropout:
        log.warning(
            "lora_dropout drift on %s: saved=%s live=%s — training regularization changed.",
            where,
            saved_dropout,
            lora_cfg.lora_dropout,
        )

    if expected_base_model is not None:
        saved_base = saved.get("base_model_name_or_path")
        if saved_base and saved_base != expected_base_model:
            log.warning(
                "base_model drift on %s: adapter was trained against %r, "
                "live base is %r — weight splat will run but the adapter may "
                "behave unexpectedly.",
                where,
                saved_base,
                expected_base_model,
            )

    return saved


def validate_adapter_config(
    root: Path,
    user_id: str,
    lora_cfg: LoRAConfig,
    *,
    expected_base_model: str | None = None,
) -> dict:
    """Pre-flight check on `<root>/<user>/adapter/`. Wraps `validate_adapter_config_at`."""
    return validate_adapter_config_at(
        adapter_path(root, user_id),
        lora_cfg,
        expected_base_model=expected_base_model,
        label=f"user {user_id}",
    )


def optimizer_state_path(root: Path, user_id: str) -> Path:
    return user_dir(root, user_id) / "optimizer_state.pt"


def optimizer_state_exists(root: Path, user_id: str) -> bool:
    return optimizer_state_path(root, user_id).exists()


def save_optimizer_state(root: Path, user_id: str, optimizer) -> None:
    """Persist the optimizer's state_dict atomically.

    Adam (and AdamW) carry per-parameter first/second moment estimates across
    steps. Without persistence those reset every time the user is unloaded —
    convergence trajectory becomes choppy across sessions. We torch.save the
    state_dict to a temp file and rename, matching the atomic-write pattern.
    """
    import io

    import torch

    udir = user_dir(root, user_id)
    udir.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    torch.save(optimizer.state_dict(), buf)
    _atomic_write(optimizer_state_path(root, user_id), buf.getvalue())


def load_optimizer_state(root: Path, user_id: str):
    """Return the saved optimizer state_dict, or None if no file exists.

    Restoration is the caller's responsibility (Runtime), because the new
    optimizer must already be constructed against the live trainable params
    before its state_dict can be loaded.
    """
    import torch

    path = optimizer_state_path(root, user_id)
    if not path.exists():
        return None
    return torch.load(path, map_location="cpu", weights_only=True)


def list_snapshots(root: Path, user_id: str) -> list[dict]:
    """Return descriptors for every snapshot saved for this user, newest first.

    Covers both layouts: single-tier (`adapter/`) and tier-aware
    (`adapters/<tier>/`). `layout` is "legacy" or "tier" (see
    `snapshot_layout`) and `tiers` names the tiers a tier-aware snapshot holds.
    """
    snap_root = user_dir(root, user_id) / "snapshots"
    if not snap_root.exists():
        return []
    out: list[dict] = []
    for d in snap_root.iterdir():
        if not d.is_dir() or not _NAME_RE.fullmatch(d.name):
            continue
        layout = snapshot_layout(root, user_id, d.name)
        if layout == "missing":
            continue
        tiered = layout == "tier"
        adapter_dir = (snapshot_tiers_root if tiered else snapshot_adapter_dir)(
            root, user_id, d.name
        )
        out.append(
            {
                "name": d.name,
                "path": str(d),
                "layout": layout,
                "tiers": snapshot_tiers_in(root, user_id, d.name) if tiered else [],
                "adapter_dir": str(adapter_dir),
                "adapter_size_bytes": _dir_size(adapter_dir),
                "modified_ts": d.stat().st_mtime,
            }
        )
    return sorted(out, key=lambda s: (s["modified_ts"], s["name"]), reverse=True)


def snapshot_adapter_dir(root: Path, user_id: str, name: str) -> Path:
    """Path of a specific snapshot's single-tier adapter dir.

    Used by `/graduate` (which is single-tier only) and as the fallback
    layout for snapshots that pre-date multi-tier mode.
    """
    return snapshot_dir(root, user_id, name) / "adapter"


def snapshot_tiers_root(root: Path, user_id: str, name: str) -> Path:
    """Parent dir of all per-tier adapter dirs in a tier-aware snapshot."""
    return snapshot_dir(root, user_id, name) / "adapters"


def snapshot_tier_adapter_dir(root: Path, user_id: str, name: str, tier: str) -> Path:
    """Path of one tier's adapter dir inside a tier-aware snapshot."""
    return snapshot_tiers_root(root, user_id, name) / validate_name(tier, "tier name")


def snapshot_layout(root: Path, user_id: str, name: str) -> str:
    """Detect snapshot layout — `tier`, `legacy`, or `missing`.

    A snapshot can be one of:
      - `tier`: has `<root>/<user>/snapshots/<name>/adapters/<tier>/...`
      - `legacy`: has `<root>/<user>/snapshots/<name>/adapter/` (single tier)
      - `missing`: neither — directory doesn't exist or is empty.
    """
    tiers_dir = snapshot_tiers_root(root, user_id, name)
    legacy_dir = snapshot_adapter_dir(root, user_id, name)
    if tiers_dir.exists() and any(
        (d / "adapter_config.json").exists() for d in tiers_dir.iterdir() if d.is_dir()
    ):
        return "tier"
    if (legacy_dir / "adapter_config.json").exists():
        return "legacy"
    return "missing"


def snapshot_tiers_in(root: Path, user_id: str, name: str) -> list[str]:
    """Return tier names persisted under a tier-aware snapshot, sorted."""
    tiers_dir = snapshot_tiers_root(root, user_id, name)
    if not tiers_dir.exists():
        return []
    return sorted(
        d.name for d in tiers_dir.iterdir() if d.is_dir() and (d / "adapter_config.json").exists()
    )


# ---------- multi-tier layout ----------
#
# Single-tier (legacy):
#     <root>/<user>/adapter/                  one adapter dir
#     <root>/<user>/optimizer_state.pt        one optimizer file
#
# Multi-tier (when cfg.lora.tiers is set):
#     <root>/<user>/adapters/<tier>/                   one dir per tier
#     <root>/<user>/adapters/<tier>/optimizer_state.pt
#
# `tier_*` helpers are additive and only used by the multi-tier code path.
# A user with legacy single-tier state continues to use the legacy layout
# until they're loaded under a multi-tier config; on first multi-tier load
# the legacy adapter is migrated to <tiers_root>/<primary_tier>/.


def tiers_root(root: Path, user_id: str) -> Path:
    """Parent dir of all per-tier adapter dirs for a user."""
    return user_dir(root, user_id) / "adapters"


def tier_adapter_path(root: Path, user_id: str, tier: str) -> Path:
    return tiers_root(root, user_id) / validate_name(tier, "tier name")


def tier_adapter_exists(root: Path, user_id: str, tier: str) -> bool:
    return (tier_adapter_path(root, user_id, tier) / "adapter_config.json").exists()


def tier_optimizer_state_path(root: Path, user_id: str, tier: str) -> Path:
    return tier_adapter_path(root, user_id, tier) / "optimizer_state.pt"


def tier_optimizer_state_exists(root: Path, user_id: str, tier: str) -> bool:
    return tier_optimizer_state_path(root, user_id, tier).exists()


def list_persisted_tiers(root: Path, user_id: str) -> list[str]:
    """Return names of every tier that has an `adapter_config.json` on disk."""
    troot = tiers_root(root, user_id)
    if not troot.exists():
        return []
    return sorted(
        d.name for d in troot.iterdir() if d.is_dir() and (d / "adapter_config.json").exists()
    )


def has_tier_layout(root: Path, user_id: str) -> bool:
    """True if the user already has a multi-tier `adapters/` dir on disk."""
    troot = tiers_root(root, user_id)
    return troot.exists() and troot.is_dir()


def _dir_size(path: Path) -> int:
    if not path.exists():
        return 0
    try:
        return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    except OSError:
        return 0


def summarize_on_disk(root: Path, user_id: str) -> dict:
    """Layout-aware on-disk adapter/optimizer summary.

    Works for BOTH single-tier (`adapter/`) and multi-tier (`adapters/<tier>/`)
    layouts, so the offline `unmind stats` view and the chat banner report a
    trained tiered user correctly instead of as pristine/0 B (they previously
    hardcoded the single-tier paths and never branched on the tier layout).

    Returns adapter/optimizer presence + summed sizes, per-tier breakdown when
    tiered, and graduated-base info. Counters/turns/replay come from
    `load_state` separately — this is the weights-on-disk view.
    """
    udir = user_dir(root, user_id)
    tiered = has_tier_layout(root, user_id)
    grad_present = has_graduated_base(root, user_id)
    grad_base = graduated_base_path(root, user_id)

    summary: dict = {
        "tiered": tiered,
        "graduated_base_present": grad_present,
        "graduated_base_path": str(grad_base.resolve()) if grad_present else None,
        "graduated_base_size_bytes": _dir_size(grad_base) if grad_present else 0,
        "data_root": str(udir.resolve()),
    }

    if tiered:
        tiers: dict[str, dict] = {}
        total_adapter = 0
        total_opt = 0
        for tier in list_persisted_tiers(root, user_id):
            adir = tier_adapter_path(root, user_id, tier)
            opt = tier_optimizer_state_path(root, user_id, tier)
            a_size = _dir_size(adir)
            o_size = opt.stat().st_size if opt.exists() else 0
            tiers[tier] = {
                "adapter_present": (adir / "adapter_config.json").exists(),
                "adapter_size_bytes": a_size,
                "optimizer_state_present": opt.exists(),
                "optimizer_state_bytes": o_size,
            }
            total_adapter += a_size
            total_opt += o_size
        summary["tiers"] = tiers
        summary["adapter_present"] = bool(tiers)
        summary["adapter_size_bytes"] = total_adapter
        summary["optimizer_state_present"] = total_opt > 0
        summary["optimizer_state_bytes"] = total_opt
    else:
        adapter_file = adapter_path(root, user_id) / "adapter_model.safetensors"
        opt = optimizer_state_path(root, user_id)
        summary["adapter_present"] = adapter_exists(root, user_id)
        summary["adapter_size_bytes"] = adapter_file.stat().st_size if adapter_file.exists() else 0
        summary["optimizer_state_present"] = opt.exists()
        summary["optimizer_state_bytes"] = opt.stat().st_size if opt.exists() else 0
    return summary


def has_legacy_single_tier(root: Path, user_id: str) -> bool:
    """True if a single-tier `adapter/` exists AND no `adapters/` dir exists yet.

    The migration path: when this is True and we're loading a multi-tier
    config, copy `adapter/` into `adapters/<primary_tier>/`.
    """
    return adapter_exists(root, user_id) and not has_tier_layout(root, user_id)


def save_tier_optimizer_state(root: Path, user_id: str, tier: str, optimizer) -> None:
    """Persist an optimizer state_dict under the tier's adapter dir, atomically."""
    import io

    import torch

    target = tier_adapter_path(root, user_id, tier)
    target.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    torch.save(optimizer.state_dict(), buf)
    _atomic_write(tier_optimizer_state_path(root, user_id, tier), buf.getvalue())


def load_tier_optimizer_state(root: Path, user_id: str, tier: str):
    """Return the saved optimizer state_dict for a tier, or None."""
    import torch

    path = tier_optimizer_state_path(root, user_id, tier)
    if not path.exists():
        return None
    return torch.load(path, map_location="cpu", weights_only=True)


def migrate_legacy_to_tier(root: Path, user_id: str, primary_tier: str) -> bool:
    """Copy legacy `<user>/adapter/` into `<user>/adapters/<primary_tier>/`.

    Idempotent: returns True if a migration happened, False otherwise (no
    legacy dir, or tier dir already exists). The legacy dir is RETAINED
    after migration so a fallback rollback is possible — it's harmless to
    keep around since multi-tier code reads from `adapters/`. Run a manual
    cleanup later if disk space matters.

    Also migrates the legacy `optimizer_state.pt` (one file per user) into
    the per-tier `adapters/<primary_tier>/optimizer_state.pt`.
    """
    if not has_legacy_single_tier(root, user_id):
        return False
    target = tier_adapter_path(root, user_id, primary_tier)
    if target.exists():
        return False  # someone already populated the tier dir
    target.mkdir(parents=True, exist_ok=True)
    legacy = adapter_path(root, user_id)
    for f in legacy.iterdir():
        if f.is_file():
            shutil.copy2(f, target / f.name)

    # Migrate optimizer state too if present (legacy lives one level up
    # from the adapter dir; new layout puts it inside the tier dir).
    legacy_opt = optimizer_state_path(root, user_id)
    if legacy_opt.exists():
        shutil.copy2(legacy_opt, tier_optimizer_state_path(root, user_id, primary_tier))
    return True

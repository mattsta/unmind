"""Adapter lifecycle: export, graduate, snapshot, rollback.

Free functions over a `Runtime`, like `consolidation.py` and `unlearn.py`.
`Runtime` exposes each as a method; user-facing documentation lives there.
"""

from __future__ import annotations

import datetime as _dt
import logging
import os
from pathlib import Path
from typing import TYPE_CHECKING

from . import storage

if TYPE_CHECKING:
    from .runtime import Runtime

log = logging.getLogger(__name__)


# ---------- export ----------


def export_merged(
    rt: Runtime,
    user_id: str,
    output_path: str | Path,
    *,
    tier: str | None = None,
    push_to_hub: str | None = None,
    hub_private: bool = True,
    hub_token: str | None = None,
) -> dict:
    state = rt.load_user(user_id)
    rt.save_active()  # the export must match what is on disk

    label = "single"
    active: list[str] | None = None
    if rt.stack is not None:
        label = tier or rt.cfg.lora.primary_tier
        if label != "all" and label not in rt.stack.attached_tiers:
            raise ValueError(f"tier {label!r} is not attached; attached: {rt.stack.attached_tiers}")
        active = rt.stack.attached_tiers if label == "all" else [label]

    # Created only once the arguments are known to be valid.
    output = Path(output_path).resolve()
    output.mkdir(parents=True, exist_ok=True)

    prior = rt.stack.active_for_inference if rt.stack is not None else None
    if active is not None:
        rt.stack.set_inference_active(active)
    rt.model.merge_adapter()
    try:
        # `base_model.model` is the unwrapped CausalLM; while merged, its
        # weights are base + (B @ A) * scaling.
        rt.model.base_model.model.save_pretrained(str(output))
        rt.tokenizer.save_pretrained(str(output))
    finally:
        rt.model.unmerge_adapter()
        if prior is not None:
            rt.stack.set_inference_active(prior)

    result: dict = {
        "user_id": user_id,
        "output_path": str(output),
        "merged_tier": label,
        "merged_from_update_count": state.update_count,
        "merged_from_last_loss": state.last_loss,
        "source_model": rt.cfg.model.name,
    }
    if push_to_hub is not None:
        # After the local save, so a failed upload never loses the export.
        result["pushed_to_hub"] = _push_to_hub(
            output, repo_id=push_to_hub, private=hub_private, token=hub_token
        )
    return result


def _push_to_hub(local_dir: Path, *, repo_id: str, private: bool, token: str | None) -> dict:
    """Upload an exported model. Token: argument, then `HF_TOKEN`, then cached login."""
    from huggingface_hub import HfApi, create_repo

    token = token or os.environ.get("HF_TOKEN")
    log.info("creating/verifying HF Hub repo %r (private=%s)", repo_id, private)
    create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True, token=token)
    commit = HfApi(token=token).upload_folder(
        folder_path=str(local_dir),
        repo_id=repo_id,
        repo_type="model",
        commit_message=f"unmind: merged adapter ({local_dir.name})",
    )
    url = getattr(commit, "commit_url", f"https://huggingface.co/{repo_id}")
    return {"repo_id": repo_id, "private": private, "commit_url": url}


# ---------- graduate ----------


def graduate(rt: Runtime, user_id: str, *, mode: str = "collapse", tier: str | None = None) -> dict:
    if mode not in ("collapse", "single"):
        raise ValueError(f"mode must be 'collapse' or 'single', got {mode!r}")
    if mode == "single" and tier is None:
        raise ValueError("mode='single' requires a tier name")
    if rt.stack is None:
        mode, tier = "collapse", None  # one adapter: both modes are the same operation
    elif mode == "single" and tier not in rt.stack.attached_tiers:
        raise ValueError(f"tier {tier!r} not attached; attached: {rt.stack.attached_tiers}")

    state = rt.load_user(user_id)
    before = {
        "merged_from_update_count": state.update_count,
        "merged_from_last_loss": state.last_loss,
    }

    # 1. Snapshot every adapter; merge_and_unload destroys them.
    stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    snap_name = f"pre_graduate_{stamp}"
    snap_path = snapshot(rt, user_id, snap_name)["snapshot_path"]

    # 2. Merge the selected adapters into the base and save it.
    merged_tiers: list[str] = []
    if rt.stack is not None:
        merged_tiers = [tier] if mode == "single" else rt.stack.attached_tiers
        rt.stack.set_inference_active(merged_tiers)
    merged = rt.model.merge_and_unload()

    base_dir = storage.graduated_base_path(rt.root, user_id)
    if base_dir.exists():
        base_dir.rename(base_dir.parent / f"base_archived_{stamp}")
    base_dir.mkdir(parents=True)
    merged.save_pretrained(str(base_dir))
    rt.tokenizer.save_pretrained(str(base_dir))

    # 3. Attach fresh adapters on the merged base (via the backend, so an
    #    unsloth model is not downgraded to plain peft).
    rt.attach_fresh_adapters(merged)
    rt.committed_user = user_id

    # 4. Bring back the tiers that were not merged.
    preserved: list[str] = []
    if mode == "single":
        for name in rt.stack.attached_tiers:
            snap_tier = storage.snapshot_tier_adapter_dir(rt.root, user_id, snap_name, name)
            if name != tier and (snap_tier / "adapter_config.json").exists():
                rt.stack.load_tier(name, snap_tier)
                preserved.append(name)
        if preserved:
            log.warning(
                "graduate(mode='single', tier=%s): preserved tiers %s were learned against "
                "the pre-merge base and now compose with a different one. Consolidate or "
                "re-train them if outputs drift.",
                tier,
                preserved,
            )

    # 5. Replay and counters described training against the old base.
    for buf in (state.replay, *state.tier_replays.values()):
        buf.clear()
    state.update_count = 0
    state.last_loss = None
    rt.reset_optimizers()
    rt.save_active()

    return {
        "user_id": user_id,
        "mode": mode,
        "graduated_tier": tier,
        "graduated_tiers": merged_tiers,
        "preserved_tiers": preserved,
        "graduated_at": stamp,
        "graduated_base_path": str(base_dir.resolve()),
        "snapshot_path": snap_path,
        **before,
    }


# ---------- snapshot / rollback ----------


def snapshot(rt: Runtime, user_id: str, snapshot_name: str) -> dict:
    snap_root = storage.snapshot_dir(rt.root, user_id, snapshot_name)  # validates the name
    if snap_root.exists():
        raise FileExistsError(
            f"snapshot {snapshot_name!r} already exists for user {user_id!r}; choose another name."
        )
    rt.load_user(user_id)
    rt.save_active()  # capture the latest weights, not the last save

    saved: list[str] = []
    if rt.stack is not None:
        for tier in rt.stack.attached_tiers:
            rt.stack.save_tier(
                tier, storage.snapshot_tier_adapter_dir(rt.root, user_id, snapshot_name, tier)
            )
            saved.append(tier)
    else:
        storage.write_adapter_dir(
            storage.snapshot_adapter_dir(rt.root, user_id, snapshot_name), rt.model
        )
    return {
        "user_id": user_id,
        "snapshot_name": snapshot_name,
        "snapshot_path": str(snap_root.resolve()),
        "layout": "tier" if saved else "legacy",
        "saved_tiers": saved,
    }


def rollback(rt: Runtime, user_id: str, snapshot_name: str, *, tier: str | None = None) -> dict:
    layout = storage.snapshot_layout(rt.root, user_id, snapshot_name)
    if layout == "missing":
        raise FileNotFoundError(f"snapshot {snapshot_name!r} not found for user {user_id!r}")

    if rt.stack is None:
        if layout == "tier":
            raise NotImplementedError(
                "snapshot was saved in tiered mode; cannot restore into a "
                "single-tier runtime. Re-run with cfg.lora.tiers set."
            )
        tier = None
    else:
        tier = tier or rt.cfg.lora.primary_tier
        if tier not in rt.stack.attached_tiers:
            raise ValueError(f"tier {tier!r} not attached; attached: {rt.stack.attached_tiers}")

    if layout == "tier":
        source = storage.snapshot_tier_adapter_dir(rt.root, user_id, snapshot_name, tier)
        if not (source / "adapter_config.json").exists():
            raise FileNotFoundError(
                f"snapshot {snapshot_name!r} has no tier {tier!r}. available tiers: "
                f"{storage.snapshot_tiers_in(rt.root, user_id, snapshot_name)}"
            )
    else:
        source = storage.snapshot_adapter_dir(rt.root, user_id, snapshot_name)

    storage.validate_adapter_config_at(
        source,
        rt.lora_config_for(tier),
        expected_base_model=rt.cfg.model.name,
        label=f"user {user_id} snapshot {snapshot_name}" + (f" tier {tier}" if tier else ""),
    )
    rt.load_user(user_id)
    rt.load_adapter_from(source, tier=tier)
    # The old Adam moments describe the weights we just replaced.
    rt.reset_optimizers(tier)
    rt.save_active()
    return {
        "user_id": user_id,
        "snapshot_name": snapshot_name,
        "rolled_back_from": str(source.resolve()),
        "tier": tier,
        "layout": layout,
        "snapshot_count": len(storage.list_snapshots(rt.root, user_id)),
    }

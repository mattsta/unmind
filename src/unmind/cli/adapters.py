"""Commands that load the model and operate on one user's adapter."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Literal

from unmind import storage
from unmind.cli.session import expected_errors, open_runtime, require_user
from unmind.config import UnmindConfig
from unmind.console import console, emit_json, fail, humans_to_stderr


def chat(*, user: str, cfg: UnmindConfig = UnmindConfig()) -> None:
    """Chat interactively; the adapter trains as you go.

    Args:
        user: whose adapter and history to use (created on first use).
        cfg: configuration. Set fields with --cfg.<path> VALUE or a file with --cfg FILE.
    """
    import asyncio

    from unmind.cli.render import info_panel, print_history
    from unmind.cli.repl import Repl

    with open_runtime(cfg, user, must_exist=False) as (rt, model_load_ms):
        t0 = time.perf_counter()
        state = rt.load_user(user)
        console.print(
            info_panel(
                rt,
                user,
                model_load_ms=model_load_ms,
                user_load_ms=(time.perf_counter() - t0) * 1000,
                state=state,
            )
        )
        print_history(state)
        asyncio.run(Repl(rt, user, model_load_ms).run())


def snapshot(
    *, user: str, name: str, json_out: bool = False, cfg: UnmindConfig = UnmindConfig()
) -> None:
    """Save a named copy of a user's current adapter(s).

    Args:
        user: whose adapter to save.
        name: snapshot name. Existing names are refused, never overwritten.
        json_out: print the result as JSON on stdout.
        cfg: configuration.
    """
    with open_runtime(cfg, user, json_out=json_out) as (rt, _), expected_errors("snapshot"):
        summary = rt.snapshot(user, name)
        console.print(f"[green]· saved[/green] {summary['snapshot_path']}")
        if json_out:
            emit_json(summary)


def rollback(
    *,
    user: str,
    snapshot: str | None = None,
    tier: str | None = None,
    json_out: bool = False,
    cfg: UnmindConfig = UnmindConfig(),
) -> None:
    """Restore an adapter from a snapshot, or list snapshots.

    Args:
        user: whose adapter to restore.
        snapshot: snapshot to restore. Omit to list them (no model load).
        tier: multi-tier only: tier to restore (default: the primary tier).
        json_out: print the result as JSON on stdout.
        cfg: configuration.
    """
    from unmind.cli.render import print_snapshots

    if snapshot is None:
        if json_out:
            humans_to_stderr()
        root = Path(cfg.storage.root)
        require_user(root, user)
        snaps = storage.list_snapshots(root, user)
        if json_out:
            emit_json(snaps)
        elif snaps:
            print_snapshots(user, snaps)
        else:
            console.print(f"no snapshots for {user}")
        return
    with open_runtime(cfg, user, json_out=json_out) as (rt, _), expected_errors("rollback"):
        summary = rt.rollback(user, snapshot, tier=tier)
        console.print(f"[green]· restored[/green] {summary['rolled_back_from']}")
        if json_out:
            emit_json(summary)


def merge(
    *,
    user: str,
    output: str,
    tier: str | None = None,
    push_to_hub: str | None = None,
    hub_private: bool = True,
    json_out: bool = False,
    cfg: UnmindConfig = UnmindConfig(),
) -> None:
    """Export a standalone model with the user's adapter merged in.

    Leaves the user's state unchanged. The result loads in any Hugging Face tool.

    Args:
        user: whose adapter to merge.
        output: directory to write.
        tier: multi-tier only: a tier name, or `all` for every tier summed
            (default: the primary tier).
        push_to_hub: also upload to this <owner>/<repo>. Merged weights can
            reproduce what the user said, so think before publishing.
        hub_private: create the Hub repo as private.
        json_out: print the result as JSON on stdout.
        cfg: configuration.
    """
    with open_runtime(cfg, user, json_out=json_out) as (rt, _), expected_errors("merge"):
        summary = rt.export_merged(
            user, output, tier=tier, push_to_hub=push_to_hub, hub_private=hub_private
        )
        console.print(f"[green]· merged model written[/green] {summary['output_path']}")
        if "pushed_to_hub" in summary:
            console.print(f"[green]· uploaded[/green] {summary['pushed_to_hub']['commit_url']}")
        if json_out:
            emit_json(summary)


def graduate(
    *,
    user: str,
    mode: Literal["collapse", "single"] = "collapse",
    tier: str | None = None,
    json_out: bool = False,
    cfg: UnmindConfig = UnmindConfig(),
) -> None:
    """Merge the adapter into a private base model and start a fresh adapter.

    The old adapter is snapshotted first. Later commands for this user pick up
    the new base automatically.

    Args:
        user: whose adapter to merge.
        mode: `collapse` merges everything; `single` merges only --tier.
        tier: required with `single`.
        json_out: print the result as JSON on stdout.
        cfg: configuration.
    """
    with open_runtime(cfg, user, json_out=json_out) as (rt, _), expected_errors("graduate"):
        with console.status("graduating…"):
            summary = rt.graduate(user, mode=mode, tier=tier)
        console.print(f"[green]· new base[/green] {summary['graduated_base_path']}")
        console.print(f"[dim]· previous adapter: {summary['snapshot_path']}[/dim]")
        if json_out:
            emit_json(summary)


def consolidate(
    *,
    user: str,
    src_tier: str,
    dst_tier: str,
    n_samples: int = 8,
    max_new_tokens: int = 128,
    confidence_threshold: float | None = None,
    json_out: bool = False,
    cfg: UnmindConfig = UnmindConfig(),
) -> None:
    """Distil one adapter tier into another (multi-tier only).

    Args:
        user: whose tiers to use.
        src_tier: teacher tier; unchanged.
        dst_tier: tier trained to imitate it.
        n_samples: replay prompts to use.
        max_new_tokens: length cap per teacher response.
        confidence_threshold: drop teacher responses above this mean surprise
            (nats/token).
        json_out: print the result, including teacher responses, as JSON.
        cfg: configuration; must define cfg.lora.tiers.
    """
    if not cfg.lora.tiers:
        fail("consolidate needs a multi-tier configuration", hint="set lora.tiers in --cfg FILE")
    with open_runtime(cfg, user, json_out=json_out) as (rt, _), expected_errors("consolidate"):
        with console.status(f"distilling {src_tier} → {dst_tier}…"):
            s = rt.consolidate(
                user,
                src_tier=src_tier,
                dst_tier=dst_tier,
                n_samples=n_samples,
                max_new_tokens=max_new_tokens,
                confidence_threshold=confidence_threshold,
            )
        if s["n_samples"]:
            console.print(
                f"[green]· consolidated[/green] {s['n_samples']} samples "
                f"({s['samples_filtered']} filtered), final loss {s['final_loss']:.4f}"
            )
        else:
            console.print(
                f"[yellow]· nothing trained[/yellow]: {s['samples_filtered']} samples filtered, "
                "none left (or the replay buffer is empty)"
            )
        if json_out:
            emit_json(s)


def unlearn(
    *,
    user: str,
    user_message: str,
    assistant_message: str,
    tier: str | None = None,
    n_ascent_steps: int = 4,
    n_rehearsal_steps: int = 4,
    force: bool = False,
    json_out: bool = False,
    cfg: UnmindConfig = UnmindConfig(),
) -> None:
    """Train the adapter away from one exchange (gradient ascent).

    Reduces the adapter's tendency to reproduce the exchange and removes it from
    replay. This is NOT verified deletion, and the conversation text stays on
    disk. To guarantee removal, use `unmind reset`.

    Args:
        user: whose adapter to change.
        user_message: exact text of the user turn.
        assistant_message: exact text of the reply.
        tier: multi-tier only: tier to change (default: the primary tier).
        n_ascent_steps: steps away from the exchange.
        n_rehearsal_steps: steps on remaining replay, to protect other content.
        force: proceed even if the exchange is not found anywhere.
        json_out: print the result as JSON on stdout.
        cfg: configuration.
    """
    with open_runtime(cfg, user, json_out=json_out) as (rt, _), expected_errors("unlearn"):
        s = rt.unlearn(
            user,
            user_message=user_message,
            assistant_message=assistant_message,
            target_tier=tier,
            n_ascent_steps=n_ascent_steps,
            n_rehearsal_steps=n_rehearsal_steps,
            force=force,
        )
        if json_out:
            emit_json(s)
        if not s["found"] and not s["ascent_steps_taken"]:
            fail(
                "that exchange is not in the history or replay; nothing was changed",
                hint="both messages must match exactly; --force true trains on it anyway",
            )
        if s["ascent_steps_taken"]:
            console.print(
                f"[green]· unlearned[/green] target loss {s['target_loss_before']:.3f} → "
                f"{s['target_loss_after']:.3f}"
            )
        console.print(f"[dim]· {s['replay_entries_removed']} replay entries removed[/dim]")

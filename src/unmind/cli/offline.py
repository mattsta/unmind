"""Commands that read or change files on disk without loading a model."""

from __future__ import annotations

import shutil
from pathlib import Path

from rich.table import Table

from unmind import storage
from unmind.cli.render import fmt_count, fmt_size
from unmind.cli.session import expected_errors, require_user
from unmind.config import ReplayConfig
from unmind.console import console, emit_json, fail, humans_to_stderr

STATE_ROOT = "./.unmind_state"


def users(*, state_root: str = STATE_ROOT, json_out: bool = False) -> None:
    """List users with saved state.

    Args:
        state_root: directory holding per-user state.
        json_out: print JSON on stdout.
    """
    root = Path(state_root)
    rows = [_user_info(root, u) for u in storage.list_users(root)]
    if json_out:
        emit_json(rows)
        return
    if not rows:
        console.print(f"no users under {root}")
        return
    table = Table()
    for col in ("user", "turns", "updates", "last loss", "adapter", "tiers", "graduated"):
        table.add_column(col, justify="left" if col in ("user", "tiers") else "right")
    for r in rows:
        table.add_row(
            r["user_id"],
            str(r["turns"]),
            str(r["update_count"]),
            f"{r['last_loss']:.4f}" if r["last_loss"] is not None else "-",
            fmt_size(r["adapter_size_bytes"]),
            ", ".join(r.get("tiers", {})) or "-",
            "yes" if r["graduated_base_present"] else "-",
        )
    console.print(table)


def stats(*, user: str, state_root: str = STATE_ROOT) -> None:
    """Print one user's saved counters and file sizes as JSON.

    Args:
        user: user to report on.
        state_root: directory holding per-user state.
    """
    root = Path(state_root)
    require_user(root, user)
    emit_json(_user_info(root, user))


def _user_info(root: Path, user: str) -> dict:
    state = storage.load_state(root, user, ReplayConfig())
    return {
        "user_id": user,
        "turns": len(state.turns),
        "replay_size": len(state.replay),
        "update_count": state.update_count,
        "last_loss": state.last_loss,
        **storage.summarize_on_disk(root, user),
    }


def reset(*, user: str, yes: bool = False, state_root: str = STATE_ROOT) -> None:
    """Permanently delete everything stored for a user.

    Removes the conversation, replay, adapters, snapshots and any graduated base.
    Models already exported with `merge` or uploaded are not affected.

    Args:
        user: user to delete.
        yes: skip the confirmation prompt (for scripts).
        state_root: directory holding per-user state.
    """
    root = Path(state_root)
    require_user(root, user)
    path = storage.user_dir(root, user)
    if not yes:
        info = _user_info(root, user)
        console.print(
            f"[red]Permanently delete {path.resolve()}[/red] "
            f"({info['turns']} turns, {info['update_count']} updates)?"
        )
        try:
            answer = input("type the user id to confirm: ")
        except EOFError:
            answer = ""
        if answer.strip() != user:
            fail("not confirmed; nothing was deleted", hint="use --yes true in scripts")
    shutil.rmtree(path)
    console.print(f"[green]· deleted[/green] {path}")


def _render_inspect_summary(summary: dict, top_layers: int, top_singular: int) -> None:
    """Render a single-adapter summary as a Rich panel + table."""
    console.print(
        f"  [dim]·[/dim] [dim]({summary['total_tensors']} tensors, "
        f"{fmt_count(summary['total_params'])} params)[/dim]"
    )
    cfg = summary["saved_config"]
    console.print(
        f"  [dim]·[/dim] saved config: r=[bold]{cfg['r']}[/bold] · "
        f"alpha={cfg['lora_alpha']} · dropout={cfg['lora_dropout']} · "
        f"bias={cfg['bias']!r}"
    )
    console.print(
        f"  [dim]·[/dim] total Frobenius norm across all params: "
        f"[bold]{summary['frobenius_total']:.4f}[/bold]"
    )

    table = Table(title=f"top {top_layers} layers by Frobenius norm", expand=False)
    table.add_column("layer key", overflow="fold")
    table.add_column("shape", justify="right")
    table.add_column("Frob", justify="right")
    table.add_column("mean|.|", justify="right")
    table.add_column("max|.|", justify="right")
    table.add_column(f"top {top_singular} singular", justify="right")
    for r in summary["top_layers"]:
        sing = r.get("singular_top")
        sing_s = ", ".join(f"{v:.3f}" for v in sing) if sing else "-"
        table.add_row(
            r["key"],
            "x".join(str(x) for x in r["shape"]),
            f"{r['frobenius']:.4f}",
            f"{r['mean_abs']:.4f}",
            f"{r['max_abs']:.4f}",
            sing_s,
        )
    console.print(table)


def inspect(
    *,
    user: str,
    state_root: str = STATE_ROOT,
    tier: str | None = None,
    top_layers: int = 8,
    top_singular: int = 4,
    json_out: bool = False,
) -> None:
    """Inspect a user's saved LoRA adapter(s) without loading the base model.

    Computes per-tensor statistics (Frobenius norm, mean-abs, leading singular
    values, effective rank). No model load — fast triage tool to answer "did
    this adapter actually learn anything, and where is most of the learning
    concentrated?"

    Layout-aware:
      - Single-tier user → reads `<state_root>/<user>/adapter/`.
      - Multi-tier user, no `--tier` → lists tiers + summary per tier.
      - Multi-tier user, `--tier <name>` → reads
        `<state_root>/<user>/adapters/<name>/`.

    Args:
        user: per-user state key.
        state_root: root directory holding per-user state.
        tier: in multi-tier mode, name of one tier to inspect; without it,
            all tiers are summarized briefly.
        top_layers: how many highest-norm layers to print.
        top_singular: how many leading singular values to print per top layer.
        json_out: emit JSON instead of a Rich table.
    """
    from unmind.adapter_inspect import summarize_adapter_dir

    if json_out:
        humans_to_stderr()
    root = Path(state_root)

    # Decide which path(s) to inspect.
    is_tiered = storage.has_tier_layout(root, user)
    if is_tiered and tier is None:
        # Show the tier roster + a brief summary per tier; no deep dive.
        _inspect_tier_roster(root, user, top_layers, top_singular, json_out)
        return

    if is_tiered:
        adir = storage.tier_adapter_path(root, user, tier)  # type: ignore[arg-type]
        if not (adir / "adapter_config.json").exists():
            fail(
                f"no tier {tier!r} saved for user {user}",
                hint=f"saved tiers: {storage.list_persisted_tiers(root, user)}",
            )
        label = f"user=[cyan]{user}[/cyan] tier=[cyan]{tier}[/cyan]"
    else:
        if not storage.adapter_exists(root, user):
            fail(f"no adapter saved for user {user} under {root}")
        adir = storage.adapter_path(root, user)
        label = f"user=[cyan]{user}[/cyan]"

    summary = summarize_adapter_dir(adir, top_layers=top_layers, top_singular=top_singular)
    summary["user_id"] = user
    if is_tiered:
        summary["tier"] = tier

    if json_out:
        emit_json(summary)
        return

    console.print(f"[bold]adapter inspect[/bold] · {label}")
    _render_inspect_summary(summary, top_layers=top_layers, top_singular=top_singular)


def _inspect_tier_roster(
    root: Path,
    user: str,
    top_layers: int,
    top_singular: int,
    json_out: bool,
) -> None:
    """Print one row per tier: name, params, Frobenius norm, file size."""
    from unmind.adapter_inspect import summarize_adapter_dir

    tier_names = storage.list_persisted_tiers(root, user)
    if not tier_names:
        console.print(
            f"[yellow]· no tiers saved for user [bold]{user}[/bold][/yellow]  "
            f"[dim](look in {storage.tiers_root(root, user)})[/dim]"
        )
        return

    rows: list[dict] = []
    for name in tier_names:
        adir = storage.tier_adapter_path(root, user, name)
        try:
            s = summarize_adapter_dir(adir, top_layers=0, top_singular=top_singular)
        except FileNotFoundError:
            continue
        bytes_on_disk = sum(f.stat().st_size for f in adir.iterdir() if f.is_file())
        rows.append(
            {
                "tier": name,
                "r": s["saved_config"].get("r"),
                "lora_alpha": s["saved_config"].get("lora_alpha"),
                "total_params": s["total_params"],
                "frobenius_total": s["frobenius_total"],
                "bytes_on_disk": bytes_on_disk,
            }
        )

    if json_out:
        emit_json({"user_id": user, "tiers": rows})
        return

    console.print(
        f"[bold]adapter inspect[/bold] · user=[cyan]{user}[/cyan] "
        f"[dim](multi-tier; pass --tier <name> for per-tier deep dive)[/dim]"
    )
    table = Table(title="tier roster", expand=False)
    table.add_column("tier")
    table.add_column("r", justify="right")
    table.add_column("alpha", justify="right")
    table.add_column("params", justify="right")
    table.add_column("Frob", justify="right")
    table.add_column("on disk", justify="right")
    for r in rows:
        table.add_row(
            r["tier"],
            str(r["r"]) if r["r"] is not None else "-",
            str(r["lora_alpha"]) if r["lora_alpha"] is not None else "-",
            fmt_count(r["total_params"]),
            f"{r['frobenius_total']:.4f}",
            fmt_size(r["bytes_on_disk"]),
        )
    console.print(table)
    console.print(
        f"[dim]· {top_layers} highest-norm layers per tier shown when "
        f"--tier <name> is specified[/dim]"
    )


def diff(
    *,
    user_a: str,
    user_b: str,
    state_root: str = STATE_ROOT,
    tier: str | None = None,
    top_layers: int = 8,
    json_out: bool = False,
) -> None:
    """Compare two users' adapters tensor-by-tensor.

    Per-layer cosine similarity + Frobenius norm of (A - B). No model load
    — works directly off the on-disk safetensors. Useful for asking "are
    these two users drifting in similar directions?" before deciding on
    federated TTT or shared adapter merging.

    Layout-aware:
      - Both users in single-tier mode: compares
        `<root>/<user_a>/adapter/` vs `<root>/<user_b>/adapter/`.
      - Both users in multi-tier mode: requires `--tier <name>`. Compares
        `<root>/<user_a>/adapters/<tier>/` vs `<root>/<user_b>/adapters/<tier>/`.
      - Mixed (one tiered, one not) raises with a clear message; this is
        an error in the call rather than something we silently paper over.

    Args:
        user_a, user_b: per-user state keys.
        state_root: root directory holding per-user state.
        tier: in multi-tier mode, name of the tier to compare. Required
            when either user has a tiered layout.
        top_layers: how many most-divergent layers to print.
        json_out: emit JSON instead of a Rich table.
    """
    from unmind.adapter_inspect import diff_adapter_dirs

    if json_out:
        humans_to_stderr()
    root = Path(state_root)

    a_tiered = storage.has_tier_layout(root, user_a)
    b_tiered = storage.has_tier_layout(root, user_b)

    if a_tiered != b_tiered:
        fail("one user is multi-tier and the other is not; their adapters cannot be compared")

    if a_tiered and b_tiered:
        if tier is None:
            fail("--tier is required for multi-tier users")
        a_dir = storage.tier_adapter_path(root, user_a, tier)
        b_dir = storage.tier_adapter_path(root, user_b, tier)
        label = f"user_a=[cyan]{user_a}[/cyan]/{tier}  vs  user_b=[cyan]{user_b}[/cyan]/{tier}"
    else:
        if not (storage.adapter_exists(root, user_a) and storage.adapter_exists(root, user_b)):
            missing = [u for u in (user_a, user_b) if not storage.adapter_exists(root, u)]
            fail(f"no adapter saved for {missing} under {root}")
        a_dir = storage.adapter_path(root, user_a)
        b_dir = storage.adapter_path(root, user_b)
        label = f"user_a=[cyan]{user_a}[/cyan]  vs  user_b=[cyan]{user_b}[/cyan]"

    with expected_errors("diff"):
        result = diff_adapter_dirs(a_dir, b_dir, top_layers=top_layers)

    result["user_a"] = user_a
    result["user_b"] = user_b
    if tier is not None:
        result["tier"] = tier

    if json_out:
        emit_json(result)
        return

    console.print(f"[bold]adapter diff[/bold] · {label}")
    console.print(
        f"  [dim]frob A:[/dim] {result['total_frob_a']:.4f}  "
        f"[dim]frob B:[/dim] {result['total_frob_b']:.4f}  "
        f"[dim]||A-B||:[/dim] {result['total_frob_diff']:.4f}  "
        f"[dim]ratio:[/dim] {result['ratio_diff_to_a']:.3f}  "
        f"[dim]mean cos:[/dim] "
        f"{result['mean_cos_sim'] if result['mean_cos_sim'] is not None else 'n/a'}"
    )
    if result["a_only_keys"]:
        console.print(f"[yellow]· keys only in A:[/yellow] {result['a_only_keys']}")
    if result["b_only_keys"]:
        console.print(f"[yellow]· keys only in B:[/yellow] {result['b_only_keys']}")

    table = Table(title=f"top {top_layers} most-divergent layers")
    table.add_column("layer")
    table.add_column("shape")
    table.add_column("||A-B||", justify="right")
    table.add_column("||A||", justify="right")
    table.add_column("||B||", justify="right")
    table.add_column("cos_sim", justify="right")
    for row in result["top_layers"]:
        if row.get("shape_mismatch"):
            table.add_row(
                row["key"],
                f"a={row['shape_a']} b={row['shape_b']}",
                "[red]shape mismatch[/red]",
                "—",
                "—",
                "—",
            )
            continue
        cos = row.get("cos_sim")
        cos_str = f"{cos:+.4f}" if cos is not None else "n/a"
        table.add_row(
            row["key"],
            str(row["shape"]),
            f"{row['frob_diff']:.4f}",
            f"{row['frob_a']:.4f}",
            f"{row['frob_b']:.4f}",
            cos_str,
        )
    console.print(table)


def compress(
    *,
    user: str,
    rank: int,
    state_root: str = STATE_ROOT,
    tier: str | None = None,
    output: str | None = None,
    json_out: bool = False,
) -> None:
    """SVD-truncate a saved LoRA adapter to a smaller uniform rank.

    Loads the user's adapter state dict, runs per-layer rank-`rank`
    truncation (thin SVD of `B @ A`), and writes a new adapter directory.
    No model load required — operates directly on the on-disk safetensors.

    Use case: a tier configured with high `r` (e.g. 64) often only ends
    up with 4-8 effective directions of drift after training. Compressing
    on save shrinks adapter file size + speeds future inference without
    measurably hurting the represented function.

    Layout-aware:
      - Single-tier user → reads `<state_root>/<user>/adapter/`.
      - Multi-tier user, `--tier <name>` → reads
        `<state_root>/<user>/adapters/<name>/`.
      - Multi-tier without `--tier` → error (must specify which tier).

    Args:
        user: per-user state key.
        rank: target rank (must be positive). If `rank >= existing rank`,
            layers pass through unchanged.
        state_root: root holding per-user state.
        tier: in multi-tier mode, name of one tier to compress.
        output: where to write the compressed adapter. Defaults to
            `<state_root>/<user>/adapter_compressed/` (or per-tier for
            multi-tier mode). Always a fresh dir — never overwrites
            the source.
        json_out: emit the per-layer info dict as JSON.
    """
    from unmind.adapter_compress import compress_adapter_dir

    if json_out:
        humans_to_stderr()
    root = Path(state_root)

    is_tiered = storage.has_tier_layout(root, user)
    if is_tiered:
        if tier is None:
            fail("--tier is required for multi-tier users")
        src_dir = storage.tier_adapter_path(root, user, tier)
        default_dst = storage.user_dir(root, user) / "adapters_compressed" / tier
    else:
        if not storage.adapter_exists(root, user):
            fail(f"no adapter saved for user {user} under {root}")
        src_dir = storage.adapter_path(root, user)
        default_dst = storage.user_dir(root, user) / "adapter_compressed"

    dst_dir = Path(output).resolve() if output else default_dst.resolve()

    console.print(
        f"[dim]·[/dim] compressing [cyan]{src_dir}[/cyan] → "
        f"[cyan]{dst_dir}[/cyan]  [dim](target rank={rank})[/dim]"
    )
    with expected_errors("compress"):
        info = compress_adapter_dir(src_dir, dst_dir, rank=rank)

    console.print(
        f"[green]· compressed[/green]  "
        f"[dim]{info['n_layers_compressed']}/{info['n_layers_total']} layers, "
        f"old rank max={info['old_rank_max']}, new={info['new_rank']}, "
        f"mean rel error={info['mean_rel_error']:.4f}, "
        f"max rel error={info['max_rel_error']:.4f}[/dim]"
    )
    if json_out:
        emit_json(info)

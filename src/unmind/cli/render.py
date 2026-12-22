"""Rendering helpers: sizes, turn events, the session banner, history."""

from __future__ import annotations

import datetime as _dt
import math
from pathlib import Path
from typing import TYPE_CHECKING

from rich.markup import escape
from rich.panel import Panel
from rich.table import Table

from unmind import storage
from unmind.console import console
from unmind.events import TurnEvent
from unmind.state import UserState

if TYPE_CHECKING:
    from unmind.runtime import Runtime

LABEL_W = 14


def stage_line(label: str, info: str = "") -> str:
    pad = " " * max(LABEL_W - len(label), 1)
    return f"  [dim]· {label}[/dim]{pad}[dim]{info}[/dim]"


def fmt_ms(ms: float | None) -> str:
    if ms is None:
        return "—"
    if ms < 1000:
        return f"{ms:>6.0f}ms"
    return f"{ms / 1000:>6.2f}s"


def fmt_size(b: int) -> str:
    if b < 1024:
        return f"{b}B"
    if b < 1024 * 1024:
        return f"{b / 1024:.1f}KB"
    if b < 1024 * 1024 * 1024:
        return f"{b / (1024 * 1024):.1f}MB"
    return f"{b / (1024 * 1024 * 1024):.2f}GB"


def fmt_count(n: int) -> str:
    if n < 1000:
        return str(n)
    if n < 1_000_000:
        return f"{n / 1000:.1f}K"
    if n < 1_000_000_000:
        return f"{n / 1_000_000:.1f}M"
    return f"{n / 1_000_000_000:.2f}B"


def render_event(ev: TurnEvent) -> None:
    s, k = ev.stage, ev.kind

    if s == "generate" and k == "token":
        # Plain stdout write, no markup interpretation, flush per chunk so the
        # tokens appear live as they're generated.
        console.file.write(ev.text or "")
        console.file.flush()
        return

    if s == "user_load" and k == "complete":
        console.print(stage_line("user state", fmt_ms(ev.duration_ms)))
        return

    if s == "pre_update" and k == "start":
        console.print(stage_line("pre-update", "running…"))
        return
    if s == "pre_update" and k == "complete":
        info = (
            f"{fmt_ms(ev.duration_ms)} · loss={ev.loss:.4f}"
            if ev.loss is not None
            else fmt_ms(ev.duration_ms)
        )
        console.print(stage_line("pre-update", info))
        return

    if s == "generate" and k == "start":
        console.print(stage_line("generating", f"prompt={ev.tokens} tokens"))
        console.print("[bold magenta]model >[/bold magenta] ", end="")
        console.file.flush()
        return
    if s == "generate" and k == "complete":
        console.print()  # newline after streamed tokens
        if ev.duration_ms and ev.tokens:
            tps = ev.tokens / max(ev.duration_ms / 1000, 1e-3)
            ppl = math.exp(ev.surprise) if ev.surprise else float("nan")
            ppl_str = f"ppl={ppl:.2f}" if not math.isnan(ppl) else "ppl=—"
            info = f"{fmt_ms(ev.duration_ms)} · {ev.tokens} tok · {tps:.1f} tok/s · {ppl_str}"
        else:
            info = fmt_ms(ev.duration_ms)
        console.print(stage_line("generate", info))
        return

    if s == "post_update" and k == "start":
        console.print(stage_line("post-update", "running…"))
        return
    if s == "post_update" and k == "complete":
        info = (
            f"{fmt_ms(ev.duration_ms)} · loss={ev.loss:.4f}"
            if ev.loss is not None
            else fmt_ms(ev.duration_ms)
        )
        console.print(stage_line("post-update", info))
        return

    if s == "monitor" and k == "alert":
        sev = ev.info.get("severity", "warning")
        color = "red bold" if sev == "critical" else "yellow"
        console.print(
            stage_line(
                "monitor",
                f"[{color}]⚠ {ev.info.get('alert')}: {ev.info.get('message')}[/{color}]",
            )
        )
        return

    if s == "hypernet" and k == "complete":
        console.print(
            stage_line(
                "hypernet",
                f"blended {ev.info.get('blended_pairs')} pair(s) on "
                f"{ev.info.get('target_layer')} · |Δ|={ev.info.get('delta_norm', 0):.3f} "
                f"({fmt_ms(ev.duration_ms)})",
            )
        )
        return

    if s == "save" and k == "complete":
        console.print(stage_line("saved", fmt_ms(ev.duration_ms)))
        return


def info_panel(
    rt: Runtime,
    user: str,
    *,
    model_load_ms: float,
    user_load_ms: float,
    state: UserState,
) -> Panel:
    cfg = rt.cfg
    table = Table(show_header=False, box=None, padding=(0, 1, 0, 1), expand=False)
    table.add_column("k", style="dim", no_wrap=True, width=18)
    table.add_column("v", overflow="fold")

    # ---- system ----
    table.add_row(
        "backend",
        f"[bold cyan]{rt.backend.kind}[/bold cyan] · device=[bold cyan]"
        f"{rt.backend.device_type}[/bold cyan] · dtype=[bold]{rt.backend.dtype}[/bold]",
    )
    table.add_row("model", f"[cyan]{cfg.model.name}[/cyan]")
    table.add_row("model load", f"{model_load_ms / 1000:.2f}s")

    trainable = sum(p.numel() for p in rt.model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in rt.model.parameters())
    pct = 100 * trainable / max(total, 1)
    table.add_row(
        "params",
        f"[bold]{fmt_count(trainable)}[/bold] trainable / "
        f"{fmt_count(total)} total ([bold]{pct:.2f}%[/bold])",
    )

    table.add_row(
        "LoRA",
        f"r=[bold]{cfg.lora.r}[/bold] · alpha={cfg.lora.lora_alpha} · "
        f"dropout={cfg.lora.lora_dropout} · gc={cfg.lora.use_gradient_checkpointing}",
    )
    table.add_row("targets", ", ".join(cfg.lora.target_modules))

    table.add_row(
        "triggers",
        f"pre=[bold cyan]{cfg.trigger.pre}[/bold cyan] · "
        f"post=[bold cyan]{cfg.trigger.post}[/bold cyan] · "
        f"every_n={cfg.trigger.every_n} · "
        f"surprise_threshold={cfg.trigger.surprise_threshold}",
    )
    table.add_row(
        "optimizer",
        f"{cfg.train.optimizer} · lr={cfg.train.learning_rate} · "
        f"steps/update={cfg.train.max_steps_per_update} · "
        f"grad_clip={cfg.train.grad_clip}",
    )
    table.add_row(
        "replay",
        f"buffer={cfg.replay.buffer_size} · mix_ratio={cfg.replay.mix_ratio}",
    )
    table.add_row(
        "generate",
        f"max_new={cfg.generate.max_new_tokens} · temp={cfg.generate.temperature} · "
        f"top_p={cfg.generate.top_p} · sample={cfg.generate.do_sample}",
    )

    user_dir = (Path(cfg.storage.root) / user).resolve()
    table.add_row("data root", f"[dim]{user_dir}[/dim]")

    if cfg.telemetry.event_log_path:
        table.add_row(
            "telemetry",
            f"[green]JSONL[/green] · [dim]{Path(cfg.telemetry.event_log_path).resolve()}[/dim]",
        )

    grad_base = storage.graduated_base_path(Path(cfg.storage.root), user)
    if grad_base.exists() and (grad_base / "config.json").exists():
        try:
            grad_size = sum(p.stat().st_size for p in grad_base.rglob("*") if p.is_file())
        except OSError:
            grad_size = 0
        table.add_row(
            "graduated base",
            f"[bold magenta]in use[/bold magenta] · [dim]{grad_base}[/dim] "
            f"([bold]{fmt_size(grad_size)}[/bold])",
        )

    # ---- user state ----
    table.add_row("", "")
    # Layout-aware sizing: branch on the on-disk tier layout so a
    # trained tiered user isn't shown as pristine/0 B (the banner previously
    # only ever stat()'d the single-tier `adapter/` path).
    disk = storage.summarize_on_disk(Path(cfg.storage.root), user)
    adapter_size = disk["adapter_size_bytes"]
    opt_size = disk["optimizer_state_bytes"]
    has_history = len(state.turns) > 0
    has_adapter = bool(disk["adapter_present"]) and adapter_size > 0

    if not has_history and not has_adapter:
        table.add_row("user state", "[yellow]fresh user — no prior state[/yellow]")
        table.add_row("  adapter", "[dim]pristine (no saved adapter)[/dim]")
        table.add_row("  optimizer", "[dim]fresh (no saved Adam state)[/dim]")
        table.add_row("  load time", f"{user_load_ms:.0f}ms")
    else:
        table.add_row("user state", "[bold green]restored from disk[/bold green]")
        if has_adapter:
            label = "  adapter (all tiers)" if disk.get("tiered") else "  adapter"
            table.add_row(
                label,
                f"[green]{fmt_size(adapter_size)}[/green] · "
                f"loaded in [bold]{user_load_ms:.0f}ms[/bold]",
            )
            if disk.get("tiered"):
                for tier, ti in disk.get("tiers", {}).items():
                    table.add_row(
                        f"    {tier}",
                        f"[dim]{fmt_size(ti['adapter_size_bytes'])} adapter · "
                        f"{fmt_size(ti['optimizer_state_bytes'])} optimizer[/dim]",
                    )
        else:
            table.add_row("  adapter", "[dim]pristine[/dim]")
        if opt_size > 0:
            table.add_row(
                "  optimizer",
                f"[green]{fmt_size(opt_size)}[/green] Adam moments restored",
            )
        else:
            table.add_row("  optimizer", "[dim]fresh (no saved Adam state)[/dim]")
        table.add_row("  turns", f"[bold]{len(state.turns)}[/bold] saved")
        table.add_row("  replay", f"[bold]{len(state.replay)}[/bold] pairs")
        loss_s = (
            f" · last loss=[bold]{state.last_loss:.4f}[/bold]"
            if state.last_loss is not None
            else ""
        )
        table.add_row(
            "  updates",
            f"[bold]{state.update_count}[/bold] accumulated{loss_s}",
        )

    return Panel(
        table,
        title=f"[bold]unmind[/bold] · user=[cyan]{user}[/cyan]",
        border_style="cyan",
        padding=(0, 1),
        expand=False,
    )


def print_history(state: UserState, n: int = 8) -> None:
    if not state.turns:
        return
    total = len(state.turns)
    suffix = f" [dim](last {n} of {total})[/dim]" if total > n else ""
    console.print(f"\n[bold]recent turns[/bold]{suffix}")
    for turn in state.turns[-n:]:
        label = (
            "[bold cyan]you   >[/bold cyan]"
            if turn.role == "user"
            else "[bold magenta]model >[/bold magenta]"
        )
        text = " ".join(turn.content.split())
        console.print(
            f"  {label} {escape(text[:220])}" + ("[dim]…[/dim]" if len(text) > 220 else "")
        )


def print_snapshots(user: str, snaps: list[dict]) -> None:
    table = Table(title=f"snapshots for {user}")
    table.add_column("name", overflow="fold")
    table.add_column("tiers")
    table.add_column("size", justify="right")
    table.add_column("modified")
    for s in snaps:
        when = _dt.datetime.fromtimestamp(s["modified_ts"]).strftime("%Y-%m-%d %H:%M:%S")
        table.add_row(
            s["name"], ", ".join(s["tiers"]) or "-", fmt_size(s["adapter_size_bytes"]), when
        )
    console.print(table)

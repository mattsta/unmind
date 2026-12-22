"""The interactive chat session.

Slash commands are methods registered with `@command`; `/help` is generated from
that registry, so a command cannot exist without documentation.
"""

from __future__ import annotations

import asyncio
import contextlib
import signal
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from prompt_toolkit import PromptSession
from prompt_toolkit.auto_suggest import AutoSuggestFromHistory
from prompt_toolkit.completion import WordCompleter
from prompt_toolkit.formatted_text import ANSI
from prompt_toolkit.history import FileHistory
from rich.markup import escape
from rich.pretty import pprint

from unmind import storage, triggers
from unmind.cli.render import (
    fmt_size,
    info_panel,
    print_history,
    print_snapshots,
    render_event,
)
from unmind.cli.session import EXPECTED_ERRORS
from unmind.console import console

if TYPE_CHECKING:
    from unmind.runtime import Runtime


class UsageError(Exception):
    """Bad slash-command arguments; the message is shown with the usage line."""


class QuitSession(Exception):  # noqa: N818 - control flow, not an error
    pass


@dataclass(frozen=True)
class Command:
    name: str
    usage: str
    help: str
    run: Callable[[Repl, list[str]], Awaitable[None]]


COMMANDS: dict[str, Command] = {}


def command(name: str, help: str, usage: str = ""):
    def register(fn):
        COMMANDS[f"/{name}"] = Command(f"/{name}", f"/{name} {usage}".strip(), help, fn)
        return fn

    return register


def _ints(args: list[str]) -> list[int]:
    try:
        return [int(a) for a in args]
    except ValueError:
        raise UsageError("arguments must be integers") from None


async def confirm(summary: str) -> bool:
    """Show what will happen and require a typed `yes`.

    Uses its own prompt session: sharing the main one would store the answer in
    history, and auto-suggest could later resubmit it as a chat message.
    """
    console.print(summary)
    try:
        answer = await PromptSession().prompt_async(ANSI("\x1b[33mtype 'yes' to confirm: \x1b[0m"))
    except (KeyboardInterrupt, EOFError):
        answer = ""
    if answer.strip().lower() == "yes":
        return True
    console.print("[dim]· cancelled[/dim]")
    return False


class Repl:
    def __init__(self, rt: Runtime, user: str, model_load_ms: float) -> None:
        self.rt = rt
        self.user = user
        self.model_load_ms = model_load_ms

    @property
    def state(self):
        """Current user state (reloaded if a command such as /reset dropped it)."""
        return self.rt.load_user(self.user)

    def _adapter_size(self) -> str:
        return fmt_size(storage.summarize_on_disk(self.rt.root, self.user)["adapter_size_bytes"])

    # ---------- loop ----------

    async def run(self) -> None:
        console.print("\n[dim]/help for commands · ctrl-c stops a reply · ctrl-d exits[/dim]\n")
        session: PromptSession[str] = PromptSession(
            history=FileHistory(str(self._history_path())),
            auto_suggest=AutoSuggestFromHistory(),
            completer=WordCompleter(sorted(COMMANDS), sentence=True),
            complete_while_typing=False,
            message=ANSI("\x1b[1m\x1b[36myou >\x1b[0m "),
            enable_history_search=True,
        )
        while True:
            try:
                line = (await session.prompt_async()).strip()
            except KeyboardInterrupt:
                continue
            except EOFError:
                break
            try:
                if line.startswith("/"):
                    await self.dispatch(line)
                elif line:
                    await self.chat(line)
            except QuitSession:
                break
        await self.rt.aclose()

    def _history_path(self):
        path = storage.user_dir(self.rt.root, self.user)
        path.mkdir(parents=True, exist_ok=True)
        return path / "input_history"

    async def dispatch(self, line: str) -> None:
        """Run a slash command. `/x` is never sent to the model, even if unknown."""
        name, *args = line.split()
        cmd = COMMANDS.get(name.lower())
        if cmd is None:
            console.print(f"[red]· unknown command {escape(name)}[/red] [dim](try /help)[/dim]")
            return
        try:
            await self.rt.flush(self.user)  # commands must not race a background update
            await cmd.run(self, args)
        except UsageError as e:
            console.print(f"[red]· {escape(str(e))}[/red]  [dim]usage: {escape(cmd.usage)}[/dim]")
        except EXPECTED_ERRORS as e:
            console.print(f"[red]· {cmd.name} failed:[/red] {type(e).__name__}: {escape(str(e))}")

    async def chat(self, message: str) -> None:
        """One turn. Ctrl-C stops it and discards the partial exchange."""
        t0 = time.perf_counter()

        async def drive() -> None:
            async for ev in self.rt.turn(self.user, message):
                render_event(ev)

        task = asyncio.create_task(drive())
        loop = asyncio.get_running_loop()
        with contextlib.suppress(NotImplementedError):  # no signal handlers on Windows
            loop.add_signal_handler(signal.SIGINT, task.cancel)
        try:
            await task
        except asyncio.CancelledError:
            console.print("\n[yellow]· stopped; this turn was discarded[/yellow]")
            return
        except Exception as e:
            console.print(f"\n[red]· turn failed:[/red] {type(e).__name__}: {escape(str(e))}")
            return
        finally:
            with contextlib.suppress(NotImplementedError):
                loop.remove_signal_handler(signal.SIGINT)
        updates = self.rt.stats(self.user).get("update_count", "-")
        console.print(f"  [dim]· {time.perf_counter() - t0:.2f}s · {updates} updates[/dim]\n")

    # ---------- information ----------

    @command("help", "show this list")
    async def _help(self, args: list[str]) -> None:
        width = max(len(c.usage) for c in COMMANDS.values())
        for c in COMMANDS.values():
            console.print(f"  [cyan]{escape(c.usage.ljust(width))}[/cyan]  {escape(c.help)}")

    @command("info", "model, configuration and restored state")
    async def _info(self, args: list[str]) -> None:
        console.print(
            info_panel(
                self.rt,
                self.user,
                model_load_ms=self.model_load_ms,
                user_load_ms=0.0,
                state=self.state,
            )
        )

    @command("stats", "counters for this user")
    async def _stats(self, args: list[str]) -> None:
        self.rt.load_user(self.user)
        pprint(self.rt.stats(self.user), console=console, expand_all=True)

    @command("history", "print the last N turns (default 8)", "[N]")
    async def _history(self, args: list[str]) -> None:
        n = _ints(args[:1])[0] if args else 8
        if n < 1:
            raise UsageError("N must be at least 1")
        print_history(self.state, n)

    # ---------- replay ----------

    @command("replay", "list replay entries (● = pinned)")
    async def _replay(self, args: list[str]) -> None:
        items = self.rt.list_replay(self.user)
        r = self.rt.cfg.replay
        console.print(f"[dim]· {len(items)}/{r.buffer_size} entries, policy={r.policy}[/dim]")
        for item in items:
            pin = "[yellow]●[/yellow]" if item["pinned"] else " "
            console.print(
                f"  {pin} [cyan]{item['seq']:>3}[/cyan] w={item['weight']:.3f}  "
                f"[dim]{escape(item['user'])} → {escape(item['assistant'])}[/dim]"
            )

    @command("pin", "protect entries from eviction, by /replay number", "<seq>... | last <n>")
    async def _pin(self, args: list[str]) -> None:
        if not args:
            raise UsageError("nothing to pin")
        if args[0] == "last":
            if len(args) != 2:
                raise UsageError("`last` needs a count")
            pinned = self.rt.pin_replay(self.user, last_n=_ints(args[1:])[0])
        else:
            seqs = _ints(args)
            pinned = self.rt.pin_replay(self.user, seqs=seqs)
            if missing := sorted(set(seqs) - set(pinned)):
                console.print(f"[yellow]· no such entries: {missing}[/yellow]")
        console.print(f"[dim]· pinned {pinned}[/dim]")

    @command("unpin", "make entries evictable again", "<seq>... | all")
    async def _unpin(self, args: list[str]) -> None:
        if not args:
            raise UsageError("nothing to unpin")
        n = (
            self.rt.unpin_replay(self.user, all=True)
            if args == ["all"]
            else self.rt.unpin_replay(self.user, seqs=_ints(args))
        )
        console.print(f"[dim]· unpinned {n}[/dim]")

    # ---------- training ----------

    @command("pre", "update before each reply (off by default)", "on|off")
    async def _pre(self, args: list[str]) -> None:
        self._toggle("pre", args)

    @command("post", "update after each reply (on by default)", "on|off")
    async def _post(self, args: list[str]) -> None:
        self._toggle("post", args)

    def _toggle(self, which: str, args: list[str]) -> None:
        attr = f"{which}_trigger"
        if args not in (["on"], ["off"]):
            current = getattr(self.rt, attr)
            names = {triggers.always: "on", triggers.never: "off"}
            shown = names.get(current, type(current).__name__)
            raise UsageError(f"expected on or off (currently {shown})")
        setattr(self.rt, attr, triggers.always if args == ["on"] else triggers.never)
        console.print(f"[dim]· {which}-update {args[0]}[/dim]")

    @command("unlearn", "undo the most recent exchange by gradient ascent", "last")
    async def _unlearn(self, args: list[str]) -> None:
        if args != ["last"]:
            raise UsageError("only `last` is supported here; see `unmind unlearn` for others")
        pair = self.state.last_pair()
        if pair is None:
            raise UsageError("there is no exchange to unlearn")
        if not await confirm(
            "[yellow]This trains the adapter AWAY from your last exchange. "
            "The conversation text itself is kept.[/yellow]"
        ):
            return
        with console.status("unlearning…"):
            s = self.rt.unlearn(
                self.user,
                user_message=pair.user_turn.content,
                assistant_message=pair.assistant_turn.content,
            )
        console.print(
            f"[green]· unlearned[/green] [dim]target loss {s['target_loss_before']:.3f} → "
            f"{s['target_loss_after']:.3f}, {s['replay_entries_removed']} replay entries removed[/dim]"
        )

    @command("consolidate", "distil one tier into another (multi-tier only)", "<src> <dst> [n]")
    async def _consolidate(self, args: list[str]) -> None:
        if len(args) not in (2, 3):
            raise UsageError("expected a source and a destination tier")
        n = _ints(args[2:])[0] if len(args) == 3 else 8
        with console.status(f"distilling {args[0]} → {args[1]}…"):
            s = self.rt.consolidate(self.user, src_tier=args[0], dst_tier=args[1], n_samples=n)
        if s["n_samples"] == 0:
            console.print("[yellow]· nothing to consolidate: the replay buffer is empty[/yellow]")
        else:
            console.print(
                f"[green]· consolidated[/green] [dim]{s['n_samples']} samples, "
                f"final loss {s['final_loss']:.4f}[/dim]"
            )

    # ---------- snapshots ----------

    @command("snapshot", "save the current adapter under a name", "<name>")
    async def _snapshot(self, args: list[str]) -> None:
        if len(args) != 1:
            raise UsageError("expected one name")
        s = self.rt.snapshot(self.user, args[0])
        console.print(f"[green]· saved[/green] [dim]{s['snapshot_path']}[/dim]")

    @command("snapshots", "list saved snapshots")
    async def _snapshots(self, args: list[str]) -> None:
        snaps = self.rt.list_snapshots(self.user)
        if snaps:
            print_snapshots(self.user, snaps)
        else:
            console.print("[dim]· no snapshots yet (/snapshot <name>)[/dim]")

    @command("rollback", "replace the adapter with a snapshot", "<name> [tier]")
    async def _rollback(self, args: list[str]) -> None:
        if len(args) not in (1, 2):
            raise UsageError("expected a snapshot name")
        if args[0] not in {s["name"] for s in self.rt.list_snapshots(self.user)}:
            raise UsageError(f"no snapshot named {args[0]!r} (see /snapshots)")
        if await confirm(
            f"[yellow]The current adapter ({self._adapter_size()}, {self.state.update_count} "
            f"updates) will be replaced by snapshot {args[0]}. Conversation and replay are "
            "kept; anything not in a snapshot is lost.[/yellow]"
        ):
            self.rt.rollback(self.user, args[0], tier=args[1] if len(args) == 2 else None)
            console.print("[green]· rolled back[/green]")

    # ---------- destructive ----------

    @command("clear", "forget the conversation and replay, keep the adapter")
    async def _clear(self, args: list[str]) -> None:
        s = self.state
        if await confirm(
            f"[yellow]Deletes {len(s.turns)} turns and {len(s.replay)} replay pairs. "
            f"The adapter ({s.update_count} updates) is kept.[/yellow]"
        ):
            self.rt.clear_messages(self.user)
            console.print("[green]· cleared[/green]")

    @command("reset", "delete everything stored for this user")
    async def _reset(self, args: list[str]) -> None:
        s = self.state
        path = storage.user_dir(self.rt.root, self.user).resolve()
        if await confirm(
            f"[red]PERMANENTLY deletes {path}: {len(s.turns)} turns, the adapter "
            f"({s.update_count} updates), all snapshots, any graduated base, and input "
            "history.[/red]"
        ):
            self.rt.reset_user(self.user)
            console.print("[green]· reset[/green]")
            if self.rt.committed_user == self.user:
                console.print(
                    "[yellow]· the loaded model still contains the merged weights; exiting[/yellow]"
                )
                raise QuitSession

    @command("graduate", "merge the adapter into a private base model", "[tier]")
    async def _graduate(self, args: list[str]) -> None:
        if len(args) > 1:
            raise UsageError("expected at most one tier")
        tier = args[0] if args else None
        size = fmt_size(sum(p.numel() * p.element_size() for p in self.rt.model.parameters()))
        what = f"tier {tier}" if tier else "the adapter (all tiers)"
        if await confirm(
            f"[yellow]Merges {what} into a new base model for {self.user} (~{size} on disk), "
            "then starts a fresh adapter. Replay and counters are reset. The current adapter "
            "is snapshotted first.[/yellow]"
        ):
            with console.status("graduating…"):
                s = self.rt.graduate(self.user, mode="single" if tier else "collapse", tier=tier)
            console.print(f"[green]· graduated[/green] [dim]{s['graduated_base_path']}[/dim]")

    @command("quit", "save and exit (also ctrl-d)")
    async def _quit(self, args: list[str]) -> None:
        raise QuitSession

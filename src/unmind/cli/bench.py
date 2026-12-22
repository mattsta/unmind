"""`unmind bench` and `unmind doctor`."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from rich.table import Table

from unmind.config import UnmindConfig
from unmind.console import configure_logging, console, emit_json, fail, humans_to_stderr


def bench(
    cfg: UnmindConfig = UnmindConfig(),
    benchmarks: str = "all",
    seeds: int = 1,
    quick: bool = False,
    examples_limit: int | None = None,
    max_filler_turns: int = 14,
    filler_turns: int = 12,
    rounds: int = 3,
    judge_model: str | None = None,
    name: str = "bench",
    out: str = "runs",
    keep_state: bool = False,
    json_out: bool = False,
) -> None:
    """Measure what training changes, against the same model without it.

    Runs each benchmark with updates off and on, then writes a new directory
    under `runs/` with the configuration, every response, paired statistics and
    a Markdown report. Exits non-zero if a benchmark fails or has no valid rows.

    Args:
        cfg: configuration, e.g. --cfg configs/recall.yaml. Decoding is always greedy.
        benchmarks: comma-separated names, or `all`: recall, hard_recall,
            neg_control, gen_eval, style.
        seeds: training runs per example, differing in LoRA init and replay sampling.
        quick: check that the pipeline works (1 example, few turns). Not a result.
        examples_limit: use only the first N examples of each benchmark.
        max_filler_turns: hard_recall / neg_control: most turns used to push the
            fact out of the prompt.
        filler_turns: gen_eval: turns of training before re-testing.
        rounds: style: passes over the priming prompts.
        judge_model: also grade recall answers with this model (advisory only).
        name: label included in the run directory name.
        out: parent directory for runs.
        keep_state: keep the benchmark users' adapters for inspection.
        json_out: print the summary as JSON on stdout.
    """
    from unmind.eval.suite import SuiteOptions, format_score, report_notes, run_suite
    from unmind.eval.suite import benchmarks as registry
    from unmind.storage import validate_name

    if json_out:
        humans_to_stderr()
    configure_logging()
    cfg = cfg.model_copy(deep=True)
    if quick:
        examples_limit, max_filler_turns, filler_turns, rounds = 1, 2, 2, 1
        cfg.generate.max_new_tokens = min(cfg.generate.max_new_tokens, 24)
    names = list(registry()) if benchmarks == "all" else [b.strip() for b in benchmarks.split(",")]
    try:
        result = run_suite(
            cfg,
            names,
            SuiteOptions(
                seeds=seeds,
                examples_limit=examples_limit,
                max_filler_turns=max_filler_turns,
                filler_turns=filler_turns,
                rounds=rounds,
                judge_model=judge_model,
                keep_state=keep_state,
            ),
            out_root=Path(out),
            run_name=validate_name(name, "run name"),
            progress=lambda msg: console.print(f"[dim]· {msg}[/dim]"),
        )
    except ValueError as e:
        fail(str(e))

    table = Table(title=f"{cfg.model.name} · updates off vs on  (arrow: better direction)")
    for col in ("benchmark", "score", "off", "on", "Δ", "95% CI", "p", "valid"):
        table.add_column(col, justify="left" if col in ("benchmark", "score") else "right")
    for bname, s in result.summary.items():
        if "error" in s:
            table.add_row(bname, "[red]failed[/red]", *["-"] * 6)
            continue
        table.add_row(
            bname,
            s["score_field"] + (" ↑" if s["better"] == "higher" else " ↓"),
            format_score(s["mean_off"]),
            format_score(s["mean_on"]),
            format_score(s["delta"], signed=True),
            f"{format_score(s['ci_low'], True)} .. {format_score(s['ci_high'], True)}",
            format_score(s["p_value"]),
            f"{s['n_pairs']}/{s['n_total']}",
        )
    console.print(table)
    for note in report_notes(result.summary):
        console.print(note.replace("**", "").replace("[", "\\["), style="dim")
    if quick:
        console.print(
            "[yellow]--quick checks the pipeline; these numbers are not results.[/yellow]"
        )
    console.print(f"report: {result.run_dir / 'report.md'}")
    if json_out:
        emit_json({"run_dir": str(result.run_dir), "summary": result.summary})
    if result.errors:
        fail(f"benchmark(s) failed: {', '.join(result.errors)}")
    if not quick and any(s["n_pairs"] == 0 for s in result.summary.values()):
        fail("a benchmark produced no valid rows; see the notes above")


def doctor(cfg: UnmindConfig = UnmindConfig(), json_out: bool = False) -> None:
    """Check that this machine can run a configuration, without loading the model.

    Args:
        cfg: configuration to check.
        json_out: print the checks as JSON on stdout.
    """
    if json_out:
        humans_to_stderr()
    checks = _checks(cfg)
    marks = {
        "ok": "[green]ok  [/green]",
        "warn": "[yellow]warn[/yellow]",
        "fail": "[red]FAIL[/red]",
    }
    for c in checks:
        console.print(f"{marks[c['status']]} {c['check']}: {c['detail']}")
    if json_out:
        emit_json(checks)
    if any(c["status"] == "fail" for c in checks):
        raise SystemExit(1)


def _checks(cfg: UnmindConfig) -> list[dict]:
    import os
    import shutil

    import torch
    from huggingface_hub import try_to_load_from_cache

    from unmind.backends import BACKENDS
    from unmind.eval.suite import environment

    out: list[dict] = []

    def add(status: Literal["ok", "warn", "fail"], check: str, detail: str) -> None:
        out.append({"status": status, "check": check, "detail": detail})

    env = environment()
    add("ok", "environment", f"python {env['python']}, {env['platform']}")
    add("ok", "packages", ", ".join(f"{k} {v}" for k, v in env["packages"].items()))
    add("warn" if env["accelerator"] == "cpu" else "ok", "accelerator", env["accelerator"])

    kind = cfg.backend.kind
    if kind == "auto":
        loadable = [k for k in ("unsloth", "hf") if BACKENDS.can_load(k)]
        add("ok", "backend", f"auto → {loadable[0]}")
    elif kind == "mlx":
        add("fail", "backend", "mlx is not implemented; use hf on Apple Silicon")
    else:
        usable = BACKENDS.can_load(kind)
        add(
            "ok" if usable else "fail",
            "backend",
            f"{kind} {'can' if usable else 'cannot'} load here",
        )

    cuda = torch.cuda.is_available()
    if cfg.model.load_in_4bit and not cuda:
        add("warn", "precision", "load_in_4bit needs CUDA; the model will load unquantized")
    if cfg.train.optimizer == "adamw_8bit" and not cuda:
        add("warn", "optimizer", "adamw_8bit needs CUDA; plain AdamW will be used")

    name = cfg.model.name
    if Path(name).is_dir():
        add("ok", "model", f"{name} (local directory)")
    elif isinstance(try_to_load_from_cache(name, "config.json"), str):
        add("ok", "model", f"{name} (in the Hugging Face cache)")
    else:
        token = "set" if os.environ.get("HF_TOKEN") else "not set; gated models will fail"
        add("warn", "model", f"{name} will be downloaded on first use (HF_TOKEN {token})")

    root = Path(cfg.storage.root)
    parent = next(p for p in (root.resolve(), *root.resolve().parents) if p.exists())
    if os.access(parent, os.W_OK):
        free = shutil.disk_usage(parent).free / 1e9
        add("ok" if free > 5 else "warn", "state root", f"{root} writable, {free:.0f} GB free")
    else:
        add("fail", "state root", f"{root} is not writable")
    return out

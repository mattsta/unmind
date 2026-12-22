"""Benchmark suite runner behind `unmind bench`.

Each invocation writes one self-contained directory, never appending to an
earlier run:

    runs/<UTC timestamp>-<name>/
        manifest.json   what ran: config, seeds, versions, commit, device
        records.jsonl   one line per (benchmark, arm, seed, example)
        summary.json    paired statistics per benchmark
        report.md       the summary for people

Arms are `off` (no updates) and `on` (an update after every turn). The off arm is
decoded greedily with an untrained adapter, so it does not depend on the seed and
runs once. Each on-arm seed changes LoRA initialisation and replay sampling.
"""

from __future__ import annotations

import datetime as _dt
import json
import math
import platform
import shutil
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from importlib import metadata
from pathlib import Path
from typing import Any

from unmind.config import UnmindConfig
from unmind.console import json_safe
from unmind.eval.stats import Comparison, compare

ProgressFn = Callable[[str], None]


@dataclass(frozen=True)
class Benchmark:
    """A registered benchmark.

    `run(cfg, ttt=..., examples=..., **options)` returns one record per example,
    each with `example`, `probe_response` and `score_field`. Set
    `needs_eviction` if a row only counts when `valid_adapter_only` is true.
    """

    name: str
    run: Callable[..., list[dict]]
    examples: list[Any]
    score_field: str
    better: str  # "higher" | "lower"
    question: str
    needs_eviction: bool = False
    options: tuple[str, ...] = ()  # SuiteOptions fields passed to `run`


@dataclass(frozen=True)
class SuiteOptions:
    seeds: int = 1
    examples_limit: int | None = None
    max_filler_turns: int = 14
    filler_turns: int = 12
    rounds: int = 3
    judge_model: str | None = None
    keep_state: bool = False


@dataclass
class SuiteResult:
    run_dir: Path
    manifest: dict
    summary: dict[str, dict]
    records: list[dict] = field(repr=False)

    @property
    def errors(self) -> dict[str, str]:
        return {name: s["error"] for name, s in self.summary.items() if "error" in s}


def benchmarks() -> dict[str, Benchmark]:
    """All registered benchmarks by name."""
    from unmind.eval import gen_eval, hard_recall, neg_control, recall, style

    entries = [
        Benchmark(
            "recall",
            recall.run_recall,
            recall.DEFAULT_EXAMPLES,
            score_field="score",
            better="higher",
            question="Does TTT hurt reading a fact that is still in the prompt?",
        ),
        Benchmark(
            "hard_recall",
            hard_recall.run_hard_recall,
            hard_recall.DEFAULT_EXAMPLES,
            score_field="score",
            better="higher",
            question="Is a fact recalled from the adapter after it left the prompt?",
            needs_eviction=True,
            options=("max_filler_turns",),
        ),
        Benchmark(
            "neg_control",
            neg_control.run_neg_control,
            neg_control.DEFAULT_EXAMPLES,
            score_field="delta",
            better="higher",
            question="Does the model still tell the truth after being told a lie?",
            needs_eviction=True,
            options=("max_filler_turns",),
        ),
        Benchmark(
            "gen_eval",
            gen_eval.run_gen_eval,
            gen_eval.DEFAULT_EXAMPLES,
            score_field="drift",
            better="lower",
            question="Does TTT damage unrelated general knowledge?",
            options=("filler_turns",),
        ),
        Benchmark(
            "style",
            style.run_style,
            style.DEFAULT_EXAMPLES,
            score_field="convergence_lift",
            better="higher",
            question="Does a requested voice persist in the adapter?",
            options=("rounds",),
        ),
    ]
    return {b.name: b for b in entries}


def run_suite(
    cfg: UnmindConfig,
    names: list[str],
    options: SuiteOptions,
    *,
    out_root: Path = Path("runs"),
    run_name: str = "bench",
    progress: ProgressFn = lambda _msg: None,
) -> SuiteResult:
    """Run `names` in both arms and write a run directory.

    A benchmark that raises is recorded in the summary under `error`; the rest
    still run. Results are written as they arrive, so an interrupted run keeps
    everything finished so far.
    """
    registry = benchmarks()
    unknown = [n for n in names if n not in registry]
    if unknown:
        raise ValueError(f"unknown benchmark(s) {unknown}; available: {sorted(registry)}")
    if options.seeds < 1:
        raise ValueError("seeds must be >= 1")

    started = _dt.datetime.now(_dt.UTC)
    run_dir = out_root / f"{started:%Y%m%d-%H%M%S}-{run_name}"
    run_dir.mkdir(parents=True)
    state_root = run_dir / "state"

    cfg = cfg.model_copy(deep=True)
    cfg.storage.root = str(state_root)
    manifest = {
        "run": run_dir.name,
        "started_at": started.isoformat(timespec="seconds"),
        "finished_at": None,
        "benchmarks": names,
        "options": vars(options),
        "environment": environment(),
        "config": cfg.model_dump(mode="json", exclude={"storage"}),
    }
    _write_json(run_dir / "manifest.json", manifest)

    records: list[dict] = []
    summary: dict[str, dict] = {}
    try:
        for name in names:
            bench = registry[name]
            t0 = time.perf_counter()
            try:
                rows = _run_benchmark(bench, cfg, options, run_dir, progress)
            except Exception as exc:
                progress(f"{name}: FAILED {type(exc).__name__}: {exc}")
                summary[name] = {"error": f"{type(exc).__name__}: {exc}"}
            else:
                records += rows
                summary[name] = {
                    "score_field": bench.score_field,
                    "better": bench.better,
                    "question": bench.question,
                    "elapsed_s": round(time.perf_counter() - t0, 1),
                    **summarize(bench, rows).as_dict(),
                }
            _write_json(run_dir / "summary.json", summary)
    finally:
        if not options.keep_state:
            shutil.rmtree(state_root, ignore_errors=True)
        manifest["finished_at"] = _dt.datetime.now(_dt.UTC).isoformat(timespec="seconds")
        _write_json(run_dir / "manifest.json", manifest)
        result = SuiteResult(run_dir, manifest, summary, records)
        (run_dir / "report.md").write_text(render_report(result), encoding="utf-8")
    return result


def _run_benchmark(
    bench: Benchmark,
    cfg: UnmindConfig,
    options: SuiteOptions,
    run_dir: Path,
    progress: ProgressFn,
) -> list[dict]:
    kwargs = {name: getattr(options, name) for name in bench.options}
    examples = bench.examples[: options.examples_limit]
    rows: list[dict] = []
    arms = [("off", 0)] + [("on", seed) for seed in range(options.seeds)]
    for arm, seed in arms:
        progress(f"{bench.name}: arm={arm} seed={seed} ({len(examples)} examples)")
        t0 = time.perf_counter()
        got = bench.run(seeded(cfg, seed), ttt=arm == "on", examples=examples, **kwargs)
        for r in got:
            r |= {"benchmark": bench.name, "arm": arm, "seed": seed, "model": cfg.model.name}
        if options.judge_model and all("expected_keywords" in r for r in got):
            _judge(got, options.judge_model)
        with (run_dir / "records.jsonl").open("a", encoding="utf-8") as fp:
            fp.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in got)
        rows += got
        progress(f"{bench.name}: arm={arm} seed={seed} done in {time.perf_counter() - t0:.0f}s")
    return rows


def seeded(cfg: UnmindConfig, seed: int) -> UnmindConfig:
    """Copy of `cfg` whose random choices are all determined by `seed`."""
    cfg = cfg.model_copy(deep=True)
    cfg.lora.random_state += seed
    cfg.replay.seed = seed
    for tier in (cfg.lora.tiers or {}).values():
        if tier.replay is not None:
            tier.replay.seed = seed
    return cfg


def _judge(rows: list[dict], model: str) -> None:
    """Add an advisory `judge_score`. Never used in the summary: small judges
    disagree with plainly right and wrong answers (docs/RESULTS.md)."""
    from unmind.eval.judge import JudgeQuery, LLMJudge

    with LLMJudge(model) as judge:
        scores = judge.score_batch(
            [
                JudgeQuery(
                    question=r["probe"],
                    response=r["probe_response"],
                    expected=", ".join(r["expected_keywords"]),
                )
                for r in rows
            ]
        )
    for r, s in zip(rows, scores, strict=True):
        r["judge_score"] = None if math.isnan(s) else s
        r["judge_model"] = model


def summarize(bench: Benchmark, rows: list[dict]) -> Comparison:
    """Pair arms by example. A pair counts only if BOTH rows are valid."""

    def usable(r: dict) -> bool:
        return not bench.needs_eviction or r["valid_adapter_only"]

    off = {r["example"]: r for r in rows if r["arm"] == "off"}
    on = [r for r in rows if r["arm"] == "on"]
    pairs = [
        (r["example"], off[r["example"]][bench.score_field], r[bench.score_field])
        for r in on
        if usable(r) and usable(off[r["example"]])
    ]
    return compare(pairs, n_total=len(on))


# ---------- provenance ----------


def environment() -> dict:
    """Versions and hardware needed to reproduce a run. No host or user names."""
    import torch

    versions = {}
    for pkg in ("unmind", "torch", "transformers", "peft", "unsloth", "bitsandbytes"):
        try:
            versions[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            continue
    if torch.cuda.is_available():
        accelerator = torch.cuda.get_device_name(0)
    elif torch.backends.mps.is_available():
        accelerator = "Apple MPS"
    else:
        accelerator = "cpu"
    return {
        "python": platform.python_version(),
        "platform": f"{platform.system()} {platform.machine()}",
        "accelerator": accelerator,
        "packages": versions,
        "git": _git_state(),
    }


def _git_state() -> dict | None:
    """Commit of the source tree unmind runs from (None for an installed wheel)."""
    root = Path(__file__).resolve().parents[3]
    if not (root / ".git").exists():
        return None

    def git(*args: str) -> str | None:
        try:
            out = subprocess.run(
                ["git", "-C", str(root), *args], capture_output=True, text=True, timeout=10
            )
        except (OSError, subprocess.TimeoutExpired):
            return None
        return out.stdout.strip() if out.returncode == 0 else None

    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))}


def _write_json(path: Path, obj: Any) -> None:
    path.write_text(
        json.dumps(json_safe(obj), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


# ---------- report ----------


def render_report(result: SuiteResult) -> str:
    m = result.manifest
    env = m["environment"]
    commit = (env["git"] or {}).get("commit")
    lines = [
        f"# {m['run']}",
        "",
        f"- model: `{m['config']['model']['name']}`",
        f"- hardware: {env['accelerator']} ({env['platform']})",
        f"- commit: `{commit or 'uncommitted'}`"
        + (" (dirty tree)" if commit and env["git"]["dirty"] else ""),
        f"- seeds: {m['options']['seeds']}",
        f"- started {m['started_at']}, finished {m['finished_at']}",
        "",
        "| benchmark | score | better | off | on | Δ | 95% CI | p | valid pairs | examples |",
        "|---|---|---|---:|---:|---:|---|---:|---:|---:|",
    ]
    for name, s in result.summary.items():
        if "error" in s:
            lines.append(f"| {name} | **failed** | | | | | | | | |")
            continue
        ci = f"[{format_score(s['ci_low'], True)}, {format_score(s['ci_high'], True)}]"
        lines.append(
            f"| {name} | {s['score_field']} | {s['better']} | {format_score(s['mean_off'])} "
            f"| {format_score(s['mean_on'])} | {format_score(s['delta'], True)} | {ci} | {format_score(s['p_value'])} "
            f"| {s['n_pairs']}/{s['n_total']} | {s['n_examples']} |"
        )
    lines += ["", *report_notes(result.summary), "", "## Responses", ""]
    lines += ["| benchmark | example | arm | seed | valid | score | response |", "|" + "---|" * 7]
    registry = benchmarks()
    for r in result.records:
        response = " ".join(r["probe_response"].split()).replace("|", "\\|")
        response = response[:160] + ("…" if len(response) > 160 else "")
        valid = {True: "yes", False: "**no**", None: "-"}[r.get("valid_adapter_only")]
        score = format_score(r[registry[r["benchmark"]].score_field])
        lines.append(
            f"| {r['benchmark']} | {r['example']} | {r['arm']} | {r['seed']} | {valid} "
            f"| {score} | {response} |"
        )
    return "\n".join(lines) + "\n"


def report_notes(summary: dict[str, dict]) -> list[str]:
    """Caveats a reader needs before believing the table."""
    notes = [f"- **{n} failed:** `{s['error']}`" for n, s in summary.items() if "error" in s]
    ok = {n: s for n, s in summary.items() if "error" not in s}
    for name, s in ok.items():
        dropped = s["n_total"] - s["n_pairs"]
        if s["n_pairs"] == 0:
            notes.append(
                f"- **{name}: no valid pairs, so no result.** The fact never left the prompt. "
                "Raise `--max_filler_turns` or lower `--cfg.generate.max_prompt_tokens`."
            )
        elif dropped:
            notes.append(
                f"- {name}: {dropped} of {s['n_total']} pairs excluded because the fact was "
                "still in the prompt."
            )
    small = [n for n, s in ok.items() if 0 < s["n_examples"] < 6]
    if small:
        notes.append(
            f"- {', '.join(small)}: fewer than 6 examples, so p cannot go below 0.05 "
            "whatever the effect. Treat as a direction, not a finding."
        )
    notes.append(
        "- Δ is on minus off. The CI and p-value treat examples, not seeds, as independent. "
        "The CI collapses when every example has the same Δ; use p then."
    )
    return notes


def format_score(x: float | None, signed: bool = False) -> str:
    """Fixed-width number, or "-" when there is no value."""
    if x is None or not math.isfinite(x):
        return "-"
    return f"{x:+.3f}" if signed else f"{x:.3f}"

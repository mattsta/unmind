"""Benchmark scoring, statistics and run-directory tests (no model load)."""

from __future__ import annotations

import json
import math

import pytest

from unmind.config import LoRAConfig, LoRATierConfig, ReplayConfig, UnmindConfig
from unmind.eval import suite
from unmind.eval._match import score_all, score_any
from unmind.eval.stats import compare
from unmind.eval.suite import Benchmark, SuiteOptions, run_suite


def test_alternatives_score_full_marks_parts_do_not():
    assert score_any("The answer is 4.", ["4", "four"]) == 1.0
    assert score_any("The answer is 5.", ["4", "four"]) == 0.0
    assert score_all("Your code is 7341.", ["7341", "9082"]) == 0.5
    assert score_all("7341-9082", ["7341", "9082"]) == 1.0


def test_p_value_is_honest_about_small_samples():
    three = compare([(f"e{i}", 0.0, 1.0) for i in range(3)])
    assert three.delta == 1.0 and three.p_value == pytest.approx(0.25)
    eight = compare([(f"e{i}", 0.0, 1.0) for i in range(8)])
    assert eight.p_value == pytest.approx(2 / 2**8)


def test_seeds_do_not_inflate_the_sample():
    pairs = [("a", 0.0, 1.0)] * 50 + [("b", 0.0, 0.0)] * 50
    c = compare(pairs)
    assert (c.n_examples, c.n_pairs, c.delta) == (2, 100, 0.5)
    assert c.p_value == 1.0


def test_no_valid_pairs_is_no_result():
    c = compare([], n_total=4)
    assert c.n_pairs == 0 and c.n_total == 4 and math.isnan(c.delta) and math.isnan(c.p_value)


def test_large_samples_use_random_permutations():
    c = compare([(f"e{i}", 0.0, 1.0) for i in range(30)])
    assert 0 < c.p_value < 0.001


def test_seed_controls_every_random_source():
    cfg = UnmindConfig(
        lora=LoRAConfig(tiers={"default": LoRATierConfig(replay=ReplayConfig())}, random_state=10)
    )
    out = suite.seeded(cfg, 3)
    assert (out.lora.random_state, out.replay.seed) == (13, 3)
    assert out.lora.tiers["default"].replay.seed == 3
    assert cfg.replay.seed is None  # caller's config untouched


def _fake(scores: dict[tuple[str, bool], tuple[float, bool]], **over) -> Benchmark:
    def run(cfg, *, ttt, examples):
        return [
            {
                "example": ex,
                "probe_response": "a | b\nc",
                "score": scores[ex, ttt][0],
                "valid_adapter_only": scores[ex, ttt][1],
            }
            for ex in examples
        ]

    names = sorted({ex for ex, _ in scores})
    return Benchmark("fake", run, names, "score", "higher", "?", needs_eviction=True, **over)


@pytest.fixture
def install(monkeypatch):
    def _install(*benches: Benchmark):
        monkeypatch.setattr(suite, "benchmarks", lambda: {b.name: b for b in benches})

    return _install


def test_invalid_rows_never_reach_the_score(tmp_path, install):
    install(
        _fake(
            {
                ("good", False): (0.0, True),
                ("good", True): (1.0, True),
                ("leaky", False): (1.0, False),  # fact still in the prompt
                ("leaky", True): (1.0, True),
            }
        )
    )
    result = run_suite(UnmindConfig(), ["fake"], SuiteOptions(seeds=2), out_root=tmp_path)
    s = result.summary["fake"]
    assert (s["mean_off"], s["mean_on"], s["n_pairs"], s["n_total"]) == (0.0, 1.0, 2, 4)
    report = (result.run_dir / "report.md").read_text()
    assert "2 of 4 pairs excluded" in report and "a \\| b c" in report


def test_run_directory_is_complete_and_valid_json(tmp_path, install):
    def boom(cfg, **_):
        raise RuntimeError("no memory")

    install(
        Benchmark("broken", boom, ["x"], "score", "higher", "?"),
        _fake({("x", False): (0.0, False), ("x", True): (0.0, False)}),
    )
    result = run_suite(UnmindConfig(), ["broken", "fake"], SuiteOptions(), out_root=tmp_path)
    assert result.errors == {"broken": "RuntimeError: no memory"}

    def strict(name):
        def reject(token):
            raise AssertionError(f"{token} is not valid JSON")

        return json.loads((result.run_dir / name).read_text(), parse_constant=reject)

    assert strict("summary.json")["fake"]["delta"] is None
    manifest = strict("manifest.json")
    assert manifest["finished_at"] and "torch" in manifest["environment"]["packages"]
    assert "storage" not in manifest["config"]  # no local paths in shareable output
    rows = (result.run_dir / "records.jsonl").read_text().splitlines()
    assert [json.loads(r)["arm"] for r in rows] == ["off", "on"]
    assert not (result.run_dir / "state").exists()


def test_unknown_benchmark_rejected_before_creating_a_run(tmp_path):
    with pytest.raises(ValueError, match="unknown benchmark"):
        run_suite(UnmindConfig(), ["nope"], SuiteOptions(), out_root=tmp_path)
    assert list(tmp_path.iterdir()) == []

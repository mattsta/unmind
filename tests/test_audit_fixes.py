"""Fast, model-free tests for the audit-fix behaviors.

Covers the pure logic added by the correctness/consistency pass: config
fail-fast validation, layout-aware on-disk summary, schema-version validation,
and the pin-aware replay load cap. Runtime-coupled behaviors (true-distribution
surprise, probabilistic replay fraction, prompt eviction, the global model
lock, graduate-via-rewrap, the unlearn short-circuit) are exercised by the
smoke suite since they need a real model.
"""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from unmind import storage
from unmind.config import (
    GenerateConfig,
    LoRAConfig,
    ReplayConfig,
    TrainStepConfig,
    UnmindConfig,
)
from unmind.state import ReplayBuffer, Turn

# ---------- config fail-fast ----------


@pytest.mark.parametrize(
    "factory",
    [
        lambda: ReplayConfig(mix_ratio=1.0),  # must be < 1
        lambda: ReplayConfig(mix_ratio=-0.1),  # must be >= 0
        lambda: ReplayConfig(buffer_size=0),  # must be >= 1
        lambda: ReplayConfig(importance_temperature=-1.0),  # >= 0
        lambda: GenerateConfig(top_p=5.0),  # (0, 1]
        lambda: GenerateConfig(temperature=0.0),  # > 0
        lambda: GenerateConfig(max_new_tokens=0),  # >= 1
        lambda: GenerateConfig(max_prompt_tokens=0),  # >= 1 when set
        lambda: LoRAConfig(r=0),  # >= 1
        lambda: LoRAConfig(lora_dropout=1.0),  # < 1
        lambda: TrainStepConfig(learning_rate=0.0),  # > 0
        lambda: TrainStepConfig(max_steps_per_update=0),  # >= 1
    ],
)
def test_out_of_range_config_raises(factory):
    with pytest.raises(ValidationError):
        factory()


def test_primary_tier_must_be_in_tiers():
    with pytest.raises(ValidationError):
        LoRAConfig(tiers={"default": LoRAConfig().model_dump(include={"r"})}, primary_tier="warm")


def test_primary_tier_default_is_default():
    assert LoRAConfig().primary_tier == "default"


def test_valid_config_constructs():
    # Sanity: the documented defaults all validate.
    cfg = UnmindConfig()
    assert cfg.replay.mix_ratio == 0.25
    assert cfg.generate.max_prompt_tokens is None


def test_max_prompt_tokens_accepts_positive():
    assert GenerateConfig(max_prompt_tokens=512).max_prompt_tokens == 512


# ---------- schema-version validation ----------


def test_migrate_meta_current_version_passes():
    meta = {"schema_version": storage.SCHEMA_VERSION, "update_count": 3}
    assert storage._migrate_meta(meta)["update_count"] == 3


def test_migrate_meta_missing_version_treated_as_current():
    assert storage._migrate_meta({"update_count": 1})["update_count"] == 1


def test_migrate_meta_newer_version_refused():
    with pytest.raises(RuntimeError, match="newer unmind"):
        storage._migrate_meta({"schema_version": storage.SCHEMA_VERSION + 1})


# ---------- pin-aware replay load cap ----------


def _buf_with(n: int, pinned_idx: set[int]) -> ReplayBuffer:
    b = ReplayBuffer(max(n, 1))
    for i in range(n):
        b.add(Turn("user", f"u{i}"), Turn("assistant", f"a{i}"), pinned=(i in pinned_idx))
    return b


def test_decode_retains_pinned_when_buffer_shrinks():
    # 8 entries on disk, two pinned (the OLDEST: indices 0,1). Load into a
    # size-3 buffer: the old positional tail-slice would have dropped both
    # pinned; pin-aware keeps them + 1 most-recent unpinned.
    blob = storage._encode_replay_buffer(_buf_with(8, {0, 1}))
    small = ReplayBuffer(3)
    storage._decode_replay_buffer(small, blob)
    entries = small.entries()
    assert len(entries) == 3
    pinned_contents = {e.pair.user_turn.content for e in entries if e.pinned}
    assert pinned_contents == {"u0", "u1"}  # both pinned survived the shrink
    # the third slot is the most-recent unpinned (u7)
    assert any(e.pair.user_turn.content == "u7" and not e.pinned for e in entries)


def test_decode_pinned_exceeding_size_keeps_recent_pinned():
    # 5 pinned, buffer size 3 → keep the 3 most-recent pinned.
    blob = storage._encode_replay_buffer(_buf_with(5, {0, 1, 2, 3, 4}))
    small = ReplayBuffer(3)
    storage._decode_replay_buffer(small, blob)
    entries = small.entries()
    assert len(entries) == 3
    assert all(e.pinned for e in entries)
    assert {e.pair.user_turn.content for e in entries} == {"u2", "u3", "u4"}


def test_decode_no_cap_when_under_size():
    blob = storage._encode_replay_buffer(_buf_with(2, set()))
    buf = ReplayBuffer(10)
    storage._decode_replay_buffer(buf, blob)
    assert len(buf.entries()) == 2


# ---------- layout-aware on-disk summary ----------


def _write(path, data=b"x"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def test_summarize_single_tier_layout(tmp_path):
    root = tmp_path / "state"
    user = "alice"
    _write(root / user / "adapter" / "adapter_config.json", b"{}")
    _write(root / user / "adapter" / "adapter_model.safetensors", b"0" * 100)
    _write(root / user / "optimizer_state.pt", b"0" * 40)

    summary = storage.summarize_on_disk(root, user)
    assert summary["tiered"] is False
    assert summary["adapter_present"] is True
    assert summary["adapter_size_bytes"] == 100
    assert summary["optimizer_state_present"] is True
    assert summary["optimizer_state_bytes"] == 40


def test_summarize_tiered_layout_sums_across_tiers(tmp_path):
    root = tmp_path / "state"
    user = "bob"
    # Two persisted tiers under adapters/<tier>/.
    _write(root / user / "adapters" / "default" / "adapter_config.json", b"{}")
    _write(root / user / "adapters" / "default" / "adapter_model.safetensors", b"0" * 60)
    _write(root / user / "adapters" / "default" / "optimizer_state.pt", b"0" * 10)
    _write(root / user / "adapters" / "ephemeral" / "adapter_config.json", b"{}")
    _write(root / user / "adapters" / "ephemeral" / "adapter_model.safetensors", b"0" * 90)

    summary = storage.summarize_on_disk(root, user)
    assert summary["tiered"] is True
    assert summary["adapter_present"] is True
    assert summary["adapter_size_bytes"] >= 150  # both tiers' adapters summed
    assert set(summary["tiers"]) == {"default", "ephemeral"}
    assert summary["tiers"]["default"]["optimizer_state_present"] is True
    assert summary["tiers"]["ephemeral"]["optimizer_state_present"] is False
    assert summary["optimizer_state_bytes"] == 10


def test_summarize_fresh_user_is_pristine(tmp_path):
    summary = storage.summarize_on_disk(tmp_path / "state", "nobody")
    assert summary["adapter_present"] is False
    assert summary["adapter_size_bytes"] == 0
    assert summary["optimizer_state_present"] is False


# ---------- corruption quarantine ----------


def test_corrupt_replay_is_quarantined_not_fatal(tmp_path):
    root = tmp_path / "state"
    user = "carol"
    udir = root / user
    udir.mkdir(parents=True)
    (udir / "meta.json").write_text(json.dumps({"schema_version": 1, "update_count": 2}))
    (udir / "replay.msgpack").write_bytes(b"\xff\xff not valid msgpack \x00")

    state = storage.load_state(root, user, ReplayConfig())
    # Load succeeds with defaults rather than raising; counters still read.
    assert state.update_count == 2
    assert len(state.replay) == 0
    # The bad file was moved aside.
    assert (udir / "replay.msgpack.corrupt.0").exists()
    assert not (udir / "replay.msgpack").exists()


# ---------- DriftMonitor (D-tier health watcher) ----------


def test_drift_monitor_flags_nan_loss():
    from unmind.config import MonitorConfig
    from unmind.monitor import DriftMonitor

    m = DriftMonitor(MonitorConfig())
    alerts = m.observe(loss=float("nan"), update_count=3)
    assert len(alerts) == 1
    assert alerts[0].kind == "nan_loss" and alerts[0].severity == "critical"
    assert alerts[0].update_count == 3


def test_drift_monitor_clean_loss_no_alerts():
    from unmind.config import MonitorConfig
    from unmind.monitor import DriftMonitor

    m = DriftMonitor(MonitorConfig())
    assert m.observe(loss=1.2, update_count=1) == []


def test_drift_monitor_loss_spike_threshold():
    from unmind.config import MonitorConfig
    from unmind.monitor import DriftMonitor

    m = DriftMonitor(MonitorConfig(max_loss=2.0))
    assert m.observe(loss=1.5) == []
    spike = m.observe(loss=3.0)
    assert len(spike) == 1 and spike[0].kind == "loss_spike"


def test_drift_monitor_frobenius_ceiling():
    from unmind.config import MonitorConfig
    from unmind.monitor import DriftMonitor

    m = DriftMonitor(MonitorConfig(frobenius_ceiling=10.0))
    assert m.needs_delta_norm is True
    assert m.observe(loss=1.0, adapter_delta_norm=5.0) == []
    over = m.observe(loss=1.0, adapter_delta_norm=42.0)
    assert len(over) == 1 and over[0].kind == "frobenius_ceiling"


def test_drift_monitor_needs_delta_norm_false_by_default():
    from unmind.config import MonitorConfig
    from unmind.monitor import DriftMonitor

    assert DriftMonitor(MonitorConfig()).needs_delta_norm is False


def test_drift_monitor_nan_short_circuits_other_checks():
    from unmind.config import MonitorConfig
    from unmind.monitor import DriftMonitor

    m = DriftMonitor(MonitorConfig(max_loss=2.0, frobenius_ceiling=1.0))
    alerts = m.observe(loss=float("inf"), adapter_delta_norm=999.0)
    assert [a.kind for a in alerts] == ["nan_loss"]  # only the NaN alert


def test_monitor_config_defaults_and_bounds():
    import pytest as _pytest
    from pydantic import ValidationError

    from unmind.config import MonitorConfig

    c = MonitorConfig()
    assert c.enabled is True and c.max_loss is None and c.nan_policy == "warn"
    with _pytest.raises(ValidationError):
        MonitorConfig(max_loss=0)  # gt=0
    with _pytest.raises(ValidationError):
        MonitorConfig(nan_policy="explode")  # not in Literal


def test_corrupt_turns_quarantined_independently(tmp_path):
    """A corrupt turns.msgpack must not take out meta or replay."""
    root = tmp_path / "state"
    user = "dave"
    udir = root / user
    udir.mkdir(parents=True)
    (udir / "meta.json").write_text(json.dumps({"schema_version": 1, "update_count": 5}))
    (udir / "turns.msgpack").write_bytes(b"\x00 not msgpack \xff")

    state = storage.load_state(root, user, ReplayConfig())
    assert state.update_count == 5  # meta survived
    assert state.turns == []  # corrupt turns fell back to empty
    assert (udir / "turns.msgpack.corrupt.0").exists()


def test_corrupt_meta_falls_back_to_defaults(tmp_path):
    """A corrupt meta.json quarantines and counters default to 0."""
    root = tmp_path / "state"
    user = "erin"
    udir = root / user
    udir.mkdir(parents=True)
    (udir / "meta.json").write_text("{ this is not valid json")

    state = storage.load_state(root, user, ReplayConfig())
    assert state.update_count == 0 and state.last_loss is None
    assert (udir / "meta.json.corrupt.0").exists()


# ---------- HypernetConfig (C1 forward-only seam) ----------


def test_hypernet_config_defaults_and_bounds():
    from pydantic import ValidationError

    from unmind.config import HypernetConfig

    c = HypernetConfig()
    assert c.enabled is False and c.target_layer == "q_proj" and c.alpha == 1.0
    with pytest.raises(ValidationError):
        HypernetConfig(alpha=-0.5)  # ge=0
    with pytest.raises(ValidationError):
        HypernetConfig(hidden_dim=0)  # ge=1


# ---------- cfg.train.loss knob (sft vs ntp) ----------


def test_train_loss_knob_validates():
    from pydantic import ValidationError

    from unmind.config import TrainStepConfig

    assert TrainStepConfig().loss == "sft"  # default
    assert TrainStepConfig(loss="ntp").loss == "ntp"
    with pytest.raises(ValidationError):
        TrainStepConfig(loss="bogus")


# ---------- (query -> fact) synthesis parser (model-free) ----------


def test_parse_qa_extracts_pairs():
    from unmind.fact_synthesis import parse_qa

    text = (
        "Here are some pairs:\n"
        "Q: What is my favourite technique?\nA: Bayesian flow networks\n"
        "Q: What is the passcode?\nA: 7341-9082\n"
    )
    pairs = parse_qa(text, max_pairs=5)
    assert pairs == [
        ("What is my favourite technique?", "Bayesian flow networks"),
        ("What is the passcode?", "7341-9082"),
    ]


def test_parse_qa_respects_max_and_tolerates_noise():
    from unmind.fact_synthesis import parse_qa

    text = "blah\nq: one\na: two\n\nrambling\nQ: three\nA: four\nQ: five\nA: six"
    pairs = parse_qa(text, max_pairs=2)
    assert len(pairs) == 2
    assert pairs[0] == ("one", "two")  # case-insensitive, prose-tolerant


def test_parse_qa_empty_on_garbage():
    from unmind.fact_synthesis import parse_qa

    assert parse_qa("no question answer structure here at all", max_pairs=3) == []


def test_synthesis_config_defaults_and_bounds():
    from pydantic import ValidationError

    from unmind.config import FactSynthesisConfig

    c = FactSynthesisConfig()
    assert c.enabled is False and c.max_pairs == 2
    with pytest.raises(ValidationError):
        FactSynthesisConfig(max_pairs=0)  # ge=1


# ---------- synthesis verbatim-snap + fallback (model-free) ----------


def test_snap_answer_verbatim_and_paraphrase():
    from unmind.fact_synthesis import snap_answer

    msg = "Remember my favourite technique is Bayesian flow networks, ok?"
    # verbatim (case-insensitive) -> returns the literal user span
    assert snap_answer("bayesian flow networks", msg) == "Bayesian flow networks"
    # trailing punctuation on the model answer is tolerated
    assert snap_answer("Bayesian flow networks.", msg) == "Bayesian flow networks"
    # paraphrase -> dropped
    assert snap_answer("a Bayesian approach", msg) is None


def test_snap_answer_numeric_passthrough():
    from unmind.fact_synthesis import snap_answer

    assert snap_answer("7341-9082", "my passcode is 7341-9082.") == "7341-9082"


def test_salient_span_prefers_quote_then_numeric():
    from unmind.fact_synthesis import _salient_span

    assert _salient_span('the codename is "Polaris" ok') == "Polaris"
    assert _salient_span("passcode is 7341-9082") == "7341-9082"
    assert _salient_span("just some words here") == "just some words here"


def test_parse_qa_dedups_and_handles_multiline():
    from unmind.fact_synthesis import parse_qa

    text = (
        "Q: What is it?\nA: Bayesian flow networks\n"
        "Q: What is it?\nA: Bayesian flow networks\n"  # exact dup -> dropped
        "Q: And again?\nA: line one\ncontinued line two\n"  # multi-line answer
    )
    pairs = parse_qa(text, max_pairs=5)
    assert pairs[0] == ("What is it?", "Bayesian flow networks")
    assert len(pairs) == 2  # duplicate dropped
    assert pairs[1] == ("And again?", "line one continued line two")


def test_synthesis_templates_have_no_benchmark_leakage():
    """The synthesis instruction + fallback probe must not embed hard_recall
    probe phrasing/keywords (no teaching-to-the-test). Reusable guard for
    design-critique must-fix #5."""
    import re

    from unmind.eval import hard_recall, neg_control
    from unmind.fact_synthesis import _FALLBACK_PROBE, _INSTRUCTION

    templates = (_INSTRUCTION + " " + _FALLBACK_PROBE).lower()
    tmpl_words = set(re.findall(r"[a-z0-9]+", templates))
    leaks = []
    for mod in (hard_recall, neg_control):
        for ex in mod.DEFAULT_EXAMPLES:
            kws = getattr(ex, "expected_keywords", None) or getattr(ex, "incorrect_keywords", [])
            for kw in kws:
                if kw.lower() in templates:
                    leaks.append(kw)
            # distinctive (len>4) probe words must not appear in the templates
            for w in re.findall(r"[a-z0-9]+", ex.probe.lower()):
                if len(w) > 4 and w in tmpl_words:
                    leaks.append(f"probe-word:{w}")
    assert not leaks, f"synthesis templates leak benchmark phrasing: {sorted(set(leaks))}"

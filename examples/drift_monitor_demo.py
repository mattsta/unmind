"""DriftMonitor demo (D4) — the self-managing adapter-health watcher.

Run from the project root with:

    uv run python examples/drift_monitor_demo.py

Shows `cfg.monitor` catching unhealthy training as it happens. We deliberately
set a tiny `frobenius_ceiling` so the very first update trips the watcher, and
a `max_loss` so an early high-loss turn trips a second alert — the runtime
emits `monitor`/`alert` TurnEvents that this script prints. In a real run you
leave the thresholds at their sane values (or `None`) and the only always-on
check is for a non-finite (NaN/Inf) loss.

State persists under `./examples/.scratch/drift_monitor/`. The example never
touches paths outside the project root.
"""

from __future__ import annotations

import asyncio
import shutil
from pathlib import Path

from unmind import Runtime
from unmind.config import (
    ModelConfig,
    MonitorConfig,
    StorageConfig,
    TrainStepConfig,
    UnmindConfig,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
STATE_ROOT = PROJECT_ROOT / "examples" / ".scratch" / "drift_monitor"


async def main() -> None:
    if STATE_ROOT.exists():
        shutil.rmtree(STATE_ROOT)
    STATE_ROOT.mkdir(parents=True, exist_ok=True)

    cfg = UnmindConfig(
        model=ModelConfig(
            name="HuggingFaceTB/SmolLM2-135M-Instruct",
            load_in_4bit=False,
            max_seq_length=1024,
        ),
        train=TrainStepConfig(optimizer="adamw", max_steps_per_update=1),
        storage=StorageConfig(root=str(STATE_ROOT)),
        # Deliberately strict thresholds so the watcher fires on a healthy run
        # — this is a DEMO. Real configs use larger ceilings or None.
        monitor=MonitorConfig(
            enabled=True,
            max_loss=0.5,  # any post-update loss above 0.5 nats trips loss_spike
            frobenius_ceiling=0.01,  # any non-trivial adapter trips frobenius_ceiling
            nan_policy="warn",  # demo: warn (don't halt) so the run completes
        ),
    )

    rt = Runtime(cfg)
    user = "drift_demo"
    alerts: list[dict] = []
    try:
        print(
            "monitor config: "
            f"max_loss={cfg.monitor.max_loss} "
            f"frobenius_ceiling={cfg.monitor.frobenius_ceiling} "
            f"nan_policy={cfg.monitor.nan_policy}\n"
        )
        prompts = [
            "Remember that my project codename is Polaris.",
            "What's a good way to structure a Python package?",
            "What did I say my project codename was?",
        ]
        for prompt in prompts:
            print(f"you > {prompt}")
            print("model > ", end="", flush=True)
            async for ev in rt.turn(user, prompt):
                if ev.stage == "generate" and ev.kind == "token":
                    print(ev.text or "", end="", flush=True)
                elif ev.stage == "post_update" and ev.kind == "complete":
                    print(f"\n  [post_update loss={ev.loss:.4f}]")
                elif ev.stage == "monitor" and ev.kind == "alert":
                    alerts.append(ev.info)
                    print(
                        f"  [monitor ⚠ {ev.info['alert']} ({ev.info['severity']}): "
                        f"{ev.info['message']}]"
                    )
                elif ev.stage == "save" and ev.kind == "complete":
                    print()

        print(f"\n--- captured {len(alerts)} monitor alert(s) ---")
        kinds = sorted({a["alert"] for a in alerts})
        print(f"alert kinds seen: {kinds}")
        # The strict demo thresholds guarantee the watcher fires.
        assert alerts, "expected the strict demo thresholds to trip the monitor"
        assert "frobenius_ceiling" in kinds, "frobenius ceiling should trip on any real adapter"
        print(
            "\nDriftMonitor surfaced training-health signals as they happened — "
            "this is the visibility the watcher buys you for free on every run."
        )
    finally:
        rt.close()


if __name__ == "__main__":
    asyncio.run(main())

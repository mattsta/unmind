"""DriftMonitor — a self-managing adapter-health watcher (D-tier).

Continuous TTT can silently destabilise: an all-masked batch yields a NaN
loss, an LR that's too high makes the adapter's Frobenius norm run away, or
the loss spikes and stays high. None of these surface until generations
degrade. `DriftMonitor` turns each into an explicit signal.

Design (mirrors the project's other interfaces):

  - A pure observer. `observe(...)` takes already-computed numbers (loss, an
    optional adapter delta-norm) and returns a list of `DriftAlert`. It owns
    NO torch/peft handles and does no I/O — the runtime feeds it observations
    and forwards the alerts as `monitor`/`alert` TurnEvents.
  - All thresholds + the NaN response live in one `MonitorConfig`. Adding a
    new health signal is a method here, not an `if` scattered in the loop.
  - Config-gated: `cfg.monitor.enabled` (default True). Only the free NaN/Inf
    check runs until a threshold is set, so it's safe + quiet by default.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

from .config import MonitorConfig

AlertKind = Literal["nan_loss", "loss_spike", "frobenius_ceiling"]
Severity = Literal["warning", "critical"]


@dataclass(slots=True)
class DriftAlert:
    kind: AlertKind
    severity: Severity
    message: str
    value: float | None = None
    threshold: float | None = None
    update_count: int | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "alert": self.kind,
            "severity": self.severity,
            "message": self.message,
            "value": self.value,
            "threshold": self.threshold,
            "update_count": self.update_count,
        }


class DriftMonitor:
    """Watches per-update health signals against `MonitorConfig` thresholds."""

    def __init__(self, cfg: MonitorConfig):
        self.cfg = cfg

    @property
    def needs_delta_norm(self) -> bool:
        """Whether `observe` will use an adapter delta-norm — lets the runtime
        skip the (small but non-zero) norm computation when no ceiling is set."""
        return self.cfg.frobenius_ceiling is not None

    def observe(
        self,
        *,
        loss: float | None,
        adapter_delta_norm: float | None = None,
        update_count: int | None = None,
    ) -> list[DriftAlert]:
        """Return health alerts for one update. Empty when everything is fine."""
        alerts: list[DriftAlert] = []

        if loss is not None and (math.isnan(loss) or math.isinf(loss)):
            alerts.append(
                DriftAlert(
                    kind="nan_loss",
                    severity="critical",
                    message=(
                        "non-finite loss (NaN/Inf) — the adapter step is garbage "
                        "(empty/all-masked batch, LR too high, or 4-bit base without qlora)."
                    ),
                    value=loss,
                    update_count=update_count,
                )
            )
            # A non-finite loss makes every other numeric check meaningless.
            return alerts

        if self.cfg.max_loss is not None and loss is not None and loss > self.cfg.max_loss:
            alerts.append(
                DriftAlert(
                    kind="loss_spike",
                    severity="warning",
                    message=f"loss {loss:.4f} exceeds max_loss {self.cfg.max_loss:.4f}",
                    value=loss,
                    threshold=self.cfg.max_loss,
                    update_count=update_count,
                )
            )

        if (
            self.cfg.frobenius_ceiling is not None
            and adapter_delta_norm is not None
            and adapter_delta_norm > self.cfg.frobenius_ceiling
        ):
            alerts.append(
                DriftAlert(
                    kind="frobenius_ceiling",
                    severity="warning",
                    message=(
                        f"adapter Frobenius norm {adapter_delta_norm:.2f} exceeds ceiling "
                        f"{self.cfg.frobenius_ceiling:.2f} — possible instability/over-drift."
                    ),
                    value=adapter_delta_norm,
                    threshold=self.cfg.frobenius_ceiling,
                    update_count=update_count,
                )
            )

        return alerts

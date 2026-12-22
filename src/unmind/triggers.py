"""Update-policy triggers — decide whether a turn produces an update.

Triggers are pure functions of (state, surprise). They do not consume the model
or tokenizer; the runtime computes `surprise` and passes it in.
"""

from dataclasses import dataclass
from typing import Protocol

from .config import TriggerConfig
from .state import UserState


class Trigger(Protocol):
    def __call__(self, state: UserState, surprise: float | None = None) -> bool: ...


def always(state: UserState, surprise: float | None = None) -> bool:
    return True


def never(state: UserState, surprise: float | None = None) -> bool:
    return False


@dataclass(slots=True)
class EveryN:
    n: int

    def __call__(self, state: UserState, surprise: float | None = None) -> bool:
        return state.update_count % max(self.n, 1) == 0


@dataclass(slots=True)
class Surprise:
    """Fire only when generation perplexity exceeds the threshold (nats/token).

    Use case: "the model was surprised by what came out — that's worth
    learning from." Pairs with high-novelty turns. Implements the original
    "surprise-gated update".
    """

    threshold: float

    def __call__(self, state: UserState, surprise: float | None = None) -> bool:
        return surprise is not None and surprise >= self.threshold


@dataclass(slots=True)
class Confidence:
    """Fire only when generation surprise is BELOW a threshold (nats/token).

    Verifier-gated post-update. The motivating concern:
    continuous TTT can bake hallucinations into the adapter. A hallucinated
    response is, by construction, one where the model assigned low
    probability to the tokens it ended up emitting (it grasped at
    low-prior options). That manifests as HIGH surprise at generation time.

    `Confidence` filters on the inverse: only consolidate turns where the
    model emitted high-probability tokens — the parts it already "knew"
    well enough to commit to weights. The threshold is `nats/token`; lower
    means stricter (fires only on very confident responses). A reasonable
    default is around the model's perplexity-1 mark — for SmolLM2-class
    instruct models that sits roughly at 0.5 to 1.5 nats/token on coherent
    English. Tune empirically against `neg_control` results.
    """

    threshold: float

    def __call__(self, state: UserState, surprise: float | None = None) -> bool:
        return surprise is not None and surprise <= self.threshold


def from_config(cfg: TriggerConfig, mode: str) -> Trigger:
    """Build the trigger for either pre-update or post-update."""
    if mode not in ("pre", "post"):
        raise ValueError(f"mode must be 'pre' or 'post', got {mode!r}")
    spec = cfg.pre if mode == "pre" else cfg.post
    match spec:
        case "never":
            return never
        case "always":
            return always
        case "every_n":
            return EveryN(cfg.every_n)
        case "surprise":
            return Surprise(cfg.surprise_threshold)
        case "confidence":
            return Confidence(cfg.confidence_threshold)
    raise ValueError(f"unknown trigger {spec!r}")

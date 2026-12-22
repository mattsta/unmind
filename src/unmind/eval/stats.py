"""Paired statistics for on/off benchmark comparisons.

Seeds of one example share its wording and difficulty, so they are not
independent samples. Everything here averages seeds within an example first and
treats EXAMPLES as the unit of evidence.
"""

from __future__ import annotations

import itertools
import math
import random
from collections import defaultdict
from dataclasses import asdict, dataclass

_EXACT_LIMIT = 16  # 2**16 sign patterns; beyond this, sample


@dataclass(frozen=True)
class Comparison:
    """`on - off`, over examples where both arms produced a valid score."""

    n_examples: int  # examples with at least one valid pair
    n_pairs: int  # valid (example, seed) pairs
    n_total: int  # pairs attempted
    mean_off: float
    mean_on: float
    delta: float
    ci_low: float  # 95% bootstrap interval over examples
    ci_high: float
    p_value: float  # two-sided sign-flip permutation test

    def as_dict(self) -> dict:
        return asdict(self)


def compare(pairs: list[tuple[str, float, float]], *, n_total: int | None = None) -> Comparison:
    """Compare arms given valid `(example, off, on)` scores, one per seed."""
    by_example: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for example, off, on in pairs:
        by_example[example].append((off, on))
    total = len(pairs) if n_total is None else n_total
    if not by_example:
        nan = math.nan
        return Comparison(0, 0, total, nan, nan, nan, nan, nan, nan)

    offs = [_mean([p[0] for p in ps]) for ps in by_example.values()]
    ons = [_mean([p[1] for p in ps]) for ps in by_example.values()]
    deltas = [b - a for a, b in zip(offs, ons, strict=True)]
    low, high = _bootstrap_ci(deltas)
    return Comparison(
        n_examples=len(deltas),
        n_pairs=len(pairs),
        n_total=total,
        mean_off=_mean(offs),
        mean_on=_mean(ons),
        delta=_mean(deltas),
        ci_low=low,
        ci_high=high,
        p_value=_sign_flip_p(deltas),
    )


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs)


def _bootstrap_ci(deltas: list[float], draws: int = 5000) -> tuple[float, float]:
    rng = random.Random(0)
    means = sorted(_mean(rng.choices(deltas, k=len(deltas))) for _ in range(draws))
    return means[int(0.025 * draws)], means[int(0.975 * draws) - 1]


def _sign_flip_p(deltas: list[float], draws: int = 20000) -> float:
    """P(|sum| at least this large) if on/off labels were interchangeable.

    With n examples the smallest possible value is 2 / 2**n, so three examples
    can never give p < 0.25 however large the effect.
    """
    observed = abs(sum(deltas)) - 1e-12
    if len(deltas) <= _EXACT_LIMIT:
        flips = itertools.product((1, -1), repeat=len(deltas))
        hits = [abs(sum(s * d for s, d in zip(f, deltas, strict=True))) >= observed for f in flips]
        return sum(hits) / len(hits)
    rng = random.Random(0)
    hits_n = sum(
        abs(sum(rng.choice((1, -1)) * d for d in deltas)) >= observed for _ in range(draws)
    )
    return (hits_n + 1) / (draws + 1)

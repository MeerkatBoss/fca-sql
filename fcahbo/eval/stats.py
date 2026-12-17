"""Paired bootstrap over test queries (proposal: 10,000 resamples, 95% interval).

The statistic compares two policies A and B that ran on the same test queries:

    delta = (T_B - T_A) / T_def = boost(A) - boost(B)

per split, averaged over splits (and seeds), which is how family results are
reported. Resampling is stratified: queries are drawn with replacement within
each split, the per-split delta is recomputed, and the mean over splits forms
one bootstrap replicate. With B = the default plan, delta is A's E2E boost.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BootstrapResult:
    estimate: float
    low: float
    high: float
    resamples: int
    strata: int
    queries: int

    @property
    def excludes_zero(self) -> bool:
        return self.low > 0 or self.high < 0

    def text(self, digits: int = 1) -> str:
        """Percent with interval, e.g. '+3.1 [+0.4, +5.9]'."""
        f = f"{{:+.{digits}f}}"
        return f"{f.format(100 * self.estimate)} [{f.format(100 * self.low)}, {f.format(100 * self.high)}]"


def paired_bootstrap(
    strata: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]],
    resamples: int = 10_000,
    confidence: float = 0.95,
    seed: int = 0,
) -> BootstrapResult:
    """strata: per split, aligned per-query arrays (cost_a, cost_b, cost_default)."""
    if not strata:
        raise ValueError("No strata")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be in (0, 1)")

    rng = np.random.default_rng(seed)
    estimates = np.empty(len(strata))
    replicates = np.zeros(resamples)
    total = 0

    for i, (a, b, default) in enumerate(strata):
        a, b, default = (np.asarray(x, dtype=float) for x in (a, b, default))
        if not (len(a) == len(b) == len(default)) or len(a) == 0:
            raise ValueError("Each stratum needs equally long, non-empty arrays")
        if (default <= 0).any():
            raise ValueError("Default costs must be positive")

        estimates[i] = (b.sum() - a.sum()) / default.sum()

        index = rng.integers(0, len(a), size=(resamples, len(a)))
        replicates += (b[index].sum(axis=1) - a[index].sum(axis=1)) / default[index].sum(axis=1)
        total += len(a)

    replicates /= len(strata)
    tail = (1 - confidence) / 2
    low, high = np.quantile(replicates, [tail, 1 - tail])

    return BootstrapResult(
        estimate=float(estimates.mean()),
        low=float(low),
        high=float(high),
        resamples=resamples,
        strata=len(strata),
        queries=total,
    )

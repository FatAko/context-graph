"""Numbers with what they rest on: percentiles, and intervals for proportions.

A share alone hides how many cases it was counted on. Every proportion the
evaluation reports therefore travels as ``proportion`` builds it: the count, the
denominator and a 95 % interval.
"""

from __future__ import annotations

import math
import random
import statistics
from collections.abc import Sequence

#: Two-sided 95 % quantile of the standard normal distribution.
Z95 = 1.959963984540054
BOOTSTRAP_RESAMPLES = 2000


def percentile(values: Sequence[float], share: float) -> float:
    """The value at a share of the sorted values (nearest rank); 0.0 for no values."""
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round(share * (len(ordered) - 1)))]


def spread(values: Sequence[float], digits: int = 2) -> dict:
    """Median, 95th percentile and maximum of a series of timings, as they go into a result."""
    if not values:
        return {"n": 0, "p50": 0.0, "p95": 0.0, "max": 0.0}
    return {
        "n": len(values),
        "p50": round(statistics.median(values), digits),
        "p95": round(percentile(values, 0.95), digits),
        "max": round(max(values), digits),
    }


def wilson(count: int, of: int, z: float = Z95) -> tuple[float, float]:
    """Wilson score interval of a proportion. Unlike the normal approximation it stays
    inside 0..1 and has a width at 0 % and 100 %. Nothing counted says nothing: (0, 1)."""
    if of <= 0:
        return (0.0, 1.0)
    share = count / of
    scale = 1 + z * z / of
    centre = share + z * z / (2 * of)
    half = z * math.sqrt(share * (1 - share) / of + z * z / (4 * of * of))
    return (max(0.0, (centre - half) / scale), min(1.0, (centre + half) / scale))


def proportion(count: int, of: int) -> dict:
    """A proportion as it goes into a result file. ``share`` is None if nothing was counted."""
    low, high = wilson(count, of)
    return {"count": count, "of": of, "share": count / of if of else None, "ci95": [low, high]}


def bootstrap(
    units: Sequence[tuple[int, int]], rng: random.Random, resamples: int = BOOTSTRAP_RESAMPLES
) -> tuple[float, float]:
    """95 % interval of ``sum(hits) / sum(cases)`` when whole units are drawn again.

    ``units`` holds (hits, cases) per task or prompt. Cases of one unit share that unit's
    fate - the rules of one task are followed or broken together - so the units are what
    is resampled, not the single cases.
    """
    if not units:
        return (0.0, 1.0)
    shares = []
    for _ in range(resamples):
        sample = [rng.choice(units) for _ in units]
        cases = sum(of for _, of in sample)
        shares.append(sum(hits for hits, _ in sample) / cases if cases else 0.0)
    shares.sort()
    return (shares[int(0.025 * resamples)], shares[int(0.975 * resamples)])

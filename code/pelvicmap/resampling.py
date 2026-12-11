from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass

import numpy as np

from .discrimination import Ints, TerritoryScores


@dataclass(frozen=True)
class Interval:
    estimate: float | None
    low: float | None
    high: float | None
    valid: int
    attempted: int


def cluster_indices(
    patients: Sequence[str], replicates: int, seed: int
) -> Iterator[Ints]:
    if not patients or replicates < 1:
        raise ValueError("Patient codes and resamples are required")
    positions: dict[str, list[int]] = {}
    for i, p in enumerate(patients):
        positions.setdefault(p, []).append(i)
    blocks = [np.asarray(positions[p], dtype=np.int64) for p in sorted(positions)]
    generator = np.random.default_rng(seed)
    for _ in range(replicates):
        draw = generator.integers(len(blocks), size=len(blocks))
        yield np.concatenate([blocks[i] for i in draw])


def percentile(
    estimate: float | None, values: Sequence[float], attempted: int, level: float = 0.95
) -> Interval:
    if not 0 < level < 1 or len(values) > attempted:
        raise ValueError("Invalid confidence interval request")
    if estimate is None or not values:
        return Interval(estimate, None, None, len(values), attempted)
    tail = (1 - level) / 2
    low, high = np.quantile(values, (tail, 1 - tail))
    return Interval(estimate, float(low), float(high), len(values), attempted)


def bootstrap(
    patients: Sequence[str],
    statistic: Callable[[Ints], float | None],
    replicates: int = 2000,
    seed: int = 193,
) -> Interval:
    estimate = statistic(np.arange(len(patients), dtype=np.int64))
    values = []
    for draw in cluster_indices(patients, replicates, seed):
        stat = statistic(draw)
        if stat is not None:
            if not np.isfinite(stat):
                raise ValueError("A defined bootstrap statistic must be finite")
            values.append(stat)
    return percentile(estimate, values, replicates)


def compare_areas(
    a: TerritoryScores,
    b: TerritoryScores,
    patients: Sequence[str],
    replicates: int = 2000,
    seed: int = 193,
) -> Interval:
    if (
        not np.array_equal(a.truth, b.truth)
        or not np.array_equal(a.valid, b.valid)
        or len(a.truth) != len(patients)
    ):
        raise ValueError("Paired comparison requires aligned outcomes and patients")

    def difference(index: Ints) -> float | None:
        first = a.subset(index).macro()
        second = b.subset(index).macro()
        if first is None or second is None:
            return None
        return 100 * (first - second)

    return bootstrap(patients, difference, replicates, seed)


def noninferior(difference_pp: Interval, margin_pp: float = 2.5) -> bool | None:
    if margin_pp <= 0:
        raise ValueError("Positive margin required")
    return None if difference_pp.low is None else difference_pp.low > -margin_pp


def primary_criteria(
    development: Interval, prospective: float | None
) -> dict[str, bool | None]:
    est = development.estimate
    low = development.low
    return {
        "development_area": None if est is None else est >= 0.86,
        "development_lower_limit": None if low is None else low > 0.80,
        "prospective_gap": (
            None
            if est is None or prospective is None
            else abs(est - prospective) <= 0.03 + 1e-12
        ),
    }

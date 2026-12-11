from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike

from .discrimination import Counts, TerritoryScores, indicators, probabilities, ratio

if TYPE_CHECKING:
    from .scorecards import Series


@dataclass(frozen=True)
class Population:
    observations: int
    positives: int
    missed: int
    false_alerts: int
    correct_named: int
    named_reference: int

    def measures(self) -> dict[str, object]:
        return {
            **asdict(self),
            "miss_per_positive": ratio(self.missed, self.positives),
            "miss_per_limb": ratio(self.missed, self.observations),
            "false_alerts_per_negative": ratio(
                self.false_alerts, self.observations - self.positives
            ),
            "named_top_one": ratio(self.correct_named, self.named_reference),
        }


def population(series: Series, mask: ArrayLike, binary_threshold: float) -> Population:
    retained = indicators(mask)
    probabilities(binary_threshold)
    if retained.shape != series.positive.shape:
        raise ValueError("Selective mask and limb outcomes must align")
    y = series.positive[retained]
    binary = series.presence[retained] >= binary_threshold
    count = Counts.measure(y, binary)
    named = series.named.truth[retained]
    top = series.named.scores[retained].argmax(axis=1)
    correct = named[np.arange(len(top)), top]
    return Population(
        len(y),
        int(y.sum()),
        count.false_negative,
        count.false_positive,
        int(correct.sum()),
        int(np.sum(named.any(axis=1))),
    )


def learned_flag_report(
    series: Series, flag_cut: float, binary_threshold: float = 0.31
) -> dict[str, object]:
    probabilities([flag_cut, binary_threshold])
    rates = np.asarray([c.abstention for c in series.cards])
    declined = rates >= flag_cut
    a = population(series, declined, binary_threshold)
    b = population(series, ~declined, binary_threshold)
    return {
        "auxiliary_flag_cut": flag_cut,
        "binary_presence_cut": binary_threshold,
        "eligible_scored_limbs": len(rates),
        "abstention_rate": float(declined.mean()),
        "flagged": a.measures(),
        "answered": b.measures(),
    }


@dataclass(frozen=True)
class CoveragePoint:
    max_uncertainty: float
    answered_limbs: int
    coverage: float
    named_denominator: int
    named_errors: int
    named_risk: float | None
    binary_errors: int
    binary_risk: float


def empirical_risk_coverage(
    series: Series, binary_threshold: float = 0.31
) -> list[CoveragePoint]:
    probabilities(binary_threshold)
    order = sorted(range(len(series.cards)), key=lambda i: series.cards[i].abstention)
    result = []
    named_count = 0
    named_errors = 0
    presence_errors = 0
    for pos, i in enumerate(order):
        card = series.cards[i]
        truth = series.named.truth[i]
        if truth.any():
            named_count += 1
            named_errors += int(not truth[np.argmax(card.territory)])
        presence_errors += int(
            (card.any_point >= binary_threshold) != bool(card.points)
        )
        answered = pos + 1
        if (
            answered == len(order)
            or card.abstention != series.cards[order[answered]].abstention
        ):
            result.append(
                CoveragePoint(
                    card.abstention,
                    answered,
                    answered / len(order),
                    named_count,
                    named_errors,
                    ratio(named_errors, named_count),
                    presence_errors,
                    presence_errors / answered,
                )
            )
    return result


def integrated_selective_risk(points: Sequence[CoveragePoint]) -> float:
    if not points:
        raise ValueError("At least one attainable coverage point is required")
    previous = 0.0
    weighted = 0.0
    for point in points:
        if not previous < point.coverage <= 1 or not 0 <= point.binary_risk <= 1:
            raise ValueError("Invalid or unordered coverage grid")
        weighted += (point.coverage - previous) * point.binary_risk
        previous = point.coverage
    if previous != 1.0:
        raise ValueError("Full coverage must be observed")
    return weighted


def labelled_f1(scores: TerritoryScores, threshold: float) -> dict[str, object]:
    probabilities(threshold)
    counts = scores.counts(threshold)
    by_class = [row.measures()["f1"] for row in counts]
    positives = [row.true_positive + row.false_negative for row in counts]
    known = [x for x in by_class if x is not None]
    totals = Counts(
        sum(c.true_positive for c in counts),
        sum(c.false_positive for c in counts),
        sum(c.true_negative for c in counts),
        sum(c.false_negative for c in counts),
    )
    sum_support = sum(positives)
    weighted_sum = sum(
        value * n
        for value, n in zip(by_class, positives, strict=True)
        if value is not None
    )
    return {
        "per_territory": by_class,
        "reference_support": positives,
        "strict_macro": sum(known) / 6 if len(known) == 6 else None,
        "estimable_class_mean": sum(known) / len(known) if known else None,
        "micro": totals.measures()["f1"],
        "support_weighted": ratio(weighted_sum, sum_support),
    }


def paired_error_cells(
    truth: ArrayLike, first: ArrayLike, second: ArrayLike
) -> dict[str, int]:
    y = indicators(truth)
    a, b = indicators(first), indicators(second)
    if y.ndim != 1 or y.shape != a.shape or y.shape != b.shape:
        raise ValueError("Paired errors require aligned outcomes and decisions")
    left, right = a == y, b == y
    return {
        "both_correct": int(np.sum(left & right)),
        "only_first_correct": int(np.sum(left & ~right)),
        "only_second_correct": int(np.sum(~left & right)),
        "both_wrong": int(np.sum(~left & ~right)),
    }

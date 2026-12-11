from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict
from typing import TYPE_CHECKING

import numpy as np

from .discrimination import Counts, Floats, Ints, ratio
from .resampling import cluster_indices, percentile

if TYPE_CHECKING:
    from .scorecards import Series


class EndpointFamily:
    def __init__(self, series: Series, threshold: float) -> None:
        if not 0 <= threshold <= 1:
            raise ValueError("Cutoff must be a probability")
        self.series = series
        self.alert = series.presence >= threshold
        self.top = series.named.scores.argmax(axis=1)
        self.point_counts = np.zeros((len(series.cards), 6), dtype=np.int64)
        self.unknown = np.zeros(len(series.cards), dtype=np.int64)
        for i, card in enumerate(series.cards):
            for point in card.points:
                if point is None:
                    self.unknown[i] += 1
                else:
                    self.point_counts[i, point] += 1
        self.named_count = self.point_counts.sum(axis=1)
        self.named_correct = self.point_counts[np.arange(len(self.top)), self.top]
        self.limb_hit = self.named_correct > 0

    def point_outcomes(self, index: Ints) -> tuple[Ints, Ints, Ints]:
        reference = self.point_counts[index].sum(axis=0)
        predicted = np.zeros(6, dtype=np.int64)
        correct = np.zeros(6, dtype=np.int64)
        np.add.at(predicted, self.top[index], self.named_count[index])
        np.add.at(correct, self.top[index], self.named_correct[index])
        return reference, predicted, correct

    def binary_values(self, index: Ints) -> dict[str, float | None]:
        outcomes = Counts.measure(self.series.positive[index], self.alert[index])
        return {f"limb/{key}": value for key, value in outcomes.measures().items()}

    def point_values(self, index: Ints) -> dict[str, float | None]:
        from .anatomy import TERRITORIES

        reference, predicted, correct = self.point_outcomes(index)
        result = {}
        for j, territory in enumerate(TERRITORIES):
            true_pos = int(correct[j])
            named = int(reference[j])
            called = int(predicted[j])
            stem = "point/" + territory.value
            result[stem + "/sensitivity"] = ratio(true_pos, named)
            result[stem + "/ppv"] = ratio(true_pos, called)
            result[stem + "/f1"] = ratio(2 * true_pos, named + called)
        total_named = int(reference.sum())
        unknown = int(self.unknown[index].sum())
        result["point/indeterminate_share"] = ratio(unknown, unknown + total_named)
        result["point/top_one_agreement"] = ratio(int(correct.sum()), total_named)
        result["limb/top_one_any_named_reference"] = ratio(
            int(self.limb_hit[index].sum()), int((self.named_count[index] > 0).sum())
        )
        return result

    def values(self, index: Ints) -> dict[str, float | None]:
        return self.binary_values(index) | self.point_values(index)

    def intervals(
        self, replicates: int, seed: int = 193
    ) -> dict[str, dict[str, float | int | None]]:
        all_rows = np.arange(len(self.series.cards), dtype=np.int64)
        centre = self.values(all_rows)
        values: dict[str, list[float]] = defaultdict(list)
        for indices in cluster_indices(self.series.patients, replicates, seed):
            for endpoint, value in self.values(indices).items():
                if value is not None:
                    values[endpoint].append(value)
        result = {}
        for endpoint, estimate in centre.items():
            ci = percentile(estimate, values[endpoint], replicates)
            result[endpoint] = asdict(ci)
        return result


def score_discordance(first: Series, second: Series) -> dict[str, object]:
    lookup = {c.limb: c for c in second.cards}
    if set(lookup) != {c.limb for c in first.cards}:
        raise ValueError("Rank comparison requires matching limbs")
    positive_wins = negative_wins = ties = 0
    ref_named = 0
    by_route: dict[int, list[float]] = defaultdict(list)
    for a in first.cards:
        b = lookup[a.limb]
        if (a.patient, a.points) != (b.patient, b.points):
            raise ValueError("Paired score differences require matching references")
        named = {v for v in a.points if v is not None}
        if not named:
            continue
        ref_named += 1
        left = np.asarray(a.territory)
        right = np.asarray(b.territory)

        def first_relevant_rank(probs: Floats) -> int:
            best = max(probs[j] for j in named)
            return 1 + int((probs > best).sum())

        left_rank, right_rank = first_relevant_rank(left), first_relevant_rank(right)
        if left_rank < right_rank:
            positive_wins += 1
        elif left_rank > right_rank:
            negative_wins += 1
        else:
            ties += 1
        for j in named:
            by_route[j].append(float(left[j] - right[j]))
    return {
        "named_limbs": ref_named,
        "first_ranks_reference_earlier": positive_wins,
        "second_ranks_reference_earlier": negative_wins,
        "equal_best_reference_rank": ties,
        "mean_probability_difference_for_reference": {
            str(j): float(np.mean(d)) for j, d in sorted(by_route.items())
        },
    }

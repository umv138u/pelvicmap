from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

Floats = NDArray[np.float64]
Bools = NDArray[np.bool_]
Ints = NDArray[np.int64]


def probabilities(values: ArrayLike) -> Floats:
    array = np.asarray(values, dtype=float)
    if not np.all(np.isfinite(array)) or np.any((array < 0) | (array > 1)):
        raise ValueError("Expected finite probabilities in the unit interval")
    return array


def indicators(values: ArrayLike) -> Bools:
    array = np.asarray(values)
    if not np.all((array == 0) | (array == 1)):
        raise ValueError("Expected binary indicators")
    return array.astype(bool)


def paired(y: ArrayLike, p: ArrayLike) -> tuple[Bools, Floats]:
    truth = indicators(y)
    score = probabilities(p)
    if truth.ndim != 1 or truth.shape != score.shape or not len(truth):
        raise ValueError("Expected paired nonempty vectors")
    return truth, score


@dataclass(frozen=True)
class Curve:
    threshold: Floats
    false_positive: Floats
    true_positive: Floats

    @property
    def area(self) -> float:
        return float(
            np.sum(
                np.diff(self.false_positive)
                * (self.true_positive[:-1] + self.true_positive[1:])
                / 2
            )
        )


def roc(y: ArrayLike, p: ArrayLike) -> Curve:
    truth, score = paired(y, p)
    positives = int(truth.sum())
    negatives = len(truth) - positives
    if min(positives, negatives) == 0:
        raise ValueError("Discrimination needs both outcomes")
    order = np.argsort(-score, kind="stable")
    ordered = score[order]
    ends = np.r_[np.flatnonzero(np.diff(ordered)), len(ordered) - 1]
    tp = np.cumsum(truth[order])[ends]
    fp = ends + 1 - tp
    return Curve(
        np.r_[np.inf, ordered[ends]], np.r_[0, fp / negatives], np.r_[0, tp / positives]
    )


def ratio(numerator: int | float, denominator: int | float) -> float | None:
    return numerator / denominator if denominator else None


@dataclass(frozen=True)
class Counts:
    true_positive: int
    false_positive: int
    true_negative: int
    false_negative: int

    @classmethod
    def measure(cls, y: ArrayLike, positive: ArrayLike) -> Counts:
        truth = indicators(y)
        called = indicators(positive)
        if truth.ndim != 1 or truth.shape != called.shape:
            raise ValueError("Binary calls and references must align")
        return cls(
            int((truth & called).sum()),
            int((~truth & called).sum()),
            int((~truth & ~called).sum()),
            int((truth & ~called).sum()),
        )

    @property
    def total(self) -> int:
        return (
            self.true_positive
            + self.false_positive
            + self.true_negative
            + self.false_negative
        )

    def measures(self) -> dict[str, float | None]:
        tp, fp, tn, fn = (
            self.true_positive,
            self.false_positive,
            self.true_negative,
            self.false_negative,
        )
        return {
            "sensitivity": ratio(tp, tp + fn),
            "specificity": ratio(tn, tn + fp),
            "ppv": ratio(tp, tp + fp),
            "npv": ratio(tn, tn + fn),
            "f1": ratio(2 * tp, 2 * tp + fp + fn),
            "accuracy": ratio(tp + tn, self.total),
            "prevalence": ratio(tp + fn, self.total),
            "alerts_per_100": ratio(100 * (tp + fp), self.total),
        }

    def audit(self) -> dict[str, object]:
        return {
            "cells": asdict(self),
            "denominator": self.total,
            "measures": self.measures(),
        }


def operating_point(y: ArrayLike, p: ArrayLike, threshold: float = 0.31) -> Counts:
    truth, score = paired(y, p)
    probabilities(threshold)
    return Counts.measure(truth, score >= threshold)


@dataclass(frozen=True)
class TerritoryScores:
    truth: Bools
    scores: Floats
    valid: Bools

    @classmethod
    def build(cls, y: ArrayLike, p: ArrayLike, mask: ArrayLike) -> TerritoryScores:
        truth = indicators(y)
        score = probabilities(p)
        valid = indicators(mask)
        if truth.shape != score.shape or truth.shape != valid.shape:
            raise ValueError("Territory matrices must align")
        if truth.ndim != 2 or truth.shape[1] != 6 or not len(truth):
            raise ValueError("Expected a nonempty limb-by-six matrix")
        if (truth & ~valid).any():
            raise ValueError("A confirmed named point cannot be excluded")
        return cls(truth, score, valid)

    def subset(self, indices: ArrayLike) -> TerritoryScores:
        select = np.asarray(indices)
        return TerritoryScores.build(
            self.truth[select], self.scores[select], self.valid[select]
        )

    def territories(self) -> list[float | None]:
        result = []
        for i in range(6):
            selected = self.valid[:, i]
            y = self.truth[selected, i]
            p = self.scores[selected, i]
            result.append(roc(y, p).area if y.any() and (~y).any() else None)
        return result

    def macro(self) -> float | None:
        values = self.territories()
        if any(v is None for v in values):
            return None
        return float(np.mean([v for v in values if v is not None]))

    def counts(self, threshold: float = 0.31) -> tuple[Counts, ...]:
        probabilities(threshold)
        return tuple(
            Counts.measure(self.truth[m, i], self.scores[m, i] >= threshold)
            for i, m in enumerate(self.valid.T)
        )

    def top_agreement(self) -> float | None:
        named = self.truth.any(axis=1)
        prediction = self.scores.argmax(axis=1)
        correct = self.truth[np.arange(len(self.truth)), prediction] & named
        return ratio(int(correct.sum()), int(named.sum()))


def point_confusion(
    references: list[list[int | None]], scores: ArrayLike
) -> tuple[Ints, int]:
    p = probabilities(scores)
    if p.shape != (len(references), 6):
        raise ValueError("Expected one six-territory score per limb")
    matrix = np.zeros((6, 6), dtype=np.int64)
    indeterminate = 0
    for points, top in zip(references, p.argmax(axis=1), strict=True):
        for point in points:
            if point is None:
                indeterminate += 1
            elif 0 <= point < 6:
                matrix[point, top] += 1
            else:
                raise ValueError("Invalid territory index")
    return matrix, indeterminate


def confusion_measures(matrix: ArrayLike) -> list[dict[str, float | None]]:
    counts = np.asarray(matrix)
    if counts.shape != (6, 6) or counts.dtype.kind not in "iu" or counts.min() < 0:
        raise ValueError("Expected six-by-six counts")
    total = int(counts.sum())
    result = []
    for i in range(6):
        tp = int(counts[i, i])
        fn = int(counts[i].sum()) - tp
        fp = int(counts[:, i].sum()) - tp
        row = Counts(tp, fp, total - tp - fp - fn, fn).measures()
        row["reference_points"] = float(tp + fn)
        result.append(row)
    return result

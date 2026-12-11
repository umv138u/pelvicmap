from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy.special import ndtr, ndtri

from .discrimination import Counts, Floats, paired, probabilities, roc


def threshold_odds(threshold: float) -> float:
    if not 0 < threshold < 1:
        raise ValueError("Cost threshold must be inside the unit interval")
    return threshold / (1 - threshold)


def net_benefit(
    sensitivity: float,
    specificity: float,
    prevalence: float,
    cost_threshold: float = 0.31,
) -> float:
    probabilities([sensitivity, specificity, prevalence])
    return sensitivity * prevalence - (1 - specificity) * (
        1 - prevalence
    ) * threshold_odds(cost_threshold)


def empirical_benefit(counts: Counts, cost_threshold: float) -> float:
    if not counts.total:
        raise ValueError("Net benefit needs an observed denominator")
    return (
        counts.true_positive - counts.false_positive * threshold_odds(cost_threshold)
    ) / counts.total


@dataclass(frozen=True)
class Cut:
    score: float | None
    utility: float
    positive_count: int


def select_cut(y: ArrayLike, p: ArrayLike, cost_threshold: float = 0.31) -> Cut:
    truth, score = paired(y, p)
    odds = threshold_odds(cost_threshold)
    order = np.argsort(-score, kind="stable")
    end = np.r_[np.flatnonzero(np.diff(score[order])), len(order) - 1]
    positives = np.cumsum(truth[order])[end]
    utility = (positives - (end + 1 - positives) * odds) / len(truth)
    best = int(np.argmax(utility))
    if utility[best] <= 0:
        return Cut(None, 0.0, 0)
    return Cut(float(score[order[end[best]]]), float(utility[best]), int(end[best] + 1))


@dataclass(frozen=True)
class Binormal:
    intercept: float
    scale: float

    @classmethod
    def fit(cls, y: ArrayLike, p: ArrayLike) -> Binormal:
        truth, score = paired(y, p)
        negative, positive = score[~truth], score[truth]
        if min(len(negative), len(positive)) < 2:
            raise ValueError("Binormal fit needs two observations per group")
        sd0, sd1 = float(negative.std()), float(positive.std())
        if min(sd0, sd1) == 0:
            raise ValueError("Within-group score variance is zero")
        return cls(float((positive.mean() - negative.mean()) / sd1), sd0 / sd1)

    def sensitivities(self, fpr: ArrayLike) -> Floats:
        x = probabilities(fpr)
        return np.asarray(ndtr(self.intercept + self.scale * ndtri(x)), dtype=float)


def decision_curve(
    y: ArrayLike,
    p: ArrayLike,
    fpr: ArrayLike,
    prevalence: float,
    standard: Counts,
    threshold: float = 0.31,
) -> list[dict[str, float]]:
    grid = probabilities(fpr)
    if grid.ndim != 1:
        raise ValueError("Expected an FPR grid")
    performance = standard.measures()
    sens, spec = performance["sensitivity"], performance["specificity"]
    if sens is None or spec is None:
        raise ValueError("Both standard-care outcomes must be represented")
    reference = net_benefit(sens, spec, prevalence, threshold)
    all_limbs = net_benefit(1, 0, prevalence, threshold)
    estimates = Binormal.fit(y, p).sensitivities(grid)
    return [
        {
            "fpr": float(fp),
            "sensitivity": float(tp),
            "specificity": 1 - float(fp),
            "aid": net_benefit(float(tp), 1 - float(fp), prevalence, threshold),
            "standard_care": reference,
            "treat_all": all_limbs,
        }
        for fp, tp in zip(grid, estimates, strict=True)
    ]


def simplex(p: ArrayLike) -> Floats:
    array = probabilities(p)
    if (
        array.ndim != 2
        or array.shape[1] != 6
        or not len(array)
        or not np.allclose(array.sum(1), 1.0, atol=1e-7, rtol=0)
    ):
        raise ValueError("Expected conditional six-way posteriors")
    return array


@dataclass(frozen=True)
class SelectiveDecision:
    territory: list[int]
    abstain: list[bool]
    risk: list[float]


def compare_risk(conditional: ArrayLike, cost: float) -> SelectiveDecision:
    if not 0 < cost < 1:
        raise ValueError("Abstention cost must lie strictly between zero and one")
    posterior = simplex(conditional)
    margin = 1 - posterior.max(axis=1)
    return SelectiveDecision(
        posterior.argmax(1).tolist(),
        (margin > cost).tolist(),
        np.minimum(cost, margin).tolist(),
    )


def implicit_cost(conditional: ArrayLike, abstention_rate: float) -> float:
    probabilities(abstention_rate)
    margin = 1 - simplex(conditional).max(1)
    return float(np.quantile(margin, 1 - abstention_rate))


def drift_budget(delta_nb: float, prevalence: float, threshold: float = 0.31) -> float:
    probabilities(prevalence)
    if not math.isfinite(delta_nb) or delta_nb < 0 or prevalence == 1:
        raise ValueError(
            "A negative loss budget or all-positive population has no finite drift limit"
        )
    return delta_nb / ((1 - prevalence) * threshold_odds(threshold))


def transport_bound(
    excess: float,
    lipschitz: float,
    diameter: float,
    distance: float,
    restriction: float,
) -> float:
    probabilities(distance)
    constants = [excess, lipschitz, diameter, restriction]
    if any(not math.isfinite(c) or c < 0 for c in constants):
        raise ValueError("Bound terms must be finite and nonnegative")
    return excess + lipschitz * diameter * distance + restriction


def restriction_bound(
    router: ArrayLike, opinions: ArrayLike, depth: int = 2
) -> tuple[Floats, Floats]:
    gates = probabilities(router)
    outputs = probabilities(opinions)
    if (
        gates.ndim != 2
        or outputs.ndim != 3
        or gates.shape != outputs.shape[:2]
        or not 1 <= depth <= gates.shape[1]
    ):
        raise ValueError("Misaligned routers and expert outputs")
    if not np.allclose(gates.sum(1), 1):
        raise ValueError("Gate rows must sum to one")
    top = np.argsort(-gates, axis=1, kind="stable")[:, :depth]
    kept = np.take_along_axis(gates, top, axis=1)
    mass = kept.sum(1)
    subset = np.take_along_axis(outputs, top[:, :, None], axis=1)
    sparse = np.einsum("bk,bkc->bc", kept / mass[:, None], subset)
    dense = np.einsum("bk,bkc->bc", gates, outputs)
    spread = np.ptp(outputs, axis=1).max(axis=1)
    return np.abs(sparse - dense).max(1), (1 - mass) * spread


def worst_style_area(
    y: ArrayLike, p: ArrayLike, styles: list[str]
) -> dict[str, float | None]:
    truth, score = paired(y, p)
    if len(styles) != len(truth):
        raise ValueError("Style labels must align")
    names = np.asarray(styles)
    result = {}
    for name in sorted(set(styles)):
        mask = names == name
        subgroup = truth[mask]
        result[name] = (
            roc(subgroup, score[mask]).area
            if subgroup.any() and not subgroup.all()
            else None
        )
    return result

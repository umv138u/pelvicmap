from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit

from .discrimination import Floats, paired, probabilities


def log_odds(values: ArrayLike) -> Floats:
    p = np.clip(probabilities(values), 1e-12, 1 - 1e-12)
    return np.asarray(np.log(p) - np.log1p(-p), dtype=float)


def logistic_loss(logits: Floats, truth: ArrayLike) -> float:
    y = np.asarray(truth, dtype=float)
    return float(np.mean(np.logaddexp(0.0, logits) - y * logits))


@dataclass(frozen=True)
class Bin:
    n: int
    minimum: float
    maximum: float
    predicted: float
    observed: float


def reliability_bins(y: ArrayLike, p: ArrayLike, bins: int = 10) -> tuple[Bin, ...]:
    truth, score = paired(y, p)
    if bins <= 0:
        raise ValueError("At least one calibration bin is required")
    order = np.argsort(score, kind="stable")
    splits = np.array_split(order, min(bins, len(score)))
    return tuple(
        Bin(
            len(idx),
            float(score[idx].min()),
            float(score[idx].max()),
            float(score[idx].mean()),
            float(truth[idx].mean()),
        )
        for idx in splits
    )


def calibration_error(bins: tuple[Bin, ...]) -> float:
    if not bins or any(b.n <= 0 for b in bins):
        raise ValueError("Calibration bins must contain observations")
    return sum(b.n * abs(b.observed - b.predicted) for b in bins) / sum(
        b.n for b in bins
    )


@dataclass(frozen=True)
class LogisticFit:
    slope: float | None
    intercept: float | None
    reason: str | None


def logistic_fit(y: ArrayLike, p: ArrayLike) -> LogisticFit:
    truth, score = paired(y, p)
    if not truth.any() or truth.all() or np.ptp(score) == 0:
        return LogisticFit(None, None, "outcomes or scores are constant")
    a, b = score[truth], score[~truth]
    if a.min() >= b.max() or a.max() <= b.min():
        return LogisticFit(None, None, "complete or quasi separation")
    x = log_odds(score)
    predictors = np.column_stack((np.ones_like(x), x))

    def loss_and_gradient(beta: Floats) -> tuple[float, Floats]:
        linear = predictors @ beta
        residual = expit(linear) - truth
        return logistic_loss(linear, truth), predictors.T @ residual / len(x)

    fit = minimize(
        loss_and_gradient, [0.0, 1.0], jac=True, method="BFGS", options={"gtol": 1e-8}
    )
    if not fit.success:
        return LogisticFit(None, None, "slope fit did not converge")
    return LogisticFit(float(fit.x[1]), float(fit.x[0]), None)


def temperature(y: ArrayLike, p: ArrayLike) -> float:
    truth, score = paired(y, p)
    if truth.all() or not truth.any():
        raise ValueError("Temperature fitting requires both outcomes")
    x = log_odds(score)
    if not np.any(x):
        return 1.0

    def objective(log_temperature: float) -> float:
        return logistic_loss(x / math.exp(log_temperature), truth)

    fit = minimize_scalar(
        objective, method="bounded", bounds=(-4, 4), options={"xatol": 1e-8}
    )
    if not fit.success:
        raise ValueError("Temperature fit did not converge")
    return math.exp(float(fit.x))


@dataclass(frozen=True)
class Thermometers:
    pooled: float
    site: dict[str, float]

    def __post_init__(self) -> None:
        if any(
            not math.isfinite(t) or t <= 0 for t in [self.pooled, *self.site.values()]
        ):
            raise ValueError("Expect positive finite temperatures")

    @classmethod
    def fit_validation(
        cls, y: ArrayLike, p: ArrayLike, sites: list[str]
    ) -> Thermometers:
        truth, score = paired(y, p)
        if len(sites) != len(truth):
            raise ValueError("Validation sites do not align")
        pooled = temperature(truth, score)
        by_site = {}
        codes = np.asarray(sites)
        for site in sorted(set(sites)):
            selected = codes == site
            subset = truth[selected]
            if subset.any() and not subset.all():
                by_site[site] = temperature(subset, score[selected])
        return cls(pooled, by_site)

    def apply(self, p: ArrayLike, sites: list[str]) -> Floats:
        score = probabilities(p)
        if score.ndim not in (1, 2) or len(score) != len(sites):
            raise ValueError("Temperature and scores do not align")
        t = np.array([self.site.get(site, self.pooled) for site in sites])
        if score.ndim == 2:
            t = t[:, None]
        return np.asarray(expit(log_odds(score) / t), dtype=float)


def calibration_report(y: ArrayLike, p: ArrayLike) -> dict[str, object]:
    bins = reliability_bins(y, p)
    return {
        "bins": [asdict(b) for b in bins],
        "equal_mass_ece": calibration_error(bins),
        "logistic": asdict(logistic_fit(y, p)),
    }

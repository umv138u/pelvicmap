from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np

from .cohort import boolean, fields, objects, token
from .prospective import distribution, fraction


@dataclass(frozen=True)
class Outcome:
    limb: str
    assessed_before_ablation: bool
    observed_months: float
    repeat_month: float | None
    assessment_days: float | None
    period: str

    def __post_init__(self) -> None:
        token(self.limb)
        if self.period not in {"before", "visible"}:
            raise ValueError("Unrecognised comparison period")
        if not np.isfinite(self.observed_months) or self.observed_months < 0:
            raise ValueError("Invalid follow-up")
        if (
            self.repeat_month is not None
            and not 0 <= self.repeat_month <= self.observed_months
        ):
            raise ValueError("Event lies outside follow-up")
        if self.assessment_days is not None and (
            not np.isfinite(self.assessment_days) or self.assessment_days < 0
        ):
            raise ValueError("Invalid interval to pelvic assessment")

    @classmethod
    def parse(cls, row: dict[str, Any]) -> Outcome:
        fields(
            row,
            "limb assessed_before_ablation observed_months repeat_month assessment_days period",
        )
        return cls(
            token(row["limb"]),
            boolean(row["assessed_before_ablation"]),
            float(row["observed_months"]),
            row["repeat_month"],
            row["assessment_days"],
            row["period"],
        )

    def repeat_by(self, month: float) -> bool | None:
        if self.repeat_month is not None and self.repeat_month <= month:
            return True
        if self.observed_months >= month:
            return False
        return None


@dataclass(frozen=True)
class Association:
    assessed_rate: Decimal
    unassessed_rate: Decimal
    repeat_cost_eur: Decimal

    def __post_init__(self) -> None:
        numbers = [self.assessed_rate, self.unassessed_rate, self.repeat_cost_eur]
        if (
            any(not n.is_finite() for n in numbers)
            or min(numbers) < 0
            or max(numbers[:2]) > 1
        ):
            raise ValueError("Invalid rates or local repeat-procedure cost")

    def estimates(self, limbs: int = 1000) -> dict[str, str]:
        if limbs <= 0:
            raise ValueError("Expected a positive limb denominator")
        difference = self.unassessed_rate - self.assessed_rate
        repeats = limbs * difference
        return {
            "risk_difference_pp": str(difference * 100),
            "associated_repeat_difference": str(repeats),
            "associated_cost_difference_eur": str(repeats * self.repeat_cost_eur),
        }


def pathway_intervals(outcomes: Sequence[Outcome]) -> dict[str, object]:
    groups = {}
    for cohort in ("before", "visible"):
        observed = [
            o.assessment_days
            for o in outcomes
            if o.period == cohort and o.assessment_days is not None
        ]
        groups[cohort] = distribution(observed)
    before, visible = groups["before"]["median"], groups["visible"]["median"]
    difference = None if before is None or visible is None else before - visible
    return {
        "days_to_definitive_assessment": groups,
        "median_difference_days": difference,
    }


def reassessment(
    outcomes: Sequence[Outcome], repeat_cost: Decimal, month: int = 24
) -> dict[str, object]:
    if not outcomes or len({r.limb for r in outcomes}) != len(outcomes) or month <= 0:
        raise ValueError("Invalid follow-up population or horizon")
    rates: dict[bool, Decimal] = {}
    observed: dict[str, object] = {}
    for assessed in (False, True):
        group = [r for r in outcomes if r.assessed_before_ablation == assessed]
        calls = [r.repeat_by(month) for r in group]
        known = [v for v in calls if v is not None]
        label = "assessed" if assessed else "unassessed"
        observed[label] = {
            "events": fraction(sum(known), len(known)),
            "incomplete": len(calls) - len(known),
        }
        if known:
            rates[assessed] = Decimal(sum(known)) / Decimal(len(known))
    contrast = (
        Association(rates[True], rates[False], repeat_cost).estimates()
        if len(rates) == 2
        else None
    )
    return {
        "horizon_months": month,
        "groups": observed,
        "complete_outcome_association_per_1000": contrast,
        **pathway_intervals(outcomes),
    }


def followup_report(path: Path, cost: Decimal) -> dict[str, object]:
    return reassessment([Outcome.parse(row) for row in objects(path)], cost)

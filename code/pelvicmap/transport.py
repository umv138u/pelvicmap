from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from .anatomy import Source
from .cohort import Encounter
from .design import Design
from .experiments import train_fold
from .partition import Partition, assign_folds, leave_period_out
from .resampling import primary_criteria
from .scorecards import Card, Series


@dataclass(frozen=True)
class Contrast:
    from_cohort: str
    to_cohort: str
    variable: str
    reference: float | None
    comparison: float | None
    difference: float | None
    units: str


def frozen_measures(series: Series, threshold: float) -> dict[str, float | None]:
    from .discrimination import operating_point

    point = operating_point(series.positive, series.presence, threshold).measures()
    return {
        name: point[name]
        for name in (
            "sensitivity",
            "specificity",
            "ppv",
            "npv",
            "alerts_per_100",
            "prevalence",
        )
    } | {"macro_auroc": series.named.macro()}


def gap(
    source: Source,
    other: Source,
    variable: str,
    left: float | None,
    right: float | None,
) -> Contrast:
    alerts = variable == "alerts_per_100"
    units = "alerts per 100" if alerts else "percentage points"
    difference = (
        None
        if left is None or right is None
        else (right - left) * (1 if alerts else 100)
    )
    return Contrast(source.value, other.value, variable, left, right, difference, units)


def check_populations(series: Sequence[Series]) -> None:
    if not series:
        raise ValueError("No measurement populations")
    patients: set[str] = set()
    limbs: set[str] = set()
    for group in series:
        current_limbs = {c.limb for c in group.cards}
        current_people = {c.patient for c in group.cards}
        if current_limbs & limbs or current_people & patients:
            raise ValueError("Validation populations overlap by limb or patient")
        limbs.update(current_limbs)
        patients.update(current_people)


def cohort_transport(
    development: Series,
    external: Series,
    prospective: Series,
    replicates: int,
    seed: int = 193,
) -> dict[str, object]:
    check_populations((development, external, prospective))
    groups = {
        Source.DEVELOPMENT: development,
        Source.EXTERNAL: external,
        Source.PROSPECTIVE: prospective,
    }
    measures = {}
    by_site = {}
    for source, series in groups.items():
        if any(c.source != source for c in series.cards):
            raise ValueError("Score table includes a different cohort")
        measures[source] = frozen_measures(series, 0.31)
        sites = sorted(set(series.sites))
        by_site[source.value] = {
            site: frozen_measures(
                Series([c for c in series.cards if c.site == site]), 0.31
            )
            for site in sites
        }
    contrasts = []
    for source in (Source.EXTERNAL, Source.PROSPECTIVE):
        for metric, baseline in measures[Source.DEVELOPMENT].items():
            contrasts.append(
                gap(
                    Source.DEVELOPMENT,
                    source,
                    metric,
                    baseline,
                    measures[source][metric],
                )
            )
    from .resampling import bootstrap

    ci = bootstrap(
        development.patients,
        lambda i: development.named.subset(i).macro(),
        replicates,
        seed,
    )
    return {
        "threshold": 0.31,
        "measures": {k.value: v for k, v in measures.items()},
        "by_site": by_site,
        "differences": [asdict(c) for c in contrasts],
        "development_ci": asdict(ci),
        "primary_criteria": primary_criteria(ci, prospective.named.macro()),
    }


def stratified_paired(
    first: Series,
    second: Series,
    grouping: Callable[[Card], str],
    replicates: int,
    seed: int = 193,
) -> dict[str, object]:
    other = {c.limb: c for c in second.cards}
    if set(other) != {c.limb for c in first.cards}:
        raise ValueError("Paired stratification needs identical limbs")
    groups: dict[str, list[Card]] = {}
    for row in first.cards:
        groups.setdefault(grouping(row), []).append(row)
    out = {}
    for key, subset in groups.items():
        a = Series(subset)
        b = Series([other[c.limb] for c in subset])
        out[key] = {
            "limbs": len(subset),
            "patients": len(set(a.patients)),
            "first": a.named.macro(),
            "second": b.named.macro(),
            **a.compare(b, replicates, seed),
        }
    return dict(out)


@dataclass(frozen=True)
class Challenge:
    label: str
    partition: Partition
    excluded_partners: int

    def design_summary(self) -> dict[str, object]:
        part = self.partition
        groups = {}
        for key, rows in (
            ("fit", part.train),
            ("validation", part.validation),
            ("held_out", part.test),
        ):
            groups[key] = {
                "limbs": len(rows),
                "patients": len({r.patient for r in rows}),
                "sites": sorted({r.site for r in rows}),
                "protocols": sorted({r.protocol for r in rows}),
                "accrual_years": [
                    min(r.acquired.year for r in rows),
                    max(r.acquired.year for r in rows),
                ],
            }
        return {
            "challenge": self.label,
            "excluded_patient_partners": self.excluded_partners,
            "partitions": groups,
        }


def challenge(
    rows: Sequence[Encounter],
    axis: str,
    value: str,
    config: Design,
    validation_fold: int = 0,
) -> Challenge:
    development = tuple(r for r in rows if r.source == Source.DEVELOPMENT)
    if axis == "period":
        numbers = value.split("-")
        if len(numbers) != 2:
            raise ValueError("Period must have two inclusive years")
        pool, held = leave_period_out(development, int(numbers[0]), int(numbers[1]))
    elif axis in {"site", "protocol"}:

        def group(r: Encounter) -> str:
            return r.site if axis == "site" else r.protocol

        held = tuple(r for r in development if group(r) == value)
        people = {r.patient for r in held}
        pool = tuple(r for r in development if r.patient not in people)
    else:
        raise ValueError("Unknown transport challenge")
    opt = config.training
    if not held or not pool or not 0 <= validation_fold < opt.folds:
        raise ValueError(
            "Challenge needs a populated holdout and a valid validation fold"
        )
    assigned = assign_folds(pool, opt.folds, opt.seed)
    train = tuple(r for r in pool if assigned[r.patient] != validation_fold)
    val = tuple(r for r in pool if assigned[r.patient] == validation_fold)
    part = Partition(train, val, held)
    part.check()
    return Challenge(axis + "/" + value, part, len(development) - len(pool) - len(held))


def train_challenge(
    rows: Sequence[Encounter],
    axis: str,
    value: str,
    design: Design,
    directory: Path,
    device: torch.device,
    initial: Path | None,
    resume: bool,
) -> dict[str, object]:
    evaluation = challenge(rows, axis, value, design)
    scores = train_fold(
        evaluation.partition, design, 0, directory, device, initial, resume
    )
    return {**evaluation.design_summary(), "held_out_performance": scores.summarize()}

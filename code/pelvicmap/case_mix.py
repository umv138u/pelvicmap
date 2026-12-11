from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .anatomy import Side
from .cohort import boolean, fields, objects, token
from .prospective import distribution, fraction
from .scorecards import Card, Series


@dataclass(frozen=True)
class Baseline:
    limb: str
    age: int
    female: bool
    ceap: int
    prior_ablation: bool
    presentation: str
    laterality: Side
    hypertension: bool | None
    diabetes: bool | None
    available: tuple[bool, bool, bool]

    @classmethod
    def parse(cls, row: dict[str, Any]) -> Baseline:
        fields(
            row,
            "limb age female ceap prior_ablation presentation laterality hypertension diabetes available",
        )
        values = row["available"]
        if not isinstance(values, list) or len(values) != 3 or not any(values):
            raise ValueError("Expected an observed acquisition")
        if type(row["age"]) is not int or not 0 <= row["age"] <= 125:
            raise ValueError("Invalid baseline age")
        if type(row["ceap"]) is not int or not 0 <= row["ceap"] <= 6:
            raise ValueError("Expected a CEAP class between zero and six")
        if row["presentation"] not in {"external_service", "direct"}:
            raise ValueError("Unknown presentation source")
        return cls(
            token(row["limb"]),
            row["age"],
            boolean(row["female"]),
            row["ceap"],
            boolean(row["prior_ablation"]),
            row["presentation"],
            Side(row["laterality"]),
            None if row["hypertension"] is None else boolean(row["hypertension"]),
            None if row["diabetes"] is None else boolean(row["diabetes"]),
            (boolean(values[0]), boolean(values[1]), boolean(values[2])),
        )


class CaseMix:
    def __init__(self, series: Series, observations: Sequence[Baseline]) -> None:
        self.series = series
        by_limb = {o.limb: o for o in observations}
        if len(by_limb) != len(observations) or set(by_limb) != {
            c.limb for c in series.cards
        }:
            raise ValueError("Baseline table and scores cover different limbs")
        self.observations = tuple(by_limb[c.limb] for c in series.cards)

    @classmethod
    def read(cls, series: Series, path: Path) -> CaseMix:
        return cls(series, [Baseline.parse(row) for row in objects(path)])

    def describe(self) -> dict[str, object]:
        data = self.observations
        n = len(data)

        def known_rate(values: list[bool | None]) -> dict[str, float | int | None]:
            known = [x for x in values if x is not None]
            return fraction(sum(known), len(known))

        return {
            "limbs": n,
            "unique_patients": len(set(self.series.patients)),
            "age_years": distribution([o.age for o in data]),
            "female": fraction(sum(o.female for o in data), n),
            "ceap_class": dict(Counter(o.ceap for o in data)),
            "c4_to_c6": fraction(sum(o.ceap >= 4 for o in data), n),
            "prior_ablation": fraction(sum(o.prior_ablation for o in data), n),
            "hypertension": known_rate([o.hypertension for o in data]),
            "diabetes": known_rate([o.diabetes for o in data]),
            "presenting_source": dict(Counter(o.presentation for o in data)),
            "modality_completeness": [
                fraction(sum(o.available[i] for o in data), n) for i in range(3)
            ],
        }

    def subsets(self, age_edges: Sequence[int]) -> dict[str, Series]:
        if list(age_edges) != sorted(set(age_edges)) or any(
            x <= 0 or x >= 125 for x in age_edges
        ):
            raise ValueError("Age band boundaries must increase within the age range")
        ranges = [0, *age_edges, 126]
        groups: dict[str, list[Card]] = {}
        for facts, card in zip(self.observations, self.series.cards, strict=True):
            band = int(np.searchsorted(age_edges, facts.age, side="right"))
            axes = {
                "age": f"{ranges[band]}-{ranges[band+1]-1}",
                "ceap": (
                    "C4-C6"
                    if facts.ceap >= 4
                    else "C2-C3" if facts.ceap >= 2 else "C0-C1"
                ),
                "laterality": facts.laterality.value,
                "prior_ablation": str(facts.prior_ablation).lower(),
                "presentation": facts.presentation,
            }
            for name, value in axes.items():
                groups.setdefault(f"{name}/{value}", []).append(card)
        return {k: Series(v) for k, v in groups.items()}


def sensitivity_sets(series: Series, prospective_sites: set[str]) -> dict[str, Series]:
    development = [c for c in series.cards if c.source.value == "development"]
    first: dict[str, Card] = {}
    for card in sorted(development, key=lambda r: (r.acquired, r.limb)):
        first.setdefault(card.patient, card)
    data = {
        "catheter_reference": [c for c in development if c.reference == "catheter"],
        "one_limb_per_person": list(first.values()),
        "prospective_sites": [c for c in development if c.site in prospective_sites],
    }
    return {name: Series(cards) for name, cards in data.items() if cards}


def site_spread(series: Series) -> dict[str, object]:
    groups: dict[str, list[Card]] = {}
    for c in series.cards:
        groups.setdefault(c.site, []).append(c)
    areas = {site: Series(group).named.macro() for site, group in groups.items()}
    values = [x for x in areas.values() if x is not None]
    return {
        "sites": areas,
        "pooled": series.named.macro(),
        "site_mean_complete_only": float(np.mean(values)) if values else None,
        "range_pp": 100 * (max(values) - min(values)) if values else None,
        "defined_sites": len(values),
    }

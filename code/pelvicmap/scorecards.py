from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from typing import Any

from .anatomy import TERRITORIES, Source, Window
from .calibration import Thermometers, calibration_report
from .cohort import Encounter, fields, objects, token
from .discrimination import (
    TerritoryScores,
    confusion_measures,
    indicators,
    operating_point,
    point_confusion,
    probabilities,
)
from .resampling import bootstrap, compare_areas, noninferior


@dataclass(frozen=True)
class Card:
    limb: str
    patient: str
    site: str
    source: Source
    window: Window
    acquired: date
    protocol: str
    reference: str
    points: tuple[int | None, ...]
    territory: tuple[float, ...]
    any_point: float
    abstention: float

    def __post_init__(self) -> None:
        for value in (self.limb, self.patient, self.site, self.protocol):
            token(value)
        if len(self.territory) != 6:
            raise ValueError("A score card requires six probabilities")
        probabilities([*self.territory, self.any_point, self.abstention])
        if any(
            p is not None and (type(p) is not int or not 0 <= p < 6)
            for p in self.points
        ):
            raise ValueError("Unknown reference territory")
        if self.reference not in {"duplex", "catheter"}:
            raise ValueError("Unknown reference reading")
        if (self.source == Source.PROSPECTIVE) != (self.window != Window.ARCHIVE):
            raise ValueError("Window does not match cohort")

    @classmethod
    def from_row(
        cls, row: Encounter, named: Sequence[float], presence: float, uncertain: float
    ) -> Card:
        points = tuple(
            None if p.territory is None else TERRITORIES.index(p.territory)
            for p in row.panel.confirmed
        )
        return cls(
            row.limb,
            row.patient,
            row.site,
            row.source,
            row.window,
            row.acquired,
            row.protocol,
            row.panel.reference.value,
            points,
            tuple(named),
            presence,
            uncertain,
        )

    def mapping(self) -> dict[str, object]:
        values = asdict(self)
        values["acquired"] = self.acquired.isoformat()
        return values

    @classmethod
    def parse(cls, row: dict[str, Any]) -> Card:
        fields(
            row,
            "limb patient site source window acquired protocol reference points territory any_point abstention",
        )
        return cls(
            row["limb"],
            row["patient"],
            row["site"],
            Source(row["source"]),
            Window(row["window"]),
            date.fromisoformat(row["acquired"]),
            row["protocol"],
            row["reference"],
            tuple(row["points"]),
            tuple(row["territory"]),
            row["any_point"],
            row["abstention"],
        )


class Series:
    def __init__(self, cards: Sequence[Card]) -> None:
        if not cards or len({c.limb for c in cards}) != len(cards):
            raise ValueError("Expected unique, nonempty limb score cards")
        self.cards = tuple(cards)
        self.patients = [c.patient for c in cards]
        self.sites = [c.site for c in cards]
        self.presence = probabilities([c.any_point for c in cards])
        self.positive = indicators([bool(c.points) for c in cards])
        truth = [[j in c.points for j in range(6)] for c in cards]
        valid = [
            [j in c.points or None not in c.points for j in range(6)] for c in cards
        ]
        self.named = TerritoryScores.build(truth, [c.territory for c in cards], valid)

    @classmethod
    def read(cls, path: Path) -> Series:
        return cls([Card.parse(row) for row in objects(path)])

    def lines(self) -> str:
        return "".join(
            json.dumps(c.mapping(), allow_nan=False) + "\n" for c in self.cards
        )

    def calibrated(self, temps: Thermometers) -> Series:
        from dataclasses import replace

        named = temps.apply(self.named.scores, self.sites)
        presence = temps.apply(self.presence, self.sites)
        return Series(
            [
                replace(c, territory=tuple(n), any_point=float(p))
                for c, n, p in zip(self.cards, named, presence, strict=True)
            ]
        )

    def summarize(self, threshold: float = 0.31) -> dict[str, object]:
        from .selective_audit import labelled_f1

        confusion, unresolved = point_confusion(
            [list(c.points) for c in self.cards], self.named.scores
        )
        return {
            "limbs": len(self.cards),
            "patients": len(set(self.patients)),
            "macro_auroc": self.named.macro(),
            "named_f1_conventions": labelled_f1(self.named, threshold),
            "per_territory_auroc": self.named.territories(),
            "top_one_named_limb": self.named.top_agreement(),
            "binary": operating_point(self.positive, self.presence, threshold).audit(),
            "calibration_presence": calibration_report(self.positive, self.presence),
            "per_territory_binary": [v.audit() for v in self.named.counts(threshold)],
            "point_confusion": confusion.tolist(),
            "indeterminate_points": unresolved,
            "point_top_one": confusion_measures(confusion),
        }

    def interval(self, replicates: int = 2000, seed: int = 193) -> dict[str, object]:
        ci = bootstrap(
            self.patients, lambda i: self.named.subset(i).macro(), replicates, seed
        )
        return asdict(ci)

    def compare(
        self, other: Series, replicates: int = 2000, seed: int = 193
    ) -> dict[str, object]:
        by_limb = {c.limb: c for c in other.cards}
        if set(by_limb) != {c.limb for c in self.cards}:
            raise ValueError("Comparator scores cover different limbs")
        ordered = Series([by_limb[c.limb] for c in self.cards])
        for a, b in zip(self.cards, ordered.cards, strict=True):
            if (
                a.patient,
                a.site,
                a.source,
                a.points,
                a.window,
                a.acquired,
                a.protocol,
                a.reference,
            ) != (
                b.patient,
                b.site,
                b.source,
                b.points,
                b.window,
                b.acquired,
                b.protocol,
                b.reference,
            ):
                raise ValueError("Comparator context or reference differs")
        from .endpoint_intervals import score_discordance
        from .selective_audit import paired_error_cells

        diff = compare_areas(self.named, ordered.named, self.patients, replicates, seed)
        return {
            "difference_pp": asdict(diff),
            "reference_ranking": score_discordance(self, ordered),
            "binary_agreement_at_frozen_cut": paired_error_cells(
                self.positive, self.presence >= 0.31, ordered.presence >= 0.31
            ),
            "noninferior_at_2_5_pp": noninferior(diff),
        }


def partitions(series: Series) -> dict[str, dict[str, object]]:
    subsets: dict[str, list[Card]] = {}
    for c in series.cards:
        strata = [
            ("cohort", c.source.value),
            ("site", c.site),
            ("protocol", c.protocol),
            ("window", c.window.value),
            ("site_window", f"{c.site}/{c.window.value}"),
            ("reference", c.reference),
        ]
        for axis, label in strata:
            subsets.setdefault(f"{axis}/{label}", []).append(c)
    return {name: Series(rows).summarize() for name, rows in subsets.items()}

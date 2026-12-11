from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from .cohort import fields, objects, token
from .discrimination import TerritoryScores, indicators, probabilities, ratio
from .prospective import distribution


def agreement(a: ArrayLike, b: ArrayLike) -> float | None:
    left, right = np.asarray(a), np.asarray(b)
    if left.ndim != 1 or left.shape != right.shape or not len(left):
        raise ValueError("Kappa needs paired categorical observations")
    categories = np.union1d(left, right)
    expected = sum(float(np.mean(left == c) * np.mean(right == c)) for c in categories)
    observed = float(np.mean(left == right))
    return ratio(observed - expected, 1 - expected) if expected < 1 - 1e-14 else None


@dataclass(frozen=True)
class Sitting:
    day: date
    seconds: float
    call: int
    distribution: tuple[float, ...]
    positive: bool

    @classmethod
    def parse(cls, row: dict[str, Any]) -> Sitting:
        fields(row, "day seconds call distribution positive")
        if type(row["call"]) is not int or not -1 <= row["call"] < 6:
            raise ValueError("Territory call must be a named route or abstention")
        scores = probabilities(row["distribution"])
        if (
            scores.shape != (6,)
            or not np.isfinite(row["seconds"])
            or row["seconds"] < 0
        ):
            raise ValueError("Invalid reading scores or duration")
        if type(row["positive"]) is not bool:
            raise ValueError("Expected explicit presence call")
        return cls(
            date.fromisoformat(row["day"]),
            row["seconds"],
            row["call"],
            tuple(scores),
            row["positive"],
        )


@dataclass(frozen=True)
class PairedRead:
    case: str
    reader: str
    reference: tuple[bool, ...]
    unaided: Sitting
    aided: Sitting
    first_call: int

    @classmethod
    def parse(cls, row: dict[str, Any]) -> PairedRead:
        fields(row, "case reader reference unaided aided first_call")
        truth = indicators(row["reference"])
        if (
            truth.shape != (6,)
            or type(row["first_call"]) is not int
            or not -1 <= row["first_call"] < 6
        ):
            raise ValueError("Invalid reader reference or pre-map call")
        alone, team = Sitting.parse(row["unaided"]), Sitting.parse(row["aided"])
        if (team.day - alone.day).days < 21:
            raise ValueError("Less than three weeks between sittings")
        return cls(
            token(row["case"]),
            token(row["reader"]),
            tuple(truth.tolist()),
            alone,
            team,
            row["first_call"],
        )


class ReaderPanel:
    def __init__(self, pairs: Sequence[PairedRead]) -> None:
        self.pairs = tuple(pairs)
        self.by_reader: dict[str, dict[str, PairedRead]] = {}
        truth: dict[str, tuple[bool, ...]] = {}
        for pair in pairs:
            group = self.by_reader.setdefault(pair.reader, {})
            if (
                pair.case in group
                or truth.setdefault(pair.case, pair.reference) != pair.reference
            ):
                raise ValueError("Repeated reader-case pair or inconsistent reference")
            group[pair.case] = pair
        if len(self.by_reader) < 2 or any(
            set(g) != set(truth) for g in self.by_reader.values()
        ):
            raise ValueError("Readers must score the same cases")
        self.order = sorted(truth)

    @classmethod
    def read(cls, path: Path) -> ReaderPanel:
        return cls([PairedRead.parse(row) for row in objects(path)])

    def reader(self, name: str, aided: bool) -> dict[str, object]:
        rows = [self.by_reader[name][c] for c in self.order]
        readings = [r.aided if aided else r.unaided for r in rows]
        truth = np.asarray([r.reference for r in rows])
        areas = TerritoryScores.build(
            truth, [r.distribution for r in readings], np.ones_like(truth)
        )
        named = truth.any(axis=1)
        valid_for_kappa = truth.sum(axis=1) <= 1
        calls = np.array([r.call for r in readings])
        reference = np.where(named, truth.argmax(axis=1), -1)
        correct = [
            s.call >= 0 and r.reference[s.call]
            for r, s in zip(rows, readings, strict=True)
            if any(r.reference)
        ]
        eligible = valid_for_kappa.any()
        return {
            "macro_auroc": areas.macro(),
            "top_one_named_cases": ratio(sum(correct), len(correct)),
            "presence_kappa": agreement(named, [r.positive for r in readings]),
            "territory_kappa_single_reference": (
                agreement(reference[valid_for_kappa], calls[valid_for_kappa])
                if eligible
                else None
            ),
            "reading_seconds": distribution([r.seconds for r in readings]),
        }

    def pairwise(self, aided: bool) -> list[dict[str, object]]:
        result: list[dict[str, object]] = []
        for left, right in combinations(sorted(self.by_reader), 2):
            a = [self.by_reader[left][c] for c in self.order]
            b = [self.by_reader[right][c] for c in self.order]
            lread = [x.aided if aided else x.unaided for x in a]
            rread = [x.aided if aided else x.unaided for x in b]
            result.append(
                {
                    "readers": [left, right],
                    "presence": agreement(
                        [s.positive for s in lread], [s.positive for s in rread]
                    ),
                    "territory": agreement(
                        [s.call for s in lread], [s.call for s in rread]
                    ),
                }
            )
        return result

    def area_difference(
        self, replicates: int = 2000, seed: int = 193
    ) -> dict[str, object]:
        from dataclasses import asdict

        from .discrimination import Ints
        from .resampling import bootstrap

        pairs = []
        for readings in self.by_reader.values():
            cases = [readings[c] for c in self.order]
            truth = np.array([c.reference for c in cases], dtype=bool)
            valid = np.ones_like(truth)
            alone = TerritoryScores.build(
                truth, [c.unaided.distribution for c in cases], valid
            )
            team = TerritoryScores.build(
                truth, [c.aided.distribution for c in cases], valid
            )
            pairs.append((alone, team))

        def change(indices: Ints) -> float | None:
            differences = []
            for alone, team in pairs:
                before = alone.subset(indices).macro()
                after = team.subset(indices).macro()
                if before is None or after is None:
                    return None
                differences.append(after - before)
            return 100 * sum(differences) / len(differences)

        interval = bootstrap(self.order, change, replicates, seed)
        return {
            "aided_minus_unaided_pp": asdict(interval),
            "resampling_unit": "shared case",
            "reader_weighting": "equal",
        }

    def summary(self) -> dict[str, object]:
        changed = [r for r in self.pairs if r.first_call != r.aided.call]
        return {
            "n_cases": len(self.order),
            "n_readers": len(self.by_reader),
            "unaided": {k: self.reader(k, False) for k in self.by_reader},
            "aided": {k: self.reader(k, True) for k in self.by_reader},
            "pairwise_unaided": self.pairwise(False),
            "pairwise_aided": self.pairwise(True),
            "changed_reads": len(changed),
            "reads": len(self.pairs),
            "cases_with_any_change": len({p.case for p in changed}),
            "paired_time_change_seconds": distribution(
                [r.aided.seconds - r.unaided.seconds for r in self.pairs]
            ),
        }

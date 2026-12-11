from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .anatomy import Reference, Territory, choose_reference
from .cohort import boolean, fields, objects, token
from .reader_study import agreement


@dataclass(frozen=True)
class Reading:
    reader: str
    presence: bool
    territory: Territory | None

    @classmethod
    def parse(cls, data: dict[str, Any]) -> Reading:
        fields(data, "reader presence territory")
        point = boolean(data["presence"])
        territory = None if data["territory"] is None else Territory(data["territory"])
        if not point and territory is not None:
            raise ValueError("Negative reading cannot name a feeding route")
        return cls(token(data["reader"]), point, territory)

    @property
    def category(self) -> str:
        if self.territory is not None:
            return self.territory.value
        return "indeterminate" if self.presence else "absent"


@dataclass(frozen=True)
class Adjudication:
    study: str
    point_code: str
    reference: Reference
    initial: tuple[Reading, ...]
    decision: Reading
    fourth_reader: str | None

    @classmethod
    def parse(cls, data: dict[str, Any]) -> Adjudication:
        fields(
            data,
            "study point_code catheter_in_episode protocol_duplex initial decision fourth_reader",
        )
        ref = choose_reference(
            boolean(data["catheter_in_episode"]), boolean(data["protocol_duplex"])
        )
        initial = tuple(Reading.parse(r) for r in data["initial"])
        decision = Reading.parse(data["decision"])
        adjudicator = (
            None if data["fourth_reader"] is None else token(data["fourth_reader"])
        )
        panel = cls(
            token(data["study"]),
            token(data["point_code"]),
            ref,
            initial,
            decision,
            adjudicator,
        )
        panel.check()
        return panel

    def check(self) -> None:
        initial = {r.reader for r in self.initial}
        if len(initial) != 3 or len(self.initial) != 3:
            raise ValueError("Expected three independent initial readings")
        disputed = len({r.category for r in self.initial}) > 1
        if self.fourth_reader is not None and self.fourth_reader in initial:
            raise ValueError("Fourth adjudicator must be independent")
        if disputed and self.fourth_reader is None:
            raise ValueError("Disagreement requires a recorded fourth adjudicator")
        if (
            not disputed
            and self.initial[0].category != self.decision.category
            and self.fourth_reader is None
        ):
            raise ValueError("Consensus override lacks adjudication")


def fleiss(panels: Sequence[Sequence[str]]) -> float | None:
    if not panels:
        raise ValueError("No readings")
    n = len(panels[0])
    if n < 2 or any(len(panel) != n for panel in panels):
        raise ValueError("Equal panel sizes of at least two are required")
    frequencies: Counter[str] = Counter()
    observed = 0.0
    for panel in panels:
        counts = Counter(panel)
        observed += sum(m * (m - 1) for m in counts.values()) / (n * (n - 1))
        frequencies.update(counts)
    observed /= len(panels)
    expected = sum((m / (n * len(panels))) ** 2 for m in frequencies.values())
    return (observed - expected) / (1 - expected) if expected < 1 - 1e-14 else None


class ReferenceAudit:
    def __init__(self, decisions: Sequence[Adjudication]) -> None:
        if not decisions:
            raise ValueError("Empty adjudication register")
        self.decisions = tuple(decisions)
        keys = {(d.study, d.point_code) for d in decisions}
        if len(keys) != len(decisions):
            raise ValueError("Duplicated candidate point")
        groups = {tuple(sorted(r.reader for r in d.initial)) for d in decisions}
        if len(groups) != 1:
            raise ValueError("Initial panel changed across candidate points")
        self.readers = next(iter(groups))
        for d in decisions:
            d.check()

    @classmethod
    def read(cls, path: Path) -> ReferenceAudit:
        return cls([Adjudication.parse(row) for row in objects(path)])

    def limb_presence(self) -> dict[str, dict[str, bool]]:
        presence: dict[str, dict[str, bool]] = {}
        for d in self.decisions:
            group = presence.setdefault(d.study, {})
            for v in d.initial:
                group[v.reader] = group.get(v.reader, False) or v.presence
        return presence

    def report(self) -> dict[str, object]:
        by_limb = self.limb_presence()
        limb_readings = [
            [str(group[r]) for r in self.readers] for group in by_limb.values()
        ]
        territory = [
            [r.category for r in d.initial]
            for d in self.decisions
            if d.decision.presence
        ]
        decision: dict[str, bool] = {}
        for d in self.decisions:
            decision[d.study] = decision.get(d.study, False) or d.decision.presence
        reference = [decision[limb] for limb in by_limb]
        vs_panel = {
            reader: agreement([group[reader] for group in by_limb.values()], reference)
            for reader in self.readers
        }
        return {
            "limbs": len(by_limb),
            "candidate_points": len(self.decisions),
            "positive_limbs": sum(reference),
            "fourth_reader_reviews": sum(
                d.fourth_reader is not None for d in self.decisions
            ),
            "reference_methods": dict(
                Counter(d.reference.value for d in self.decisions)
            ),
            "indeterminate_points": sum(
                d.decision.presence and d.decision.territory is None
                for d in self.decisions
            ),
            "presence_fleiss_kappa": fleiss(limb_readings),
            "territory_fleiss_kappa_on_confirmed_points": (
                fleiss(territory) if territory else None
            ),
            "reader_vs_consensus_presence": vs_panel,
        }

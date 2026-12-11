from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Territory(str, Enum):
    LEFT_OVARIAN = "left_ovarian"
    RIGHT_OVARIAN = "right_ovarian"
    UTERINE = "uterine_parauterine"
    PUDENDAL = "pudendal_perineal"
    GLUTEAL = "gluteal_obturator"
    ROUND = "round_ligament"


class Source(str, Enum):
    DEVELOPMENT = "development"
    EXTERNAL = "external"
    PROSPECTIVE = "prospective"


class Window(str, Enum):
    ARCHIVE = "archive"
    SILENT = "silent"
    VISIBLE = "visible"


class Reference(str, Enum):
    CATHETER = "catheter"
    DUPLEX = "duplex"


class Side(str, Enum):
    LEFT = "left"
    RIGHT = "right"
    BILATERAL = "bilateral"


class Pedicle(str, Enum):
    OVARIAN = "ovarian"
    INTERNAL_ILIAC = "internal_iliac"
    MIXED = "mixed"


TERRITORIES = tuple(Territory)
RECORD_FIELDS = (
    "age",
    "parity",
    "ceap",
    "prior_ablation",
    "presentation_source",
    "symptom_pattern",
)


@dataclass(frozen=True)
class Point:
    territory: Territory | None
    feeds_limb: bool
    consensus: bool

    @property
    def confirmed(self) -> bool:
        return self.feeds_limb and self.consensus


@dataclass(frozen=True)
class Panel:
    points: tuple[Point, ...]
    side: Side | None
    pedicle: Pedicle | None
    reference: Reference

    @property
    def confirmed(self) -> tuple[Point, ...]:
        return tuple(point for point in self.points if point.confirmed)

    @property
    def named(self) -> tuple[Territory, ...]:
        return tuple(p.territory for p in self.confirmed if p.territory is not None)

    @property
    def unknown_count(self) -> int:
        return sum(p.territory is None for p in self.confirmed)

    @property
    def presence(self) -> bool:
        return bool(self.confirmed)

    def targets(self) -> tuple[list[float], list[bool]]:
        named = set(self.named)
        labels = [float(t in named) for t in TERRITORIES]
        mask = [t in named or self.unknown_count == 0 for t in TERRITORIES]
        return labels, mask


@dataclass(frozen=True)
class Screening:
    atypical: bool | None
    exam_interval_days: int | None
    complete: bool | None
    diagnostic: bool | None
    records_available: bool | None
    prior_pelvic_intervention: bool | None

    def reasons(self) -> tuple[str, ...]:
        checks = {
            "saphenous_only": self.atypical is False,
            "outside_window": self.exam_interval_days is None
            or abs(self.exam_interval_days) > 90,
            "incomplete_protocol": self.complete is False,
            "non_diagnostic": self.diagnostic is False,
            "records_unavailable": self.records_available is False,
            "prior_pelvic_intervention": self.prior_pelvic_intervention is True,
        }
        return tuple(name for name, failed in checks.items() if failed)


def choose_reference(catheter_in_episode: bool, protocol_duplex: bool) -> Reference:
    if catheter_in_episode:
        return Reference.CATHETER
    if protocol_duplex:
        return Reference.DUPLEX
    raise ValueError("A reference examination is required")

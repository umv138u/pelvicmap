from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import Enum
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np

from .anatomy import Window
from .cohort import boolean, fields, objects, token
from .discrimination import Counts, ratio


class Action(str, Enum):
    REVISE = "revise_target"
    VENOGRAM = "additional_venogram"
    ASSESS = "embolisation_assessment"


class MissHarm(str, Enum):
    REINTERVENTION = "repeat_within_90_days"
    DELAY = "assessment_after_90_days"
    RECURRENCE = "recurrence_at_12_months"
    NONE = "no_documented_consequence"


class AlertHarm(str, Enum):
    IMAGING = "imaging_without_gain"
    DELAY = "delayed_index_procedure"
    CONTRAST = "contrast_exposure"
    NONE = "no_documented_consequence"


def instant(value: object) -> datetime | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError("Expected an offset timestamp")
    result = datetime.fromisoformat(value)
    if result.utcoffset() is None:
        raise ValueError("Event time lacks a UTC offset")
    return result


def seconds(first: datetime | None, last: datetime | None) -> float | None:
    if last is None:
        return None
    if first is None or last < first:
        raise ValueError("Event precedes its origin")
    return (last - first).total_seconds()


@dataclass(frozen=True)
class Timeline:
    completed: datetime
    scored: datetime | None
    opened: datetime | None
    acknowledged: datetime | None
    decided: datetime | None
    assessed: datetime | None
    reference_completed: datetime | None

    @classmethod
    def parse(cls, row: dict[str, Any]) -> Timeline:
        fields(
            row,
            "completed scored opened acknowledged decided assessed reference_completed",
        )
        times = {key: instant(v) for key, v in row.items()}
        if times["completed"] is None:
            raise ValueError("Index duplex time required")
        return cls(
            times["completed"],
            times["scored"],
            times["opened"],
            times["acknowledged"],
            times["decided"],
            times["assessed"],
            times["reference_completed"],
        )

    def intervals(self) -> dict[str, float | None]:
        return {
            "latency_s": seconds(self.completed, self.scored),
            "opening_s": seconds(self.scored, self.opened),
            "acknowledgement_s": seconds(self.scored, self.acknowledged),
            "decision_s": seconds(self.scored, self.decided),
            "assessment_s": seconds(self.completed, self.assessed),
            "reference_s": seconds(self.completed, self.reference_completed),
        }


@dataclass(frozen=True)
class Event:
    limb: str
    site: str
    phase: Window
    eligible: bool
    timeline: Timeline
    alert: bool | None
    abstained: bool | None
    positive: bool | None
    actions: frozenset[Action]
    extra_seconds: float | None

    def __post_init__(self) -> None:
        token(self.limb)
        token(self.site)
        if self.phase == Window.ARCHIVE:
            raise ValueError("Prospective events need a phase")
        values = self.timeline.intervals()
        scored = self.timeline.scored is not None
        if scored and not self.eligible:
            raise ValueError("Ineligible study counted as scored")
        if scored != (self.alert is not None) or scored != (self.abstained is not None):
            raise ValueError("Scored studies require alert and abstention observations")
        if (self.positive is None) != (self.timeline.reference_completed is None):
            raise ValueError("Completed reference and presence label must agree")
        if self.actions and self.timeline.decided is None:
            raise ValueError("A documented change needs its decision time")
        if self.phase == Window.SILENT and (
            any(
                values[k] is not None
                for k in ("opening_s", "acknowledgement_s", "decision_s")
            )
            or self.actions
        ):
            raise ValueError("Silent scores cannot have display interactions")
        if self.extra_seconds is not None:
            if (
                self.phase != Window.VISIBLE
                or not scored
                or not np.isfinite(self.extra_seconds)
                or self.extra_seconds < 0
            ):
                raise ValueError("Invalid additional reading time")

    @classmethod
    def parse(cls, row: dict[str, Any]) -> Event:
        fields(
            row,
            "limb site phase eligible timeline alert abstained positive actions extra_seconds",
        )
        optional = [
            None if row[k] is None else boolean(row[k])
            for k in ("alert", "abstained", "positive")
        ]
        raw = row["actions"]
        if not isinstance(raw, list) or len(set(raw)) != len(raw):
            raise ValueError("Actions must be a list of distinct decisions")
        return cls(
            token(row["limb"]),
            token(row["site"]),
            Window(row["phase"]),
            boolean(row["eligible"]),
            Timeline.parse(row["timeline"]),
            optional[0],
            optional[1],
            optional[2],
            frozenset(Action(a) for a in raw),
            row["extra_seconds"],
        )


def distribution(values: Sequence[float]) -> dict[str, float | int | None]:
    if not values:
        return {"n": 0, "q25": None, "median": None, "q75": None, "p95": None}
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite interval")
    q25, median, q75, p95 = np.quantile(values, [0.25, 0.5, 0.75, 0.95])
    return {
        "n": len(values),
        "q25": float(q25),
        "median": float(median),
        "q75": float(q75),
        "p95": float(p95),
    }


def fraction(count: int, total: int) -> dict[str, float | int | None]:
    if not 0 <= count <= total:
        raise ValueError("Count falls outside its denominator")
    return {"count": count, "denominator": total, "per_100": ratio(100 * count, total)}


class ObservationWindow:
    def __init__(self, events: Sequence[Event]) -> None:
        if not events or len({e.limb for e in events}) != len(events):
            raise ValueError("Event ledger is empty or contains repeated limbs")
        self.events = tuple(events)
        self.eligible = tuple(e for e in events if e.eligible)
        self.scored = tuple(e for e in self.eligible if e.timeline.scored is not None)
        self.completed = tuple(e for e in self.scored if e.positive is not None)
        self.visible = tuple(e for e in self.scored if e.phase == Window.VISIBLE)

    @classmethod
    def read(cls, path: Path) -> ObservationWindow:
        return cls([Event.parse(row) for row in objects(path)])

    def intervals(self) -> dict[str, object]:
        measures: dict[str, list[float]] = {}
        for event in self.scored:
            for name, value in event.timeline.intervals().items():
                target = measures.setdefault(name, [])
                if value is not None:
                    target.append(value)
        return {k: distribution(v) for k, v in measures.items()}

    def actions(self) -> dict[str, object]:
        raised = [e for e in self.visible if e.alert]
        acted = [e for e in self.visible if e.actions]
        terms = {}
        for size in range(1, len(Action) + 1):
            for group in combinations(Action, size):
                label = " & ".join(a.value for a in group)
                terms[label] = sum(set(group) <= e.actions for e in self.visible)
        within_day = sum(
            e.timeline.opened is not None
            and e.timeline.scored is not None
            and e.timeline.opened - e.timeline.scored <= timedelta(days=1)
            for e in self.visible
        )
        return {
            "visible_scored": len(self.visible),
            "alerts": fraction(len(raised), len(self.visible)),
            "true_alerts_among_completed_alerts": fraction(
                sum(e.positive is True for e in raised),
                sum(e.positive is not None for e in raised),
            ),
            "false_alerts_among_completed_alerts": fraction(
                sum(e.positive is False for e in raised),
                sum(e.positive is not None for e in raised),
            ),
            "opened_in_24h": fraction(within_day, len(self.visible)),
            "acknowledged": fraction(
                sum(e.timeline.acknowledged is not None for e in self.visible),
                len(self.visible),
            ),
            "change_union": fraction(len(acted), len(self.visible)),
            "alerts_without_change": fraction(
                sum(not e.actions for e in raised), len(raised)
            ),
            "action_intersections": terms,
            "additional_reading_seconds": distribution(
                [e.extra_seconds for e in self.visible if e.extra_seconds is not None]
            ),
        }

    def summarize(self) -> dict[str, object]:
        n = len(self.scored)
        flagged = [e for e in self.completed if e.abstained]
        named = [e for e in self.completed if not e.abstained]

        def miss_rate(events: Sequence[Event]) -> dict[str, float | int | None]:
            positive = [e for e in events if e.positive]
            return fraction(sum(e.alert is False for e in positive), len(positive))

        counts = Counts.measure(
            [e.positive is True for e in self.completed],
            [e.alert is True for e in self.completed],
        )
        return {
            "coverage": fraction(n, len(self.eligible)),
            "unscored": len(self.eligible) - n,
            "alerts": fraction(sum(e.alert is True for e in self.scored), n),
            "abstention": fraction(sum(e.abstained is True for e in self.scored), n),
            "reference_completion": fraction(len(self.completed), n),
            "binary_on_completed": counts.audit(),
            "miss_among_positive_abstentions": miss_rate(flagged),
            "miss_among_positive_nonabstentions": miss_rate(named),
            "intervals": self.intervals(),
            "visible_decisions": self.actions(),
        }


@dataclass(frozen=True)
class Miss:
    limb: str
    point: str
    territory: str | None
    harm: MissHarm


@dataclass(frozen=True)
class FalseAlert:
    limb: str
    harm: AlertHarm


def safety_register(
    window: ObservationWindow,
    misses: Sequence[Miss],
    false_alerts: Sequence[FalseAlert],
) -> dict[str, object]:
    from .anatomy import Territory

    silent = [e for e in window.completed if e.phase == Window.SILENT]
    missed = {e.limb for e in silent if e.positive and not e.alert}
    false = {e.limb for e in silent if not e.positive and e.alert}
    if {m.limb for m in misses} != missed or {a.limb for a in false_alerts} != false:
        raise ValueError("Register does not cover the completed silent-phase errors")
    if len({(m.limb, m.point) for m in misses}) != len(misses) or len(false) != len(
        false_alerts
    ):
        raise ValueError("Duplicate entry in the harm register")
    harms: dict[str, MissHarm] = {}
    by_territory: dict[str, list[Miss]] = {}
    for m in misses:
        if m.territory is not None:
            Territory(m.territory)
        if harms.setdefault(m.limb, m.harm) != m.harm:
            raise ValueError("A limb has conflicting primary consequences")
        by_territory.setdefault(m.territory or "indeterminate", []).append(m)
    return {
        "miss_rate_among_positive_limbs": fraction(
            len(missed), sum(e.positive is True for e in silent)
        ),
        "miss_harm_among_positive_limbs": fraction(
            sum(h != MissHarm.NONE for h in harms.values()),
            sum(e.positive is True for e in silent),
        ),
        "false_alert_harm_among_negative_limbs": fraction(
            sum(a.harm != AlertHarm.NONE for a in false_alerts),
            sum(e.positive is False for e in silent),
        ),
        "missed_limbs": len(missed),
        "missed_points": len(misses),
        "limb_consequences": dict(Counter(h.value for h in harms.values())),
        "false_alert_consequences": dict(Counter(a.harm.value for a in false_alerts)),
        "point_harm_by_territory": {
            k: fraction(sum(m.harm != MissHarm.NONE for m in group), len(group))
            for k, group in by_territory.items()
        },
    }

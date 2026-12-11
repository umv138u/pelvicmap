from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date, timedelta

from .anatomy import Source
from .calibration import logistic_fit
from .discrimination import ratio
from .prospective import Event, ObservationWindow
from .scorecards import Card, Series


@dataclass(frozen=True)
class AuditSample:
    site: str | None
    start: date
    through: date
    scored: int
    reference_complete: int
    macro_auroc: float | None
    calibration_slope: float | None
    alerts_per_100: float | None
    action_per_100_visible: float | None

    def boundary(self) -> dict[str, object]:
        reasons = []
        if self.macro_auroc is not None and self.macro_auroc < 0.84:
            reasons.append("two_week_auroc")
        if (
            self.calibration_slope is not None
            and not 0.80 <= self.calibration_slope <= 1.20
        ):
            reasons.append("two_week_slope")
        if self.through - self.start != timedelta(days=13):
            raise ValueError("Suspension criterion requires a fourteen-day window")
        return {
            "crossed": (
                True
                if reasons
                else (
                    None
                    if self.macro_auroc is None or self.calibration_slope is None
                    else False
                )
            ),
            "reasons": reasons,
        }


class Review:
    def __init__(self, events: ObservationWindow, scored: Series) -> None:
        self.events = events
        self.cards = {c.limb: c for c in scored.cards}
        if set(self.cards) != {e.limb for e in events.scored}:
            raise ValueError("Event and score ledgers cover different examinations")
        for event in events.scored:
            c = self.cards[event.limb]
            if (
                c.source != Source.PROSPECTIVE
                or c.window != event.phase
                or c.site != event.site
                or c.acquired != event.timeline.completed.date()
            ):
                raise ValueError("Mismatch between score and acquisition context")
            if event.positive is not None and bool(c.points) != event.positive:
                raise ValueError("Event and score references disagree")

    def sample(
        self, start: date, through: date, site: str | None = None
    ) -> AuditSample:
        if through < start:
            raise ValueError("Reversed observation interval")
        events: list[Event] = []
        completed: list[Card] = []
        for e in self.events.scored:
            scored = e.timeline.scored
            if (
                scored is None
                or not start <= scored.date() <= through
                or site is not None
                and site != e.site
            ):
                continue
            events.append(e)
            when = e.timeline.reference_completed
            if when is not None and when.date() <= through:
                completed.append(self.cards[e.limb])
        area = slope = None
        if completed:
            series = Series(completed)
            area = series.named.macro()
            slope = logistic_fit(series.positive, series.presence).slope
        visible = [e for e in events if e.phase.value == "visible"]
        acted = sum(
            bool(e.actions)
            and e.timeline.decided is not None
            and e.timeline.decided.date() <= through
            for e in visible
        )
        return AuditSample(
            site,
            start,
            through,
            len(events),
            len(completed),
            area,
            slope,
            ratio(100 * sum(e.alert is True for e in events), len(events)),
            ratio(100 * acted, len(visible)),
        )

    def rolling(
        self, first_end: date, last_end: date, site: str | None = None
    ) -> Iterator[AuditSample]:
        day = first_end
        while day <= last_end:
            yield self.sample(day - timedelta(days=13), day, site)
            day += timedelta(days=1)

    def monthly(
        self, first_month: date, last_day: date, site: str | None = None
    ) -> Iterator[AuditSample]:
        begin = first_month.replace(day=1)
        while begin <= last_day:
            following = (begin.replace(day=28) + timedelta(days=4)).replace(day=1)
            yield self.sample(begin, min(last_day, following - timedelta(days=1)), site)
            begin = following

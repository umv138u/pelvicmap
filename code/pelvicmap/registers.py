from __future__ import annotations

import csv
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from .acquisition_files import available_inputs
from .anatomy import (
    Panel,
    Pedicle,
    Point,
    Screening,
    Side,
    Source,
    Territory,
    Window,
    choose_reference,
)
from .cohort import Encounter, composition, resolve_archive, token, validate_encounters


def csv_rows(
    path: Path, columns: str, optional: tuple[str, ...] = ()
) -> Iterator[dict[str, str]]:
    expected = set(columns.split())
    if not path.is_file():
        raise ValueError(f"Missing required study register {path.name}")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        names = reader.fieldnames or []
        if len(names) != len(set(names)) or set(names) not in (
            expected,
            expected.union(optional),
        ):
            raise ValueError(
                f"Column names differ from the documented {path.name} layout"
            )
        for line, row in enumerate(reader, 2):
            if None in row or any(v is None for v in row.values()):
                raise ValueError(f"Invalid column count in {path.name} at row {line}")
            yield {k: v.strip() for k, v in row.items()}


def flag(value: str) -> bool:
    if value not in ("0", "1"):
        raise ValueError("Expected a 0 or 1 indicator in the study export")
    return value == "1"


def study_window(source: Source, site: str, region: str, acquired: date) -> Window:
    local = ("I", "II", "III")
    ranges = {
        Source.DEVELOPMENT: (
            tuple("ABCDEF"),
            local,
            date(2016, 1, 1),
            date(2024, 12, 31),
        ),
        Source.EXTERNAL: (("V", "W"), ("IV",), date(2022, 3, 1), date(2025, 6, 30)),
        Source.PROSPECTIVE: (
            ("A", "B", "C"),
            local,
            date(2025, 2, 1),
            date(2026, 1, 31),
        ),
    }
    sites, regions, start, end = ranges[source]
    if site not in sites or region not in regions or not start <= acquired <= end:
        raise ValueError(
            "Site, region or index date disagrees with declared manuscript cohort"
        )
    if source != Source.PROSPECTIVE:
        return Window.ARCHIVE
    return Window.SILENT if acquired < date(2025, 7, 1) else Window.VISIBLE


@dataclass(frozen=True)
class WorklistRow:
    limb: str
    patient: str
    site: str
    region: str
    source: Source
    acquired: date
    window: Window
    included: bool
    reasons: tuple[str, ...]

    @classmethod
    def parse(cls, row: dict[str, str]) -> WorklistRow:
        source = Source(row["source"])
        site, region = token(row["site"]), token(row["region"])
        acquired = date.fromisoformat(row["index_duplex_date"])
        window = study_window(source, site, region, acquired)
        values = (
            "atypical",
            "complete_protocol",
            "diagnostic",
            "records_available",
            "prior_pelvic_intervention",
        )
        reasons: tuple[str, ...]
        if source == Source.PROSPECTIVE:
            included = flag(row["prospective_scored"])
            reasons = () if included else ("eligible_unscored",)
        else:
            if row["prospective_scored"]:
                raise ValueError(
                    "A retrospective row cannot carry a prospective score flag"
                )
            assessment = row["qualifying_exam_date"]
            interval = (
                (date.fromisoformat(assessment) - acquired).days if assessment else None
            )
            flags = [flag(row[key]) if row[key] else None for key in values]
            screening = Screening(
                flags[0], interval, flags[1], flags[2], flags[3], flags[4]
            )
            reasons = screening.reasons()
            if not reasons and None in flags:
                raise ValueError(
                    "Retrospective eligibility is undetermined because screening fields are missing"
                )
            included = not reasons
        patient = token(row["patient"]) if included or row["patient"] else ""
        return cls(
            token(row["limb"]),
            patient,
            site,
            region,
            source,
            acquired,
            window,
            included,
            reasons,
        )


@dataclass(frozen=True)
class StudyExtract:
    screened: tuple[WorklistRow, ...]
    encounters: tuple[Encounter, ...]
    decision_masks_checked: frozenset[str]

    def summary(self) -> dict[str, Any]:
        result = {}
        for source in Source:
            work = [r for r in self.screened if r.source == source]
            rows = [r for r in self.encounters if r.source == source]
            reasons = Counter(reason for r in work for reason in r.reasons)
            strata = Counter((r.site, r.window.value) for r in rows)
            modalities = Counter(
                name
                for r in rows
                for name, seen in zip(
                    ("duplex", "venogram", "record"),
                    available_inputs(r.archive),
                    strict=True,
                )
                if seen
            )
            result[source.value] = {
                "decision_input_availability": {
                    name: {"available": modalities[name], "analysed_limbs": len(rows)}
                    for name in ("duplex", "venogram", "record")
                },
                **composition(rows),
                "screened": len(work),
                "decision_masks_checked": sum(
                    r.limb in self.decision_masks_checked for r in rows
                ),
                "excluded_or_unscored": len(work) - len(rows),
                "all_observed_reasons": dict(reasons),
                "site_phase": {f"{s}/{w}": n for (s, w), n in sorted(strata.items())},
            }
        return result

    def comparison(
        self, published: dict[str, Any], observed: dict[str, Any]
    ) -> list[dict[str, Any]]:
        if published.get("kind") != "published_aggregate_counts":
            raise ValueError("Expected the published cohort reference")
        comparisons = []

        def measure(source: Source, key: str, n: int, expected: int) -> None:
            comparisons.append(
                {
                    "cohort": source.value,
                    "measure": key,
                    "extract": n,
                    "paper": expected,
                    "difference": n - expected,
                }
            )

        for source in Source:
            current = observed[source.value]
            expected = published["cohorts"][source.value]
            for key in ("limbs", "patients", "regions"):
                measure(source, key, current[key], expected[key])
            measure(source, "sites", len(current["sites"]), expected["sites"])
            measure(
                source,
                "screened",
                current["screened"],
                expected["screening_flow"]["screened"],
            )
            if source == Source.EXTERNAL:
                for site, reference in published["external_sites"].items():
                    if site != "Pooled":
                        measure(
                            source,
                            "site/" + site,
                            current["sites"].get(site, 0),
                            reference["limbs"],
                        )
            elif source == Source.PROSPECTIVE:
                for site, phases in published["prospective_site_phase"].items():
                    for phase, limbs in phases.items():
                        stratum = f"{site}/{phase}"
                        measure(
                            source,
                            stratum,
                            current["site_phase"].get(stratum, 0),
                            limbs,
                        )
            else:
                periods = published["development_periods"]
                for span, limbs in periods.items():
                    a, b = map(int, span.split("–"))
                    n = sum(
                        r.source == source and a <= r.acquired.year <= b
                        for r in self.encounters
                    )
                    measure(source, span, n, limbs)
        return comparisons


def load_extract(directory: Path) -> StudyExtract:
    columns = "limb patient site region source index_duplex_date qualifying_exam_date atypical complete_protocol diagnostic records_available prior_pelvic_intervention prospective_scored"
    worklist = {}
    site_regions: dict[str, str] = {}
    for row in csv_rows(directory / "screening.csv", columns):
        record = WorklistRow.parse(row)
        if record.limb in worklist:
            raise ValueError("Repeated limb in screening register")
        if site_regions.setdefault(record.site, record.region) != record.region:
            raise ValueError("Conflicting site regions in screening register")
        worklist[record.limb] = record
    if not worklist:
        raise ValueError("Empty screening register")
    included = {r.limb for r in worklist.values() if r.included}
    point_ids = set()
    by_limb: dict[str, list[Point]] = defaultdict(list)
    for row in csv_rows(directory / "points.csv", "limb point territory"):
        limb = token(row["limb"])
        key = (limb, token(row["point"]))
        if limb not in worklist or key in point_ids:
            raise ValueError("Unexpected or duplicate adjudicated point in export")
        point_ids.add(key)
        if limb not in included:
            continue
        territory = (
            None if row["territory"] == "indeterminate" else Territory(row["territory"])
        )
        by_limb[limb].append(Point(territory, True, True))
    encounters = []
    completed = set()
    reading_ids: set[str] = set()
    ref_cols = "limb protocol archive catheter_in_episode protocol_duplex confirmed_points side pedicle"
    mask_columns = ("duplex_at_decision", "venogram_at_decision", "record_at_decision")
    checked = set()
    for row in csv_rows(directory / "readings.csv", ref_cols, mask_columns):
        limb = token(row["limb"])
        if limb not in worklist or limb in reading_ids:
            raise ValueError("Unexpected or repeated adjudicated reading")
        reading_ids.add(limb)
        if limb not in included:
            continue
        completed.add(limb)
        episode = worklist[limb]
        points = tuple(by_limb[limb])
        if (
            not row["confirmed_points"].isascii()
            or not row["confirmed_points"].isdecimal()
            or int(row["confirmed_points"]) != len(points)
        ):
            raise ValueError(
                "Confirmed point count disagrees with linked point register"
            )
        side = Side(row["side"]) if row["side"] else None
        pedicle = Pedicle(row["pedicle"]) if row["pedicle"] else None
        if not points and (side is not None or pedicle is not None):
            raise ValueError("Negative reading has a side or pedicle")
        reference = choose_reference(
            flag(row["catheter_in_episode"]), flag(row["protocol_duplex"])
        )
        archive = resolve_archive(row["archive"], directory)
        if mask_columns[0] in row:
            if tuple(flag(row[k]) for k in mask_columns) != available_inputs(archive):
                raise ValueError(
                    "Archived modalities disagree with availability at the decision point"
                )
            checked.add(limb)
        encounters.append(
            Encounter(
                limb,
                episode.patient,
                episode.site,
                episode.region,
                episode.acquired,
                token(row["protocol"]),
                episode.source,
                episode.window,
                archive,
                Panel(points, side, pedicle, reference),
            )
        )
    if completed != included:
        raise ValueError("One adjudicated reading is required for every included limb")
    rows = tuple(encounters)
    if rows:
        validate_encounters(rows)
    return StudyExtract(tuple(worklist.values()), rows, frozenset(checked))

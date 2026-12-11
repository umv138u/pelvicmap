from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import TypeVar

from .anatomy import Panel, Pedicle, Point, Reference, Side, Source, Territory, Window


@dataclass(frozen=True)
class Encounter:
    limb: str
    patient: str
    site: str
    region: str
    acquired: date
    protocol: str
    source: Source
    window: Window
    archive: Path
    panel: Panel


def token(value: object) -> str:
    if not isinstance(value, str) or not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", value
    ):
        raise ValueError("Expected an opaque study code")
    return value


def boolean(value: object) -> bool:
    if type(value) is not bool:
        raise ValueError("Expected a boolean")
    return value


def mapping(value: object) -> dict[str, object]:
    if not isinstance(value, dict) or not all(isinstance(k, str) for k in value):
        raise ValueError("Expected an object with text keys")
    return dict(value)


def fields(row: dict[str, object], keys: str) -> None:
    expected = set(keys.split())
    if set(row) != expected:
        raise ValueError("Fields differ from the research schema")


def objects(path: Path) -> Iterator[dict[str, object]]:
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                yield mapping(json.loads(line))
            except (ValueError, TypeError) as exc:
                raise ValueError(f"Invalid JSON object on line {line_number}") from exc


def parse_panel(value: object) -> Panel:
    row = mapping(value)
    fields(row, "points side pedicle reference")
    entries = row["points"]
    if not isinstance(entries, list):
        raise ValueError("Expected a list of adjudicated points")
    points = []
    for entry in entries:
        item = mapping(entry)
        fields(item, "territory feeds_limb consensus")
        name = item["territory"]
        territory = None if name is None else Territory(name)
        points.append(
            Point(territory, boolean(item["feeds_limb"]), boolean(item["consensus"]))
        )
    panel = Panel(
        tuple(points),
        None if row["side"] is None else Side(row["side"]),
        None if row["pedicle"] is None else Pedicle(row["pedicle"]),
        Reference(row["reference"]),
    )
    if not panel.presence and (panel.side is not None or panel.pedicle is not None):
        raise ValueError("Anatomical attributes need a confirmed point")
    return panel


def resolve_archive(payload: object, directory: Path) -> Path:
    if not isinstance(payload, str):
        raise ValueError("Expected an archive filename")
    relative = Path(payload)
    if relative.is_absolute() or ".." in relative.parts or not relative.parts:
        raise ValueError("Expected a relative acquisition location")
    resolved = (directory / relative).resolve()
    if (
        not resolved.is_relative_to(directory.resolve())
        or resolved == directory.resolve()
        or not (resolved.is_dir() or resolved.is_file() and relative.suffix == ".npz")
    ):
        raise ValueError("Archive is missing or outside the cohort directory")
    return resolved


def encounter(row: dict[str, object], directory: Path) -> Encounter:
    fields(
        row, "limb patient site region acquired protocol source window archive panel"
    )
    resolved = resolve_archive(row["archive"], directory)
    source = Source(row["source"])
    window = Window(row["window"])
    if (source == Source.PROSPECTIVE) == (window == Window.ARCHIVE):
        raise ValueError("Incompatible cohort and observation window")
    return Encounter(
        token(row["limb"]),
        token(row["patient"]),
        token(row["site"]),
        token(row["region"]),
        date.fromisoformat(str(row["acquired"])),
        token(row["protocol"]),
        source,
        window,
        resolved,
        parse_panel(row["panel"]),
    )


def read_cohort(path: Path) -> tuple[Encounter, ...]:
    if path.is_dir():
        from .registers import load_extract

        rows = load_extract(path).encounters
        if not rows:
            raise ValueError("No included limbs in the supplied export")
        return rows
    return validate_encounters(
        tuple(encounter(row, path.parent) for row in objects(path))
    )


def validate_encounters(rows: tuple[Encounter, ...]) -> tuple[Encounter, ...]:
    if not rows:
        raise ValueError("Empty cohort")
    for values in ([r.limb for r in rows], [r.archive for r in rows]):
        if len(set(values)) != len(values):
            raise ValueError("A limb or acquisition occurs twice")
    sites: dict[str, str] = {}
    patients: dict[str, Source] = {}
    external = {r.region for r in rows if r.source == Source.EXTERNAL}
    for r in rows:
        if sites.setdefault(r.site, r.region) != r.region:
            raise ValueError("Conflicting site regions")
        if patients.setdefault(r.patient, r.source) != r.source:
            raise ValueError("Patient appears in multiple cohorts")
        if r.region in external and r.source != Source.EXTERNAL:
            raise ValueError("External region overlaps another cohort")
    return rows


T = TypeVar("T")


def group_by(values: Iterable[T], keys: Iterable[str]) -> dict[str, list[T]]:
    groups: dict[str, list[T]] = defaultdict(list)
    for key, value in zip(keys, values, strict=True):
        groups[key].append(value)
    return dict(groups)


def composition(rows: Iterable[Encounter]) -> dict[str, object]:
    sample = tuple(rows)
    named = Counter(t.value for row in sample for t in row.panel.named)
    by_site = Counter(row.site for row in sample)
    return {
        "limbs": len(sample),
        "patients": len({row.patient for row in sample}),
        "regions": len({row.region for row in sample}),
        "sites": dict(by_site),
        "positive_limbs": sum(row.panel.presence for row in sample),
        "named_points": dict(named),
        "indeterminate_points": sum(row.panel.unknown_count for row in sample),
        "all_points": sum(len(row.panel.confirmed) for row in sample),
    }

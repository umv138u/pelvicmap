from __future__ import annotations

import csv
import hashlib
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import cast

import numpy as np

from .anatomy import RECORD_FIELDS

TRACE = frozenset(("cine", "spectral", "calibre"))
VOLUME = frozenset(("volume", "spacing"))
PLANES = ("axial_mip", "coronal_mip", "sagittal_mip")
PROJECTIONS = frozenset((*PLANES, "mip_source_spacing"))
CHANNELS = TRACE | VOLUME | PROJECTIONS | {"record"}
FLAG_NAMES = tuple(f"availability_{i:02d}" for i in range(1, 19))


def modality_mask(keys: set[str]) -> tuple[bool, bool, bool]:
    if not keys or keys.difference(CHANNELS):
        raise ValueError("Empty archive or unknown acquisition channel")
    if keys & VOLUME and keys & PROJECTIONS:
        raise ValueError("Provide one venographic representation per acquisition")
    venous = PROJECTIONS if keys & PROJECTIONS else VOLUME
    for group in (TRACE, venous, {"record"}):
        if group & keys and not group <= keys:
            raise ValueError("Incomplete modality")
    return TRACE <= keys, venous <= keys, "record" in keys


def available_inputs(path: Path) -> tuple[bool, bool, bool]:
    if path.is_dir():
        keys = {p.stem for p in file_parts(path)}
    else:
        with np.load(path, allow_pickle=False) as archive:
            keys = set(archive.files)
            if len(keys) != len(archive.files):
                raise ValueError("Duplicate channel in acquisition archive")
    return modality_mask(keys)


def file_parts(directory: Path) -> list[Path]:
    paths = sorted(directory.iterdir())
    for path in paths:
        if (
            path.is_symlink()
            or not path.is_file()
            or not (
                path.name == "record.csv"
                or path.suffix == ".npy"
                and path.stem in CHANNELS
            )
        ):
            raise ValueError("Unsupported file in the scoped acquisition directory")
    if not paths:
        raise ValueError("Empty acquisition directory")
    if {p.name for p in paths} >= {"record.npy", "record.csv"}:
        raise ValueError("Duplicate structured record")
    return paths


def chart(path: Path) -> np.ndarray:
    columns = (*RECORD_FIELDS, *FLAG_NAMES)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        header = reader.fieldnames or []
        if len(header) != len(columns) or set(header) != set(columns):
            raise ValueError(
                "Record columns must name six clinical fields and eighteen availability flags"
            )
        rows = list(reader)
    if len(rows) != 1 or None in rows[0] or any(v is None for v in rows[0].values()):
        raise ValueError("Expected one complete structured record for the limb")
    row = rows[0]
    ceap = row["ceap"].strip()
    if len(ceap) == 2 and ceap[0] == "C" and ceap[1] in "0123456":
        row["ceap"] = ceap[1]
    return np.array([float(row[name]) for name in columns], dtype=np.float32)


@contextmanager
def open_channels(path: Path) -> Iterator[Mapping[str, np.ndarray]]:
    if path.is_dir():
        parts = file_parts(path)
        arrays = {
            p.stem: (
                chart(p)
                if p.suffix == ".csv"
                else np.load(p, allow_pickle=False, mmap_mode="r")
            )
            for p in parts
        }
        yield arrays
    else:
        with np.load(path, allow_pickle=False) as archive:
            if len(archive.files) != len(set(archive.files)):
                raise ValueError("Duplicate channel in acquisition archive")
            yield cast(Mapping[str, np.ndarray], archive)


def acquisition_digest(path: Path) -> str:
    if path.is_file():
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()
    fingerprint = hashlib.sha256()
    for part in file_parts(path):
        with part.open("rb") as stream:
            fingerprint.update(part.name.encode() + b"\0")
            fingerprint.update(hashlib.file_digest(stream, "sha256").digest())
    return fingerprint.hexdigest()

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass

from .acquisition_files import acquisition_digest
from .anatomy import Source
from .cohort import Encounter, group_by


@dataclass(frozen=True)
class Partition:
    train: tuple[Encounter, ...]
    validation: tuple[Encounter, ...]
    test: tuple[Encounter, ...]

    def check(self) -> None:
        seen: set[str] = set()
        for part in (self.train, self.validation, self.test):
            if not part or any(r.source != Source.DEVELOPMENT for r in part):
                raise ValueError("Development fold is empty or contains later cohorts")
            patients = {r.patient for r in part}
            if seen.intersection(patients):
                raise ValueError("Patient crosses a fold boundary")
            seen.update(patients)

    def fingerprint(self) -> str:
        digest = hashlib.sha256()
        for i, part in enumerate((self.train, self.validation, self.test)):
            for row in part:
                descriptor = asdict(row)
                descriptor.pop("archive")
                descriptor["acquired"] = row.acquired.isoformat()
                checksum = acquisition_digest(row.archive)
                digest.update(
                    json.dumps([i, descriptor, checksum], sort_keys=True).encode()
                )
        return digest.hexdigest()


def assign_folds(rows: Sequence[Encounter], folds: int, seed: int) -> dict[str, int]:
    if folds < 3:
        raise ValueError("Training, validation and test need separate folds")
    development = [r for r in rows if r.source == Source.DEVELOPMENT]
    people = group_by(development, (r.patient for r in development))
    if len(people) < folds:
        raise ValueError("Fewer patients than requested folds")
    order = sorted(people)
    random.Random(seed).shuffle(order)
    order.sort(key=lambda p: -len(people[p]))
    sizes = [0] * folds
    by_site: list[Counter[str]] = [Counter() for _ in sizes]
    assignment = {}
    for patient in order:
        family = people[patient]
        counts = Counter(r.site for r in family)
        selected = min(
            range(folds),
            key=lambda i: (
                sizes[i],
                sum(by_site[i][s] * n for s, n in counts.items()),
                i,
            ),
        )
        sizes[selected] += len(family)
        by_site[selected].update(counts)
        assignment[patient] = selected
    return assignment


def split(
    rows: Sequence[Encounter],
    assignment: dict[str, int],
    test_fold: int,
    folds: int = 5,
) -> Partition:
    if not 0 <= test_fold < folds:
        raise ValueError("Test fold out of range")
    val = (test_fold + 1) % folds
    parts: list[list[Encounter]] = [[], [], []]
    for row in rows:
        if row.source != Source.DEVELOPMENT:
            continue
        label = assignment[row.patient]
        if not 0 <= label < folds:
            raise ValueError("Invalid fold assignment")
        index = 2 if label == test_fold else 1 if label == val else 0
        parts[index].append(row)
    result = Partition(tuple(parts[0]), tuple(parts[1]), tuple(parts[2]))
    result.check()
    return result


def unseen_protocols(
    train: Sequence[Encounter], evaluation: Sequence[Encounter]
) -> list[int]:
    known = {r.protocol for r in train}
    return [i for i, r in enumerate(evaluation) if r.protocol not in known]


def one_limb(rows: Sequence[Encounter]) -> tuple[Encounter, ...]:
    first: dict[str, Encounter] = {}
    for row in sorted(rows, key=lambda r: (r.acquired, r.limb)):
        first.setdefault(row.patient, row)
    return tuple(first.values())


def leave_period_out(
    rows: Sequence[Encounter], start: int, end: int
) -> tuple[tuple[Encounter, ...], tuple[Encounter, ...]]:
    if start > end:
        raise ValueError("Reversed time interval")
    development = [r for r in rows if r.source == Source.DEVELOPMENT]
    test = tuple(r for r in development if start <= r.acquired.year <= end)
    people = {r.patient for r in test}
    training = tuple(r for r in development if r.patient not in people)
    if not training or not test:
        raise ValueError("Temporal comparison needs two populated periods")
    return training, test

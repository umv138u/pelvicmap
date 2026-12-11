from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor
from torch.utils.data import Dataset

from .acquisition import Examination, Grid, read_exam
from .anatomy import Pedicle, Side
from .cohort import Encounter
from .normalization import SiteScales
from .randomisation import perturb


@dataclass(frozen=True)
class Labels:
    named: Tensor
    valid: Tensor
    any_point: Tensor
    side: Tensor
    pedicle: Tensor
    uncertain: Tensor

    def tensors(self) -> tuple[Tensor, ...]:
        return (
            self.named,
            self.valid,
            self.any_point,
            self.side,
            self.pedicle,
            self.uncertain,
        )

    def to(self, device: torch.device) -> Labels:
        return Labels(*(v.to(device) for v in self.tensors()))


@dataclass(frozen=True)
class Batch:
    exam: Examination
    labels: Labels
    rows: tuple[Encounter, ...]

    def to(self, device: torch.device) -> Batch:
        exam = self.exam
        moved = Examination(*(t.to(device) for t in (*exam.inputs(), exam.present)))
        return Batch(moved, self.labels.to(device), self.rows)


def labels(row: Encounter) -> Labels:
    named, valid = row.panel.targets()
    panel = row.panel
    return Labels(
        torch.tensor(named),
        torch.tensor(valid, dtype=torch.bool),
        torch.tensor(float(panel.presence)),
        torch.tensor(-1 if panel.side is None else list(Side).index(panel.side)),
        torch.tensor(
            -1 if panel.pedicle is None else list(Pedicle).index(panel.pedicle)
        ),
        torch.tensor(float(panel.unknown_count > 0)),
    )


Item = tuple[Examination, Labels, Encounter]


class LimbDataset(Dataset[Item]):
    def __init__(
        self,
        rows: Sequence[Encounter],
        grid: Grid,
        scales: SiteScales,
        strength: float = 0.0,
        seed: int = 0,
    ) -> None:
        self.rows = tuple(rows)
        self.grid = grid
        self.scales = scales
        self.strength = strength
        self.seed = seed
        self.epoch = 0

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> Item:
        row = self.rows[index]
        exam = read_exam(row.archive, self.grid)
        generator = torch.Generator().manual_seed(
            self.seed + self.epoch * len(self.rows) + index
        )
        exam = perturb(exam, self.strength, generator)
        return self.scales.transform(row.site, exam), labels(row), row


def collate(items: Sequence[Item]) -> Batch:
    if not items:
        raise ValueError("Empty batch")
    exams, outcomes, rows = zip(*items, strict=True)
    inputs = [(*e.inputs(), e.present) for e in exams]
    exam = Examination(*(torch.stack(values) for values in zip(*inputs, strict=True)))
    target = Labels(
        *(
            torch.stack(values)
            for values in zip(*(y.tensors() for y in outcomes), strict=True)
        )
    )
    return Batch(exam, target, tuple(rows))

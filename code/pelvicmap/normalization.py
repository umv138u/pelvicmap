from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from .acquisition import Examination, Grid, read_exam
from .anatomy import Source
from .cohort import Encounter


@dataclass
class Moments:
    count: int
    mean: Tensor
    squared: Tensor

    @classmethod
    def empty(cls, width: int) -> Moments:
        return cls(
            0,
            torch.zeros(width, dtype=torch.float64),
            torch.zeros(width, dtype=torch.float64),
        )

    def add(self, value: Tensor) -> None:
        matrix = value.reshape(len(self.mean), -1).double()
        n = matrix.size(1)
        local_mean = matrix.mean(1)
        delta = local_mean - self.mean
        combined = self.count + n
        self.squared += ((matrix - local_mean[:, None]) ** 2).sum(
            1
        ) + delta.square() * self.count * n / combined
        self.mean += delta * n / combined
        self.count = combined

    def freeze(self) -> tuple[Tensor, Tensor]:
        if self.count == 0:
            raise ValueError("No observed values to normalise")
        scale = (self.squared / self.count).sqrt()
        return self.mean.float(), torch.where(scale > 1e-6, scale, 1.0).float()


@dataclass(frozen=True)
class Scale:
    means: tuple[Tensor, ...]
    scales: tuple[Tensor, ...]

    def apply(self, exam: Examination) -> Examination:
        values = []
        for i, value in enumerate(exam.inputs()):
            if not exam.present[i]:
                values.append(value)
                continue
            active = value[:6] if i == 2 else value
            broadcast = (len(active),) + (1,) * (active.ndim - 1)
            out = (active - self.means[i].reshape(broadcast)) / self.scales[i].reshape(
                broadcast
            )
            values.append(torch.cat((out, value[6:])) if i == 2 else out)
        return Examination(values[0], values[1], values[2], exam.present)


def accumulators() -> list[Moments]:
    return [Moments.empty(n) for n in (3, 1, 6)]


def update(moments: list[Moments], exam: Examination) -> None:
    for i, value in enumerate(exam.inputs()):
        if exam.present[i]:
            moments[i].add(value[:6] if i == 2 else value)


def pack(moments: list[Moments], fallback: Scale | None) -> Scale:
    values = []
    for i, item in enumerate(moments):
        if item.count:
            values.append(item.freeze())
        elif fallback is None:
            values.append(
                (
                    torch.zeros_like(item.mean).float(),
                    torch.ones_like(item.mean).float(),
                )
            )
        else:
            values.append((fallback.means[i], fallback.scales[i]))
    return Scale(tuple(x for x, _ in values), tuple(y for _, y in values))


@dataclass(frozen=True)
class SiteScales:
    sites: dict[str, Scale]
    pooled: Scale

    @classmethod
    def fit(cls, train: Sequence[Encounter], grid: Grid) -> SiteScales:
        if not train or any(r.source != Source.DEVELOPMENT for r in train):
            raise ValueError("Scales require development training rows")
        total = accumulators()
        local: dict[str, list[Moments]] = {}
        for row in train:
            exam = read_exam(row.archive, grid)
            if row.site not in local:
                local[row.site] = accumulators()
            update(local[row.site], exam)
            update(total, exam)
        pooled = pack(total, None)
        return cls({s: pack(v, pooled) for s, v in local.items()}, pooled)

    def transform(self, site: str, exam: Examination) -> Examination:
        return self.sites.get(site, self.pooled).apply(exam)

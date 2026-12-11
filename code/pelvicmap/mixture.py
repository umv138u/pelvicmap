from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from .acquisition import Examination
from .design import Design, Readers, Routing
from .readers import ExaminationReaders


@dataclass(frozen=True)
class Assignment:
    probability: Tensor
    indices: Tensor
    weights: Tensor
    retained: Tensor
    accepted: Tensor

    @property
    def counts(self) -> Tensor:
        return torch.bincount(
            self.indices[self.accepted], minlength=self.probability.size(1)
        )

    @property
    def entropy(self) -> Tensor:
        p = self.probability
        return -(p * p.clamp_min(torch.finfo(p.dtype).tiny).log()).sum(-1).mean()

    @property
    def imbalance(self) -> Tensor:
        k = self.probability.size(1)
        attempted = torch.bincount(self.indices.flatten(), minlength=k)
        fraction = attempted / attempted.sum()
        return k * (fraction * self.probability.mean(0)).sum()


def assign(
    logits: Tensor, selected: int, capacity: float, restrict: bool
) -> Assignment:
    if logits.ndim != 2 or not logits.size(0) or not 1 <= selected <= logits.size(1):
        raise ValueError("Invalid router matrix or routing depth")
    p = logits.softmax(-1)
    scores, indices = torch.topk(p, selected, dim=-1)
    accepted = torch.ones_like(indices, dtype=torch.bool)
    if restrict and selected > 1:
        limit = math.ceil(capacity * len(p) * selected / p.size(1))
        for expert in range(p.size(1)):
            rows, slots = torch.where(indices == expert)
            if len(rows) > limit:
                rank = scores[rows, slots].argsort(descending=True, stable=True)
                accepted[rows[rank[limit:]], slots[rank[limit:]]] = False
        orphan = ~accepted.any(dim=1)
        accepted[orphan, 0] = True
    kept = scores * accepted
    retained = kept.sum(1, keepdim=True)
    return Assignment(p, indices, kept / retained, retained[:, 0], accepted)


def head_parts(value: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    return value[:, :6], value[:, 6:7], value[:, 7:10], value[:, 10:13], value[:, 13:14]


def output_distribution(logits: Tensor) -> Tensor:
    named, presence, side, pedicle, uncertain = head_parts(logits)
    return torch.cat(
        (
            named.sigmoid(),
            presence.sigmoid(),
            side.softmax(1),
            pedicle.softmax(1),
            uncertain.sigmoid(),
        ),
        dim=1,
    )


@dataclass(frozen=True)
class Opinion:
    named: Tensor
    presence: Tensor
    side: Tensor
    pedicle: Tensor
    uncertain: Tensor
    assignment: Assignment | None

    @classmethod
    def unpack(cls, value: Tensor, assignment: Assignment | None = None) -> Opinion:
        named, presence, side, pedicle, uncertain = head_parts(value)
        return cls(named, presence[:, 0], side, pedicle, uncertain[:, 0], assignment)


class SparseOpinions(nn.Module):
    def __init__(self, readers: Readers, routing: Routing, modalities: int) -> None:
        super().__init__()
        self.routing = routing
        width = readers.width
        self.markers = nn.Parameter(torch.empty(6, width))
        nn.init.normal_(self.markers, std=0.02)
        extra = modalities if routing.use_mask else 0
        self.gate = nn.Linear((modalities + 6) * width + extra, routing.experts)
        self.experts = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(modalities * width, readers.expert_width),
                    nn.GELU(),
                    nn.Linear(readers.expert_width, 14),
                )
                for _ in range(routing.experts)
            ]
        )

    def forward(self, encoded: Tensor, mask: Tensor) -> Opinion:
        z = encoded.flatten(1)
        parts = [z, self.markers.reshape(1, -1).expand(len(z), -1)]
        if self.routing.use_mask:
            parts.append(mask.to(z.dtype))
        logits = self.gate(torch.cat(parts, dim=1))
        choices = assign(
            logits, self.routing.selected, self.routing.capacity, self.training
        )
        mixed = z.new_zeros(len(z), 14)
        for index, expert in enumerate(self.experts):
            rows, slots = torch.where((choices.indices == index) & choices.accepted)
            if rows.numel():
                probabilities = output_distribution(expert(z.index_select(0, rows)))
                mixed = mixed.index_add(
                    0, rows, choices.weights[rows, slots, None] * probabilities
                )
        return Opinion.unpack(mixed, choices)


class Comparator(nn.Module):
    def __init__(self, options: Readers, kind: str, modalities: int) -> None:
        super().__init__()
        self.kind = kind
        width = options.width
        if kind == "dense_transformer":
            self.context = nn.TransformerEncoderLayer(
                width, options.attention_heads, width * 4, dropout=0.0, batch_first=True
            )
            self.readout = nn.Linear(modalities * width, 14)
        else:
            self.readouts = nn.ModuleList(
                [nn.Linear(width, 14) for _ in range(modalities)]
            )

    def forward(self, encoded: Tensor, mask: Tensor) -> Opinion:
        if self.kind == "dense_transformer":
            contextual = self.context(encoded)
            return Opinion.unpack(
                output_distribution(self.readout(contextual.flatten(1)))
            )
        parts = torch.stack(
            [
                output_distribution(head(encoded[:, i]))
                for i, head in enumerate(self.readouts)
            ],
            1,
        )
        weights = mask.to(parts.dtype)
        weights = torch.where(
            weights.any(1, keepdim=True), weights, torch.ones_like(weights)
        )
        mixed = (parts * weights[:, :, None]).sum(1) / weights.sum(1, keepdim=True)
        return Opinion.unpack(mixed)


class PelvicMap(nn.Module):
    def __init__(self, design: Design) -> None:
        super().__init__()
        self.read = ExaminationReaders(design.readers, design.routing)
        count = len(self.read.indices)
        self.combine: SparseOpinions | Comparator
        if design.routing.combination == "experts":
            self.combine = SparseOpinions(design.readers, design.routing, count)
        else:
            self.combine = Comparator(design.readers, design.routing.combination, count)

    def forward(self, exam: Examination) -> Opinion:
        vectors, mask = self.read(exam)
        opinion: Opinion = self.combine(vectors, mask)
        return opinion

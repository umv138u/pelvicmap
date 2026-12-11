from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F

from .batches import Labels
from .design import Optimisation
from .mixture import Opinion


def binary(p: Tensor, y: Tensor, mask: Tensor | None = None) -> Tensor:
    if p.shape != y.shape:
        raise ValueError("Probability and target dimensions differ")
    if mask is not None:
        if mask.shape != y.shape:
            raise ValueError("Target mask dimensions differ")
        p, y = p[mask], y[mask]
    if not p.numel():
        return p.sum()
    return F.binary_cross_entropy(p.clamp(1e-7, 1 - 1e-7), y)


def categorical(p: Tensor, y: Tensor) -> Tensor:
    known = y >= 0
    if not known.any():
        return p[:0].sum()
    return F.nll_loss(p[known].clamp_min(1e-7).log(), y[known])


@dataclass(frozen=True)
class Loss:
    total: Tensor
    clinical: Tensor
    balance: Tensor
    entropy: Tensor


def objective(opinion: Opinion, y: Labels, config: Optimisation) -> Loss:
    clinical = (
        binary(opinion.named, y.named, y.valid)
        + binary(opinion.presence, y.any_point)
        + categorical(opinion.side, y.side)
        + categorical(opinion.pedicle, y.pedicle)
        + binary(opinion.uncertain, y.uncertain)
    )
    allocation = opinion.assignment
    if allocation is None:
        zero = torch.zeros_like(clinical)
        return Loss(clinical, clinical, zero, zero)
    balance = allocation.imbalance
    entropy = allocation.entropy
    return Loss(
        clinical + config.balance * balance + config.entropy * entropy,
        clinical,
        balance,
        entropy,
    )

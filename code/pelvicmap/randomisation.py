from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F

from .acquisition import Examination


def draw(generator: torch.Generator) -> float:
    return float(torch.rand((), generator=generator))


def gain(value: Tensor, strength: float, generator: torch.Generator) -> Tensor:
    return value * (1 + (draw(generator) * 2 - 1) * 0.4 * strength)


def depth_view(value: Tensor, strength: float, generator: torch.Generator) -> Tensor:
    height, width = value.shape[-2:]
    cut = int(draw(generator) * strength * height / 4)
    if not cut:
        return value
    planes = value.flatten(0, 1)[:, None, : height - cut]
    resized = F.interpolate(
        planes, size=(height, width), mode="bilinear", align_corners=False
    )
    return resized.reshape_as(value)


def frame_rate(value: Tensor, strength: float, generator: torch.Generator) -> Tensor:
    frames = value.shape[1]
    keep = max(1, round(frames * (1 - 0.5 * strength * draw(generator))))
    down = torch.linspace(0, frames - 1, keep).round().long()
    up = torch.linspace(0, keep - 1, frames).round().long()
    return value[:, down[up]]


def probe_response(
    value: Tensor, strength: float, generator: torch.Generator
) -> Tensor:
    weight = draw(generator) * strength
    grey = value[0, :, None]
    filtered = F.avg_pool2d(
        grey, kernel_size=3, stride=1, padding=1, count_include_pad=False
    )
    grey = torch.lerp(grey, filtered, weight)
    return torch.cat((grey[:, 0][None], value[1:]))


def perturb(
    exam: Examination, strength: float, generator: torch.Generator
) -> Examination:
    if not 0 <= strength <= 1:
        raise ValueError("Randomisation strength must lie between zero and one")
    if strength == 0:
        return exam
    present = exam.present.clone()
    candidates = torch.rand(3, generator=generator) < 0.25 * strength
    retained = present & ~candidates
    if retained.any():
        present = retained
    duplex, venogram, record = (t.clone() for t in exam.inputs())
    if present[0]:
        duplex[:2] = gain(duplex[:2], strength, generator)
        duplex = depth_view(duplex, strength, generator)
        duplex = frame_rate(duplex, strength, generator)
        duplex = probe_response(duplex, strength, generator)
    else:
        duplex.zero_()
    if present[1] and draw(generator) < 0.3 * strength:
        plane = int(torch.randint(3, (), generator=generator))
        venogram[:, plane] = 0
    if not present[1]:
        venogram.zero_()
    if not present[2]:
        record.zero_()
    return Examination(duplex, venogram, record, present)

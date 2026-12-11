from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor
from torch.nn import functional as F

from .acquisition_files import (
    PLANES,
    PROJECTIONS,
    modality_mask,
    open_channels,
)


@dataclass(frozen=True)
class Grid:
    frames: int = 12
    pixels: int = 48
    spacing_mm: float = 1.0
    max_interpolated_voxels: int = 67108864

    def __post_init__(self) -> None:
        if self.frames < 1 or self.pixels < 4:
            raise ValueError("Invalid destination grid")
        if (
            not math.isfinite(self.spacing_mm)
            or self.spacing_mm <= 0
            or self.max_interpolated_voxels < 1
        ):
            raise ValueError("Invalid resampling limits")


@dataclass(frozen=True)
class Examination:
    duplex: Tensor
    venogram: Tensor
    record: Tensor
    present: Tensor

    def inputs(self) -> tuple[Tensor, Tensor, Tensor]:
        return self.duplex, self.venogram, self.record


def numeric(array: np.ndarray, rank: int) -> Tensor:
    if (
        array.dtype.kind not in "uif"
        or array.ndim != rank
        or min(array.shape, default=0) < 1
    ):
        raise ValueError("Invalid array type, shape or dimension")
    tensor = torch.from_numpy(np.array(array, dtype=np.float32, copy=True))
    if not torch.isfinite(tensor).all():
        raise ValueError("Acquisition has nonfinite entries")
    return tensor


def frame_indices(count: int, target: int) -> Tensor:
    if min(count, target) < 1:
        raise ValueError("Frame counts must be positive")
    return torch.linspace(0, count - 1, target).round().long()


def resize_planes(value: Tensor, pixels: int) -> Tensor:
    return F.interpolate(
        value[:, None], size=(pixels, pixels), mode="bilinear", align_corners=False
    )[:, 0]


def duplex_channels(
    cine: Tensor, spectral: Tensor, calibre: Tensor, grid: Grid
) -> Tensor:
    frames = frame_indices(cine.shape[0], grid.frames)
    grey = resize_planes(cine[frames], grid.pixels)
    if spectral.shape[0] != cine.shape[0] or calibre.shape != (cine.shape[0],):
        raise ValueError("Trace and calibre must align with cine frames")
    trace = F.interpolate(
        spectral[frames, None], size=grid.pixels, mode="linear", align_corners=False
    )
    trace = trace.expand(-1, grid.pixels, -1)
    diameter = calibre[frames, None, None].expand_as(grey)
    if torch.any(diameter < 0):
        raise ValueError("Calibre cannot be negative")
    return torch.stack((grey, trace, diameter))


def isotropic(volume: Tensor, spacing: Tensor, grid: Grid) -> Tensor:
    if (
        spacing.shape != (3,)
        or not torch.isfinite(spacing).all()
        or torch.any(spacing <= 0)
    ):
        raise ValueError(
            "Three positive voxel spacings are required in array-axis order"
        )
    size = tuple(
        max(1, round(n * float(delta) / grid.spacing_mm))
        for n, delta in zip(volume.shape, spacing, strict=True)
    )
    if math.prod(size) > grid.max_interpolated_voxels:
        raise ValueError("Resampling exceeds the configured voxel budget")
    if size == tuple(volume.shape):
        return volume
    return F.interpolate(
        volume[None, None], size=size, mode="trilinear", align_corners=False
    )[0, 0]


def projections(volume: Tensor, pixels: int) -> Tensor:
    planes = [
        resize_planes(volume.amax(dim=axis)[None], pixels)[0] for axis in range(3)
    ]
    return torch.stack(planes)[None]


def structured(record: Tensor) -> Tensor:
    if record.shape != (24,):
        raise ValueError("Expected six encoded fields and eighteen flags")
    if not torch.logical_or(record[6:] == 0, record[6:] == 1).all():
        raise ValueError("Availability fields must be binary")
    return record


def read_exam(path: Path, grid: Grid) -> Examination:
    with open_channels(path) as archive:
        keys = set(archive)
        present = modality_mask(keys)
        projected = bool(keys & PROJECTIONS)
        if present[0]:
            duplex = duplex_channels(
                numeric(archive["cine"], 3),
                numeric(archive["spectral"], 2),
                numeric(archive["calibre"], 1),
                grid,
            )
        else:
            duplex = torch.zeros(3, grid.frames, grid.pixels, grid.pixels)
        if projected:
            spacing = numeric(archive["mip_source_spacing"], 1)
            if spacing.shape != (3,) or not torch.allclose(
                spacing, torch.full_like(spacing, grid.spacing_mm), atol=1e-5, rtol=0
            ):
                raise ValueError(
                    "Archived projections require the configured isotropic source spacing"
                )
            planes = [
                resize_planes(numeric(archive[name], 2)[None], grid.pixels)[0]
                for name in PLANES
            ]
            venogram = torch.stack(planes)[None]
        elif present[1]:
            volume = isotropic(
                numeric(archive["volume"], 3), numeric(archive["spacing"], 1), grid
            )
            venogram = projections(volume, grid.pixels)
        else:
            venogram = torch.zeros(1, 3, grid.pixels, grid.pixels)
        record = (
            structured(numeric(archive["record"], 1)) if present[2] else torch.zeros(24)
        )
    return Examination(
        duplex, venogram, record, torch.tensor(present, dtype=torch.bool)
    )

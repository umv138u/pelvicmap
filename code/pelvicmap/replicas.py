from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

import torch
import torch.distributed as dist
from torch import Tensor, nn
from torch.nn.parallel import DistributedDataParallel

from .batches import Batch, LimbDataset, collate
from .design import Optimisation
from .mixture import PelvicMap
from .objective import objective


def replicas() -> int:
    return dist.get_world_size() if dist.is_initialized() else 1


def writer_rank() -> bool:
    return not dist.is_initialized() or dist.get_rank() == 0


@contextmanager
def distributed_study(enabled: bool) -> Iterator[None]:
    owns = False
    if enabled and not dist.is_initialized():
        dist.init_process_group(backend="gloo")
        owns = True
    try:
        yield
    finally:
        if owns:
            dist.destroy_process_group()


@dataclass(frozen=True)
class Portion:
    observations: Batch
    local_count: int
    global_count: int


def slice_epoch(
    size: int, batch: int, rank: int, world: int, seed: int
) -> Iterator[tuple[list[int], int, int]]:
    if not size or batch < 1 or not 0 <= rank < world:
        raise ValueError("Invalid distributed epoch dimensions")
    generator = torch.Generator().manual_seed(seed)
    order = torch.randperm(size, generator=generator).tolist()
    for start in range(0, size, batch):
        group = order[start : start + batch]
        indices = group[rank::world]
        yield indices or group[:1], len(indices), len(group)


def portions(data: LimbDataset, batch: int, seed: int) -> Iterator[Portion]:
    for indices, local, total in slice_epoch(
        len(data), batch, dist.get_rank(), replicas(), seed
    ):
        yield Portion(collate([data[i] for i in indices]), local, total)


class BatchObjective(nn.Module):
    def __init__(self, model: PelvicMap, settings: Optimisation) -> None:
        super().__init__()
        self.network = model
        self.settings = settings

    def forward(self, batch: Batch) -> Tensor:
        return objective(self.network(batch.exam), batch.labels, self.settings).total


def shared_objective(model: PelvicMap, conf: Optimisation) -> nn.Module:
    clinical = BatchObjective(model, conf)
    if replicas() > 1:
        return DistributedDataParallel(clinical, find_unused_parameters=True)
    return clinical


def sum_observed(value: float) -> float:
    if replicas() == 1:
        return value
    tensor = torch.tensor(value, dtype=torch.float64)
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return float(tensor)

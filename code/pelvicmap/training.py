from __future__ import annotations

import copy
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, cast

import torch
from torch.utils.data import DataLoader

from .batches import Batch, LimbDataset, collate
from .calibration import Thermometers
from .cohort import Encounter
from .design import Design, Optimisation
from .mixture import PelvicMap
from .normalization import SiteScales
from .partition import Partition
from .replicas import (
    Portion,
    portions,
    replicas,
    shared_objective,
    sum_observed,
    writer_rank,
)
from .scorecards import Card, Series
from .storage import (
    decode_scales,
    encode_scales,
    load_state,
    random_state,
    restore_random,
    save_state,
    set_seed,
)


@dataclass(frozen=True)
class Epoch:
    mean_loss: float
    updates: int
    limbs: int


def loader(data: LimbDataset, batch: int, shuffle: bool, seed: int) -> Iterable[Batch]:
    batches = DataLoader(
        data,
        batch_size=batch,
        shuffle=shuffle,
        collate_fn=collate,
        generator=torch.Generator().manual_seed(seed),
    )

    return cast(Iterable[Batch], batches)


def training_epoch(
    model: PelvicMap,
    batches: Iterable[Batch | Portion],
    optim: torch.optim.Optimizer,
    conf: Optimisation,
    device: torch.device,
) -> Epoch:
    model.train()
    evaluate = shared_objective(model, conf)
    optim.zero_grad(set_to_none=True)
    summed = 0.0
    limbs = 0
    updates = 0
    pending = 0
    denominator = 0

    def step(count: int) -> None:
        for param in model.parameters():
            if param.grad is not None:
                param.grad.div_(count)
        optim.step()
        optim.zero_grad(set_to_none=True)

    for incoming in batches:
        if isinstance(incoming, Portion):
            batch = incoming.observations.to(device)
            n, total = incoming.local_count, incoming.global_count
        else:
            batch = incoming.to(device)
            n = total = len(batch.rows)
        loss: torch.Tensor = evaluate(batch)
        failed = sum_observed(float(not torch.isfinite(loss)))
        if failed:
            raise ArithmeticError("Nonfinite training loss")
        torch.autograd.backward(loss * (n * replicas()))
        summed += float(loss.detach()) * n
        pending += 1
        denominator += total
        limbs += total
        if pending == conf.accumulation:
            step(denominator)
            pending = denominator = 0
            updates += 1
    if pending:
        step(denominator)
        updates += 1
    if not limbs:
        raise ValueError("Empty training epoch")
    return Epoch(sum_observed(summed) / limbs, updates, limbs)


@torch.no_grad()
def validation_scores(
    model: PelvicMap, batches: Iterable[Batch], device: torch.device
) -> Series:
    model.eval()
    cards = []
    for incoming in batches:
        batch = incoming.to(device)
        opinion = model(batch.exam)
        for row, named, presence, uncertain in zip(
            batch.rows,
            opinion.named.cpu().tolist(),
            opinion.presence.cpu().tolist(),
            opinion.uncertain.cpu().tolist(),
            strict=True,
        ):
            cards.append(Card.from_row(row, named, presence, uncertain))
    return Series(cards)


@dataclass
class Selection:
    best_area: float = -1.0
    best_epoch: int = -1
    stale: int = 0

    def consider(self, area: float | None, epoch: int) -> bool:
        if area is None:
            raise ValueError(
                "Validation requires positives and negatives for every named territory"
            )
        if area > self.best_area:
            self.best_area = area
            self.best_epoch = epoch
            self.stale = 0
            return True
        self.stale += 1
        return False


class FoldTraining:
    def __init__(
        self,
        design: Design,
        part: Partition,
        fold: int,
        device: torch.device,
        initial: Path | None = None,
    ) -> None:
        part.check()
        self.design = design
        self.part = part
        self.partition_digest = part.fingerprint()
        self.fold = fold
        self.device = device
        self.seed = design.training.seed + fold
        set_seed(self.seed)
        self.model = PelvicMap(design).to(device)
        self.initial_digest: str | None = None
        if initial is not None:
            from .storage import digest

            self.model.read.readers["1"].load_state_dict(
                torch.load(initial, map_location="cpu", weights_only=True), strict=True
            )
            self.initial_digest = digest(initial)
        conf = design.training
        self.optim = torch.optim.AdamW(
            self.model.parameters(),
            lr=conf.learning_rate,
            weight_decay=conf.weight_decay,
        )
        self.schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optim, T_max=conf.epochs
        )
        self.scales: SiteScales | None = None
        self.selection = Selection()
        self.best: dict[str, torch.Tensor] = {}
        self.history: list[dict[str, Any]] = []
        self.next_epoch = 0

    def identity(self) -> dict[str, Any]:
        return {
            "design": asdict(self.design),
            "replicas": replicas(),
            "fold": self.fold,
            "seed": self.seed,
            "partition": self.partition_digest,
            "initial_sha256": self.initial_digest,
        }

    def state(self) -> dict[str, Any]:
        if self.scales is None or not self.best:
            raise ValueError("No trained state available")
        return {
            "format": 1,
            "identity": self.identity(),
            "epoch": self.next_epoch,
            "model": self.model.state_dict(),
            "optimizer": self.optim.state_dict(),
            "schedule": self.schedule.state_dict(),
            "rng": random_state(),
            "selection": asdict(self.selection),
            "best": self.best,
            "scales": encode_scales(self.scales),
            "history": self.history,
        }

    def resume(self, path: Path) -> None:
        saved = load_state(path)
        if saved["identity"] != self.identity():
            raise ValueError(
                "State belongs to a different fold, design or initialisation"
            )
        self.model.load_state_dict(saved["model"])
        self.optim.load_state_dict(saved["optimizer"])
        self.schedule.load_state_dict(saved["schedule"])
        self.selection = Selection(**saved["selection"])
        self.next_epoch = saved["epoch"]
        self.best = saved["best"]
        self.history = saved["history"]
        self.scales = decode_scales(saved["scales"])
        restore_random(saved["rng"])

    def evaluate_rows(self, rows: tuple[Encounter, ...]) -> Series:
        if self.scales is None:
            raise ValueError("Training scales missing")
        data = LimbDataset(rows, self.design.grid, self.scales)
        return validation_scores(
            self.model,
            loader(data, self.design.training.batch, False, self.seed),
            self.device,
        )

    def run(self, path: Path, until: int | None = None) -> None:
        if self.scales is None:
            self.scales = SiteScales.fit(self.part.train, self.design.grid)
        conf = self.design.training
        stop = conf.epochs if until is None else min(until, conf.epochs)
        data = LimbDataset(
            self.part.train, self.design.grid, self.scales, conf.strength, self.seed
        )
        for epoch in range(self.next_epoch, stop):
            if self.selection.stale >= conf.patience:
                break
            data.epoch = epoch
            batches: Iterable[Batch | Portion]
            if replicas() > 1:
                batches = portions(data, conf.batch, self.seed + epoch)
            else:
                batches = loader(data, conf.batch, True, self.seed + epoch)
            result = training_epoch(self.model, batches, self.optim, conf, self.device)
            scores = self.evaluate_rows(self.part.validation)
            area = scores.named.macro()
            if self.selection.consider(area, epoch):
                self.best = copy.deepcopy(self.model.state_dict())
            self.history.append(
                {
                    "epoch": epoch,
                    "validation_macro_auroc": area,
                    "learning_rate": self.optim.param_groups[0]["lr"],
                    **asdict(result),
                }
            )
            self.next_epoch = epoch + 1
            self.schedule.step()
            if writer_rank():
                save_state(path, self.state())

    def held_out(self) -> tuple[Series, Thermometers]:
        if not self.best:
            raise ValueError("No selected validation epoch")
        current = copy.deepcopy(self.model.state_dict())
        try:
            self.model.load_state_dict(self.best)
            validation = self.evaluate_rows(self.part.validation)
            temps = Thermometers.fit_validation(
                validation.positive, validation.presence, validation.sites
            )
            held = self.evaluate_rows(self.part.test).calibrated(temps)
            return held, temps
        finally:
            self.model.load_state_dict(current)

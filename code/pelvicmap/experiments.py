from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import asdict
from pathlib import Path

import torch

from .anatomy import Source
from .batches import Batch, LimbDataset
from .calibration import Thermometers
from .cohort import Encounter, fields, objects, token
from .design import Design
from .mixture import PelvicMap
from .partition import Partition, assign_folds, split
from .replicas import writer_rank
from .scorecards import Card, Series
from .storage import decode_scales, load_state, save_state, write_json, write_text
from .training import FoldTraining, loader, validation_scores


def assignments(
    rows: Sequence[Encounter], design: Design, manifest: Path | None
) -> dict[str, int]:
    if manifest is None:
        return assign_folds(rows, design.training.folds, design.training.seed)
    labels = {}
    for item in objects(manifest):
        fields(item, "patient fold")
        patient = token(item["patient"])
        fold = item["fold"]
        if (
            type(fold) is not int
            or not 0 <= fold < design.training.folds
            or patient in labels
        ):
            raise ValueError("Fold register has invalid or repeated assignments")
        labels[patient] = fold
    if set(labels) != {r.patient for r in rows if r.source == Source.DEVELOPMENT}:
        raise ValueError("Fold register must cover precisely the development patients")
    return labels


def finish_fold(trial: FoldTraining, directory: Path) -> Series:
    scores, temperatures = trial.held_out()
    if not writer_rank():
        return scores
    archive = {
        "format": 1,
        "identity": trial.identity(),
        "best": trial.best,
        "selection": asdict(trial.selection),
        "temperatures": asdict(temperatures),
    }
    if trial.scales is None:
        raise ValueError("Missing fold normalisation")
    from .storage import encode_scales

    archive["scales"] = encode_scales(trial.scales)
    save_state(directory / "selected.pt", archive)
    write_text(directory / "held-out.jsonl", scores.lines())
    write_json(
        directory / "fit.json",
        {
            "initialisation": (
                "adapted venographic state"
                if trial.initial_digest
                else "random initialisation"
            ),
            "selected_validation_epoch": trial.selection.best_epoch,
            "temperature": asdict(temperatures),
            "epochs": trial.history,
            "held_out": scores.summarize(),
        },
    )
    return scores


def train_fold(
    part: Partition,
    design: Design,
    fold: int,
    directory: Path,
    device: torch.device,
    initial: Path | None,
    resume: bool,
) -> Series:
    path = directory / "training.pt"
    if path.exists() and not resume:
        raise ValueError(
            "Training state exists; choose an empty run directory or resume"
        )
    trial = FoldTraining(design, part, fold, device, initial)
    if resume:
        if not path.exists():
            raise ValueError("Training state is missing")
        trial.resume(path)
    trial.run(path)
    return finish_fold(trial, directory)


def run_folds(
    rows: Sequence[Encounter],
    design: Design,
    folds: list[int],
    directory: Path,
    device: torch.device,
    manifest: Path | None,
    initial: Path | None,
    resume: bool,
) -> Series:
    labels = assignments(rows, design, manifest)
    if (
        len(folds) != len(set(folds))
        or not folds
        or min(folds) < 0
        or max(folds) >= design.training.folds
    ):
        raise ValueError("Requested fold numbers must be distinct and in range")
    results: list[Card] = []
    for fold in folds:
        part = split(rows, labels, fold, design.training.folds)
        series = train_fold(
            part,
            design,
            fold,
            directory / f"fold-{fold}",
            device,
            initial,
            resume and (directory / f"fold-{fold}" / "training.pt").is_file(),
        )
        results.extend(series.cards)
    pooled = Series(results)
    if set(folds) == set(range(design.training.folds)):
        expected = {r.limb for r in rows if r.source == Source.DEVELOPMENT}
        if {c.limb for c in results} != expected:
            raise ValueError("Incomplete out-of-fold coverage")
    if writer_rank():
        write_text(directory / "fold-predictions.jsonl", pooled.lines())
    return pooled


def locked_reader(
    rows: Sequence[Encounter], design: Design, archive: Path, device: torch.device
) -> tuple[PelvicMap, Iterable[Batch], Thermometers]:
    saved = load_state(archive)
    if saved["identity"]["design"] != asdict(design):
        raise ValueError("Design differs from selected training state")
    model = PelvicMap(design).to(device)
    model.load_state_dict(saved["best"])
    scales = decode_scales(saved["scales"])
    temperature = Thermometers(**saved["temperatures"])
    data = LimbDataset(rows, design.grid, scales)
    return (
        model,
        loader(data, design.training.batch, False, design.training.seed),
        temperature,
    )


def evaluate_locked(
    rows: Sequence[Encounter], design: Design, archive: Path, device: torch.device
) -> Series:
    if not rows or any(row.source == Source.DEVELOPMENT for row in rows):
        raise ValueError("Frozen external evaluation requires a later cohort")
    model, batches, temperature = locked_reader(rows, design, archive, device)
    return validation_scores(model, batches, device).calibrated(temperature)

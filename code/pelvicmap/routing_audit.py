from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np
import torch
from numpy.typing import NDArray

from .batches import Batch
from .mixture import Assignment, PelvicMap


@dataclass
class Utilisation:
    experts: int
    selected: int
    observations: int = 0
    usages: NDArray[np.int64] = field(init=False)
    total_mass: NDArray[np.float64] = field(init=False)
    expert_pairs: dict[tuple[int, ...], int] = field(default_factory=dict)
    kept_sum: float = 0.0
    kept_min: float = 1.0
    kept_max: float = 0.0
    entropy_sum: float = 0.0

    def __post_init__(self) -> None:
        if not 1 <= self.selected <= self.experts:
            raise ValueError("Invalid routing audit dimensions")
        self.usages = np.zeros(self.experts, dtype=np.int64)
        self.total_mass = np.zeros(self.experts, dtype=np.float64)

    def observe(self, gates: NDArray[np.float64], choices: NDArray[np.int64]) -> None:
        if gates.shape != (self.experts,) or choices.shape != (self.selected,):
            raise ValueError("Unexpected router diagnostic shape")
        if (
            not np.isfinite(gates).all()
            or np.any(gates < 0)
            or not np.isclose(gates.sum(), 1)
        ):
            raise ValueError("Invalid router probabilities")
        if (
            choices.dtype.kind not in "iu"
            or np.min(choices) < 0
            or np.max(choices) >= self.experts
            or len(set(choices)) != self.selected
        ):
            raise ValueError("Invalid selected expert indices")
        expected = np.partition(gates, -self.selected)[-self.selected :]
        if not np.allclose(
            np.sort(expected), np.sort(gates[choices]), rtol=1e-6, atol=1e-9
        ):
            raise ValueError(
                "Selected experts do not have the largest posterior weights"
            )
        self.observations += 1
        self.usages[choices] += 1
        self.total_mass += gates
        key = tuple(sorted(choices.tolist()))
        self.expert_pairs[key] = self.expert_pairs.get(key, 0) + 1
        kept = float(gates[choices].sum())
        self.kept_sum += kept
        self.kept_min = min(self.kept_min, kept)
        self.kept_max = max(self.kept_max, kept)
        positive = gates[gates > 0]
        self.entropy_sum -= float(positive @ np.log(positive))

    def report(self) -> dict[str, object]:
        if self.observations == 0:
            raise ValueError("No routing observations")
        counts = self.usages
        mean_mass = self.total_mass / self.observations
        ranking = np.argsort(-counts, kind="stable")
        pair = ranking[: min(2, self.experts)]
        allocated = self.observations * self.selected
        if int(counts.sum()) != allocated:
            raise ArithmeticError(
                "Router assignments do not conserve the expected number of slots"
            )
        return {
            "limbs": self.observations,
            "selection_slots": allocated,
            "expert_selection_counts": counts.tolist(),
            "selection_slot_fraction": (counts / allocated).tolist(),
            "mean_gate_mass_by_expert": mean_mass.tolist(),
            "never_selected": np.flatnonzero(counts == 0).tolist(),
            "two_most_frequent_experts": pair.tolist(),
            "their_selection_share": float(counts[pair].sum() / allocated),
            "their_average_gate_mass": float(mean_mass[pair].sum()),
            "mean_selected_mass": self.kept_sum / self.observations,
            "mean_discarded_mass": 1 - self.kept_sum / self.observations,
            "minimum_selected_mass": self.kept_min,
            "maximum_selected_mass": self.kept_max,
            "mean_router_entropy_nats": self.entropy_sum / self.observations,
            "expert_combinations": [
                {"experts": list(choice), "limbs": number}
                for choice, number in sorted(self.expert_pairs.items())
            ],
        }


class RoutingLedger:
    def __init__(self) -> None:
        self.groups: dict[str, Utilisation] = {}
        self.limbs: set[str] = set()

    def add(self, batch: Batch, route: Assignment) -> None:
        gates = route.probability.detach().cpu().double().numpy()
        choices = route.indices.detach().cpu().numpy()
        masks = batch.exam.present.detach().cpu().tolist()
        if choices.shape[0] != len(batch.rows) or gates.shape[0] != len(batch.rows):
            raise ValueError("Batch and routing ledger have incompatible lengths")
        if not bool(route.accepted.all()):
            raise ValueError("Frozen diagnostic expects complete evaluation routes")
        for r, gate, choice, mask in zip(
            batch.rows, gates, choices, masks, strict=True
        ):
            if r.limb in self.limbs:
                raise ValueError("A limb occurs twice in the routing audit")
            self.limbs.add(r.limb)
            subset = "+".join(
                m
                for m, seen in zip(("duplex", "venogram", "record"), mask, strict=True)
                if seen
            )
            for key in (
                "pooled",
                "site/" + r.site,
                "protocol/" + r.protocol,
                "available/" + subset,
            ):
                if key not in self.groups:
                    self.groups[key] = Utilisation(len(gate), len(choice))
                self.groups[key].observe(gate, choice)

    def report(self) -> dict[str, object]:
        if not self.groups:
            raise ValueError("No scored observations in routing ledger")
        return {name: group.report() for name, group in sorted(self.groups.items())}


@torch.no_grad()
def audit_routing(
    model: PelvicMap, batches: Iterable[Batch], device: torch.device
) -> dict[str, object]:
    ledger = RoutingLedger()
    was_training = model.training
    try:
        model.eval()
        for incoming in batches:
            batch = incoming.to(device)
            opinion = model(batch.exam)
            if opinion.assignment is None:
                raise ValueError("Routing audit requires an expert mixture")
            ledger.add(batch, opinion.assignment)
    finally:
        model.train(was_training)
    return ledger.report()

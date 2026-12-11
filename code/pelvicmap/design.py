from __future__ import annotations

import math
import tomllib
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

from .acquisition import Grid


@dataclass(frozen=True)
class Readers:
    width: int = 128
    duplex_channels: int = 136
    venogram_channels: int = 118
    chart_width: int = 292
    attention_heads: int = 4
    transformer_layers: int = 2
    expert_width: int = 1424

    def __post_init__(self) -> None:
        if (
            min(asdict(self).values()) < 1
            or self.width % self.attention_heads
            or self.chart_width % self.attention_heads
        ):
            raise ValueError("Invalid encoder dimensions")


@dataclass(frozen=True)
class Routing:
    experts: int = 8
    selected: int = 2
    capacity: float = 1.25
    use_mask: bool = True
    use_record: bool = True
    use_venogram: bool = True
    combination: str = "experts"

    def __post_init__(self) -> None:
        if not (
            1 <= self.selected <= self.experts
            and math.isfinite(self.capacity)
            and self.capacity >= 1
        ):
            raise ValueError("Invalid expert group or capacity")
        if self.combination not in {
            "experts",
            "dense_transformer",
            "late_fusion",
            "duplex_only",
        }:
            raise ValueError("Unknown modality combination")


@dataclass(frozen=True)
class Optimisation:
    epochs: int = 60
    batch: int = 32
    accumulation: int = 2
    patience: int = 8
    learning_rate: float = 0.0003
    weight_decay: float = 0.01
    balance: float = 0.01
    entropy: float = 0.001
    strength: float = 0.5
    seed: int = 193
    folds: int = 5

    def __post_init__(self) -> None:
        if (
            min(self.epochs, self.batch, self.accumulation, self.patience) < 1
            or self.folds < 3
        ):
            raise ValueError("Invalid training counts")
        weights = (
            self.learning_rate,
            self.weight_decay,
            self.balance,
            self.entropy,
            self.strength,
        )
        if (
            not all(math.isfinite(x) for x in weights)
            or min(weights) < 0
            or self.learning_rate == 0
            or self.strength > 1
        ):
            raise ValueError("Invalid optimisation settings")
        if self.seed < 0:
            raise ValueError("Expected a nonnegative seed")


@dataclass(frozen=True)
class Design:
    readers: Readers
    routing: Routing
    training: Optimisation
    grid: Grid

    @classmethod
    def load(cls, path: Path) -> Design:
        with path.open("rb") as stream:
            contents = tomllib.load(stream)
        if set(contents) != {f.name for f in fields(cls)}:
            raise ValueError("Unexpected or missing design section")
        return cls(
            Readers(**contents["readers"]),
            Routing(**contents["routing"]),
            Optimisation(**contents["training"]),
            Grid(**contents["grid"]),
        )

    def variant(self, name: str) -> Design:
        route = self.routing
        train = self.training
        if name == "full":
            return self
        if name in {"four_experts", "sixteen_experts"}:
            route = replace(route, experts=4 if name == "four_experts" else 16)
        elif name == "top_one":
            route = replace(route, selected=1)
        elif name == "unit_capacity":
            route = replace(route, capacity=1.0)
        elif name in {"no_randomisation", "maximum_randomisation"}:
            train = replace(train, strength=float(name == "maximum_randomisation"))
        elif name in {"all_experts", "dense_unperturbed"}:
            route = replace(route, selected=route.experts)
            if name == "dense_unperturbed":
                train = replace(train, strength=0)
        elif name == "without_mask":
            route = replace(route, use_mask=False)
        elif name == "without_balancing":
            train = replace(train, balance=0)
        elif name == "without_record":
            route = replace(route, use_record=False)
        elif name == "without_venography":
            route = replace(route, use_venogram=False)
        elif name in {"dense_transformer", "late_fusion", "duplex_only"}:
            route = replace(route, combination=name)
        else:
            raise ValueError("Unrecognised experiment name")
        return replace(self, routing=route, training=train)

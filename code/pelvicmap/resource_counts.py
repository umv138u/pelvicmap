from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from typing import Any

import torch
from torch import Tensor, nn

from .acquisition import Examination
from .mixture import PelvicMap


@dataclass(frozen=True)
class Operation:
    module: str
    kind: str
    multiplies_accumulates: int
    output_elements: int


@dataclass(frozen=True)
class Footprint:
    trainable_parameters: int
    parameter_bytes: int
    readers: dict[str, int]
    observed_modules: tuple[Operation, ...]
    selected_experts: tuple[int, ...]
    routed_expert_parameters: int
    present_reader_parameters: int

    def report(self) -> dict[str, object]:
        totals: Counter[str] = Counter()
        for op in self.observed_modules:
            totals[op.kind] += op.multiplies_accumulates
        return {
            "trainable_parameters": self.trainable_parameters,
            "parameter_storage_bytes": self.parameter_bytes,
            "per_reader": self.readers,
            "selected_experts": list(self.selected_experts),
            "routed_expert_parameters": self.routed_expert_parameters,
            "present_reader_parameters": self.present_reader_parameters,
            "linear_and_conv_macs": dict(totals),
            "scope": "Hook-observed linear and convolution kernels only. Attention kernels, normalisation, bias and activations are excluded. This subtotal is unsuitable for matching published GFLOPs.",
            "operators": [asdict(op) for op in self.observed_modules],
        }


def count(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def profile(model: PelvicMap, exam: Examination) -> Footprint:
    from .mixture import SparseOpinions

    if exam.present.shape != (1, 3) or not exam.present.any():
        raise ValueError("Parameter activity is defined per observed examination")
    observed: list[Operation] = []
    handles = []
    names = {module: name for name, module in model.named_modules()}

    def measure(module: nn.Module, inputs: tuple[Any, ...], output: Tensor) -> None:
        if isinstance(module, nn.Conv3d):
            width = module.weight[0].numel()
            kind = "conv3d"
        elif isinstance(module, nn.Linear):
            width = module.in_features
            kind = "linear"
        else:
            raise TypeError("Unsupported counted kernel")
        observed.append(
            Operation(names[module], kind, output.numel() * width, output.numel())
        )

    training = model.training
    try:
        for module in model.modules():
            if isinstance(module, (nn.Conv3d, nn.Linear)):
                handles.append(module.register_forward_hook(measure))
        model.eval()
        with torch.no_grad():
            opinion = model(exam)
    finally:
        for handle in handles:
            handle.remove()
        model.train(training)
    by_reader = {name: count(reader) for name, reader in model.read.readers.items()}
    active = sum(v for k, v in by_reader.items() if bool(exam.present[0, int(k)]))
    chosen: tuple[int, ...] = ()
    parameters = 0
    if isinstance(model.combine, SparseOpinions):
        chosen = tuple(opinion.assignment.indices[0].tolist())
        parameters = sum(count(model.combine.experts[i]) for i in chosen)
    return Footprint(
        count(model),
        sum(p.numel() * p.element_size() for p in model.parameters()),
        by_reader,
        tuple(observed),
        chosen,
        parameters,
        active,
    )

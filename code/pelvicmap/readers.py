from __future__ import annotations

import torch
from torch import Tensor, nn

from .acquisition import Examination
from .design import Readers, Routing


class VolumeBlock(nn.Module):
    def __init__(
        self, incoming: int, outgoing: int, stride: tuple[int, int, int]
    ) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv3d(incoming, outgoing, 3, stride=stride, padding=1, bias=False),
            nn.GroupNorm(1, outgoing),
            nn.GELU(),
            nn.Conv3d(outgoing, outgoing, 3, padding=1, bias=False),
            nn.GroupNorm(1, outgoing),
        )
        self.shortcut = nn.Conv3d(incoming, outgoing, 1, stride=stride, bias=False)
        self.activate = nn.GELU()

    def forward(self, x: Tensor) -> Tensor:
        result: Tensor = self.activate(self.features(x) + self.shortcut(x))
        return result


class VolumeReader(nn.Module):
    def __init__(self, channels: int, options: Readers, temporal_stride: int) -> None:
        super().__init__()
        width = options.duplex_channels if channels == 3 else options.venogram_channels
        self.stages = nn.Sequential(
            VolumeBlock(channels, width, (1, 2, 2)),
            VolumeBlock(width, width * 2, (temporal_stride, 2, 2)),
            VolumeBlock(width * 2, width * 3, (1, 2, 2)),
            nn.AdaptiveAvgPool3d(1),
            nn.Flatten(),
            nn.Linear(width * 3, options.width),
            nn.LayerNorm(options.width),
        )

    def forward(self, x: Tensor) -> Tensor:
        encoded: Tensor = self.stages(x)
        return encoded


class ChartReader(nn.Module):
    def __init__(self, options: Readers) -> None:
        super().__init__()
        width = options.chart_width
        self.identity = nn.Parameter(torch.empty(6, width))
        self.value = nn.Parameter(torch.empty(6, width))
        self.flags = nn.Linear(18, width)
        nn.init.normal_(self.identity, std=0.02)
        nn.init.xavier_uniform_(self.value)
        block = nn.TransformerEncoderLayer(
            width,
            options.attention_heads,
            4 * width,
            dropout=0.0,
            batch_first=True,
            activation="gelu",
        )
        self.attention = nn.TransformerEncoder(
            block, options.transformer_layers, enable_nested_tensor=False
        )
        self.summary = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, options.width)
        )

    def forward(self, x: Tensor) -> Tensor:
        fields = self.identity + x[:, :6, None] * self.value
        flags = self.flags(x[:, 6:])[:, None]
        attended = self.attention(torch.cat((flags, fields), dim=1))
        chart: Tensor = self.summary(attended[:, 0])
        return chart


class ExaminationReaders(nn.Module):
    def __init__(self, options: Readers, routing: Routing) -> None:
        super().__init__()
        duplex_only = routing.combination == "duplex_only"
        enable = (
            True,
            routing.use_venogram and not duplex_only,
            routing.use_record and not duplex_only,
        )
        self.indices = tuple(i for i, use in enumerate(enable) if use)
        available: dict[str, nn.Module] = {"0": VolumeReader(3, options, 2)}
        if enable[1]:
            available["1"] = VolumeReader(1, options, 1)
        if enable[2]:
            available["2"] = ChartReader(options)
        self.readers = nn.ModuleDict(available)
        self.standins = nn.Parameter(torch.empty(len(self.indices), options.width))
        nn.init.normal_(self.standins, std=0.02)

    def forward(self, exam: Examination) -> tuple[Tensor, Tensor]:
        if (
            exam.present.ndim != 2
            or exam.present.shape[1] != 3
            or exam.present.dtype != torch.bool
        ):
            raise ValueError("Expected a batch of three modality flags")
        values = exam.inputs()
        if any(v.shape[0] != len(exam.present) for v in values):
            raise ValueError("Flags and acquisition batch dimensions disagree")
        vectors = []
        for slot, index in enumerate(self.indices):
            rows = torch.where(exam.present[:, index])[0]
            embedding = self.standins[slot].expand(len(exam.present), -1)
            if rows.numel():
                read = self.readers[str(index)](values[index].index_select(0, rows))
                embedding = embedding.index_copy(0, rows, read)
            vectors.append(embedding)
        return torch.stack(vectors, dim=1), exam.present[:, self.indices]

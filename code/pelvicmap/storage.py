from __future__ import annotations

import hashlib
import json
import os
import random
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import IO, Any

import torch

from .normalization import Scale, SiteScales


def atomic(path: Path, writer: Callable[[IO[bytes]], None]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        staging = Path(stream.name)
        try:
            writer(stream.file)
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            os.replace(staging, path)
        finally:
            staging.unlink(missing_ok=True)


def write_text(path: Path, value: str) -> None:
    data = value.encode("utf-8")

    def writer(stream: IO[bytes]) -> None:
        stream.write(data)

    atomic(path, writer)


def write_json(path: Path, value: object) -> None:
    write_text(
        path,
        json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2)
        + "\n",
    )


def save_state(path: Path, state: dict[str, Any]) -> None:
    atomic(path, lambda stream: torch.save(state, stream))


def load_state(path: Path) -> dict[str, Any]:
    value = torch.load(path, weights_only=True, map_location="cpu")
    if not isinstance(value, dict) or value.get("format") != 1:
        raise ValueError("Unsupported training state")
    return value


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


def random_state() -> dict[str, Any]:
    state = {"python": random.getstate(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_random(state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"])
    if "cuda" in state:
        if not torch.cuda.is_available():
            raise ValueError("CUDA training state requires its device RNGs")
        torch.cuda.set_rng_state_all(state["cuda"])


def encode_scales(scales: SiteScales) -> dict[str, Any]:
    def encode(s: Scale) -> dict[str, list[torch.Tensor]]:
        return {"mean": list(s.means), "scale": list(s.scales)}

    return {
        "pooled": encode(scales.pooled),
        "sites": {k: encode(v) for k, v in scales.sites.items()},
    }


def decode_scales(data: dict[str, Any]) -> SiteScales:
    def decode(params: dict[str, list[torch.Tensor]]) -> Scale:
        means, scales = params["mean"], params["scale"]
        if [t.numel() for t in means] != [3, 1, 6] or [t.shape for t in means] != [
            t.shape for t in scales
        ]:
            raise ValueError("Invalid normalisation state")
        if any(not torch.isfinite(t).all() for t in [*means, *scales]) or any(
            (t <= 0).any() for t in scales
        ):
            raise ValueError("Invalid training scales")
        return Scale(tuple(means), tuple(scales))

    return SiteScales(
        {k: decode(v) for k, v in data["sites"].items()}, decode(data["pooled"])
    )

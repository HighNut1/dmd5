"""A2-compatible initialization; P1 is never loadable."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from . import ROOT, project_path, sha256_file, write_json


def checkpoint_state(path: Path) -> dict[str, torch.Tensor]:
    ckpt = torch.load(path, map_location="cpu")
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        return ckpt["model_state_dict"]
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        return ckpt["state_dict"]
    return {k: v for k, v in ckpt.items() if torch.is_tensor(v)} if isinstance(ckpt, dict) else {}


def load_a2_compatible(model: torch.nn.Module, config: dict[str, Any], experiment_id: str) -> dict[str, Any]:
    a2_path = project_path(config["paths"]["a2_checkpoint"])
    state = checkpoint_state(a2_path)
    target = model.state_dict()
    compatible = {k: v for k, v in state.items() if k in target and tuple(v.shape) == tuple(target[k].shape)}
    result = model.load_state_dict(compatible, strict=False)
    payload = {
        "experiment_id": experiment_id,
        "a2_checkpoint": str(a2_path),
        "a2_checkpoint_sha256": sha256_file(a2_path),
        "P1_used_as_initialization": False,
        "compatible_keys_loaded": len(compatible),
        "missing_keys_count": len(result.missing_keys),
        "unexpected_keys_count": len(result.unexpected_keys),
        "DB2_accessed": False,
    }
    write_json(ROOT / "results" / f"{experiment_id}_model_init.json", payload)
    return payload

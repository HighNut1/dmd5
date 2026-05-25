"""Model/init registry for Week7A."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from . import AUX, BIO_ROOT, ROOT, file_record, sha256_file, write_json


def init_paths(config: dict[str, Any]) -> list[Path]:
    aux = BIO_ROOT / config.get("paths", {}).get("aux_root", str(AUX.relative_to(BIO_ROOT)))
    return [
        aux / "checkpoints/A2_local_guided_global_epoch1.5.pth",
        aux / "checkpoints/A1_global_only_constrained_epoch1.5.pth",
        aux / "checkpoints/A4_full_auxiliary_enhanced_global_epoch1.5.pth",
    ]


def select_init(config: dict[str, Any]) -> dict[str, Any]:
    paths = init_paths(config)
    selected = next((p for p in paths if p.exists()), None)
    payload = {
        "priority": [file_record(p, f"init_priority_{i+1}", required=(i == 1)) for i, p in enumerate(paths)],
        "selected_init": str(selected) if selected else None,
        "selected_init_rel": str(selected.relative_to(BIO_ROOT)) if selected and selected.is_relative_to(BIO_ROOT) else None,
        "checkpoint_hash": sha256_file(selected) if selected else None,
        "load_success": False,
        "loaded_key_count": 0,
        "missing_keys_count": None,
        "skipped_shape_mismatch_count": None,
        "multiview_resource": str((AUX / "multiview_patch_generator_aux.py").relative_to(BIO_ROOT)) if (AUX / "multiview_patch_generator_aux.py").exists() else None,
    }
    write_json(ROOT / "results/model_init_report.json", payload)
    return payload


def checkpoint_state(path: Path) -> dict[str, torch.Tensor]:
    ckpt = torch.load(path, map_location="cpu")
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        return ckpt["model_state_dict"]
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        return ckpt["state_dict"]
    return {k: v for k, v in ckpt.items() if torch.is_tensor(v)} if isinstance(ckpt, dict) else {}


def load_init(model: torch.nn.Module, init_report: dict[str, Any]) -> dict[str, Any]:
    selected = init_report.get("selected_init")
    if not selected:
        raise FileNotFoundError("No Week7A init checkpoint selected")
    state = checkpoint_state(Path(selected))
    target = model.state_dict()
    compatible = {k: v for k, v in state.items() if k in target and tuple(v.shape) == tuple(target[k].shape)}
    skipped = [k for k, v in state.items() if k not in compatible]
    result = model.load_state_dict(compatible, strict=False)
    payload = dict(init_report)
    payload.update(
        {
            "load_success": True,
            "loaded_key_count": len(compatible),
            "missing_keys_count": len(result.missing_keys),
            "missing_keys_sample": list(result.missing_keys)[:20],
            "unexpected_keys_count": len(result.unexpected_keys),
            "skipped_shape_mismatch_count": len(skipped),
            "skipped_shape_mismatch_sample": skipped[:20],
        }
    )
    write_json(ROOT / "results/model_init_report.json", payload)
    return payload


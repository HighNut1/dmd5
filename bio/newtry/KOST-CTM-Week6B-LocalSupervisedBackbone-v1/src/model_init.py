"""Model initialization from local checkpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from . import AUX, BIO_ROOT, ROOT, file_record, sha256_file, write_json


def init_candidates(config: dict[str, Any]) -> list[Path]:
    aux = BIO_ROOT / config.get("paths", {}).get("aux_root", str(AUX.relative_to(BIO_ROOT)))
    return [
        aux / "checkpoints/A1_global_only_constrained_epoch1.5.pth",
        BIO_ROOT / "chaotic_system_cui_3_v1_Protocol-aware-stolen-hard-mining/checkpoints/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6_best.pth",
    ]


def select_init(config: dict[str, Any]) -> dict[str, Any]:
    paths = init_candidates(config)
    selected = next((p for p in paths if p.exists()), None)
    payload = {
        "priority": [file_record(p, f"init_priority_{i+1}", required=(i == 0)) for i, p in enumerate(paths)],
        "selected_init": str(selected) if selected else None,
        "selected_init_rel": str(selected.relative_to(BIO_ROOT)) if selected and selected.is_relative_to(BIO_ROOT) else None,
        "checkpoint_hash": sha256_file(selected) if selected else None,
        "load_success": False,
        "missing_keys_count": None,
        "unexpected_keys_count": None,
        "loaded_key_count": 0,
        "skipped_shape_mismatch_count": 0,
        "trainable_scopes": ["hash head", "classifier", "last block", "optional local encoder/fusion"],
    }
    write_json(ROOT / "results/model_init_report.json", payload)
    return payload


def _state_dict_from_checkpoint(path: Path) -> dict[str, torch.Tensor]:
    ckpt = torch.load(path, map_location="cpu")
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        return ckpt["model_state_dict"]
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        return ckpt["state_dict"]
    if isinstance(ckpt, dict):
        return {k: v for k, v in ckpt.items() if torch.is_tensor(v)}
    raise ValueError(f"Unsupported checkpoint format: {path}")


def load_init(model: torch.nn.Module, init_report: dict[str, Any]) -> dict[str, Any]:
    selected = init_report.get("selected_init")
    if not selected:
        raise FileNotFoundError("No model init checkpoint available")
    state = _state_dict_from_checkpoint(Path(selected))
    target = model.state_dict()
    compatible: dict[str, torch.Tensor] = {}
    skipped = []
    for key, value in state.items():
        if key in target and tuple(target[key].shape) == tuple(value.shape):
            compatible[key] = value
        else:
            skipped.append(key)
    result = model.load_state_dict(compatible, strict=False)
    payload = dict(init_report)
    payload.update(
        {
            "load_success": True,
            "missing_keys_count": len(result.missing_keys),
            "unexpected_keys_count": len(result.unexpected_keys),
            "missing_keys_sample": list(result.missing_keys)[:20],
            "unexpected_keys_sample": list(result.unexpected_keys)[:20],
            "loaded_key_count": len(compatible),
            "skipped_shape_mismatch_count": len(skipped),
            "skipped_shape_mismatch_sample": skipped[:20],
        }
    )
    write_json(ROOT / "results/model_init_report.json", payload)
    return payload


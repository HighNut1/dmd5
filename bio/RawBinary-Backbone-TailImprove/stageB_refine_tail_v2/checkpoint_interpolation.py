from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from safety_utils import CHECKPOINTS_DIR, parse_float


def _alpha_tag(alpha: float) -> str:
    return f"a{int(round(alpha * 1000)):03d}"


def _is_float_tensor(value: Any) -> bool:
    return isinstance(value, torch.Tensor) and value.is_floating_point()


def interpolate_checkpoints(
    checkpoint_a_path: str | Path,
    checkpoint_b_path: str | Path,
    *,
    alpha: float,
    output_path: str | Path,
    interpolation_mode: str,
) -> dict[str, Any]:
    ckpt_a = torch.load(checkpoint_a_path, map_location="cpu")
    ckpt_b = torch.load(checkpoint_b_path, map_location="cpu")
    state_a = dict(ckpt_a.get("model_state_dict", {}))
    state_b = dict(ckpt_b.get("model_state_dict", {}))
    mixed_state: dict[str, Any] = {}
    skipped_keys: list[str] = []
    interpolated_keys: list[str] = []

    for key, tensor_a in state_a.items():
        tensor_b = state_b.get(key)
        if tensor_b is None:
            mixed_state[key] = tensor_a
            skipped_keys.append(f"{key}:missing_in_B")
            continue
        if not _is_float_tensor(tensor_a) or not _is_float_tensor(tensor_b):
            mixed_state[key] = tensor_a
            skipped_keys.append(f"{key}:non_float")
            continue
        if tuple(tensor_a.shape) != tuple(tensor_b.shape):
            mixed_state[key] = tensor_a
            skipped_keys.append(f"{key}:shape_mismatch")
            continue
        mixed_state[key] = (1.0 - float(alpha)) * tensor_a + float(alpha) * tensor_b
        interpolated_keys.append(key)

    for key, tensor_b in state_b.items():
        if key not in mixed_state:
            mixed_state[key] = tensor_b
            skipped_keys.append(f"{key}:missing_in_A")

    output_payload = {
        "model_state_dict": mixed_state,
        "optimizer_state_dict": {},
        "checkpoint_num_classes": int(ckpt_a.get("checkpoint_num_classes", ckpt_b.get("checkpoint_num_classes", 0))),
        "group_config": dict(ckpt_a.get("group_config", {})),
        "epoch": 0,
        "global_step": 0,
        "interpolation_metadata": {
            "alpha": float(alpha),
            "source_A": str(Path(checkpoint_a_path).resolve()),
            "source_B": str(Path(checkpoint_b_path).resolve()),
            "interpolation_mode": str(interpolation_mode),
            "skipped_keys": skipped_keys,
            "num_interpolated_tensors": int(len(interpolated_keys)),
        },
    }
    output_target = Path(output_path)
    output_target.parent.mkdir(parents=True, exist_ok=True)
    torch.save(output_payload, output_target)
    return {
        "checkpoint_path": str(output_target),
        "alpha": float(alpha),
        "source_A": str(Path(checkpoint_a_path).resolve()),
        "source_B": str(Path(checkpoint_b_path).resolve()),
        "interpolation_mode": str(interpolation_mode),
        "skipped_keys": skipped_keys,
        "num_interpolated_tensors": int(len(interpolated_keys)),
    }


def build_interpolation_entry(
    group_name: str,
    checkpoint_path: str | Path,
    alpha: float,
    *,
    source_A: str | Path,
    source_B: str | Path,
    phase: str,
) -> dict[str, Any]:
    tag = _alpha_tag(alpha)
    return {
        "group_name": str(group_name),
        "checkpoint_tag": tag,
        "batch_idx": None,
        "checkpoint_path": str(Path(checkpoint_path)),
        "lr": None,
        "loss_config": f"interpolation_{phase}",
        "freeze_bn": True,
        "init_checkpoint": str(Path(source_A)),
        "notes": f"checkpoint interpolation alpha={alpha:.3f} phase={phase}",
        "source_kind": "interpolation",
        "alpha": float(alpha),
    }


def prepare_interpolated_checkpoints(
    checkpoint_a_path: str | Path,
    checkpoint_b_path: str | Path,
    *,
    alphas: list[float],
    group_name_prefix: str,
    interpolation_mode: str,
    phase: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    checkpoint_rows: list[dict[str, Any]] = []
    entries: list[dict[str, Any]] = []
    for alpha in alphas:
        alpha_value = float(alpha)
        alpha_tag = _alpha_tag(alpha_value)
        output_path = CHECKPOINTS_DIR / f"{group_name_prefix}_{phase}_{alpha_tag}.pth"
        metadata = interpolate_checkpoints(
            checkpoint_a_path,
            checkpoint_b_path,
            alpha=alpha_value,
            output_path=output_path,
            interpolation_mode=interpolation_mode,
        )
        checkpoint_rows.append(metadata)
        entries.append(
            build_interpolation_entry(
                group_name=f"{group_name_prefix}_{phase}",
                checkpoint_path=output_path,
                alpha=alpha_value,
                source_A=checkpoint_a_path,
                source_B=checkpoint_b_path,
                phase=phase,
            )
        )
    return checkpoint_rows, entries


def maybe_build_fine_alphas(best_alpha: float, delta_values: list[float]) -> list[float]:
    fine = sorted(
        {
            round(min(1.0, max(0.0, float(best_alpha) + float(delta))), 6)
            for delta in delta_values
        }
    )
    return fine

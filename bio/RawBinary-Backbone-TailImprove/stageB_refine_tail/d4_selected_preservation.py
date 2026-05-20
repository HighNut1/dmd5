from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from d4_selector_utils import compute_reliability_score
from d4_eval_adapter import build_selected_index_pack, prepare_d4_source
from drift_metrics import align_split_embeddings
from metric_utils import compute_exact_per_bit_quality, hard_sign_binary, load_embedding_npz
from safety_utils import CACHE_DIR, read_csv_rows, read_json


DEFAULT_D4_CFG = {
    "w_conf": 0.3,
    "w_stab": 0.7,
    "eta": 0.04,
    "G": 768,
    "order": 6,
    "burn_in": 100,
    "confidence_power": 2.0,
    "seed_prefix": "stability",
    "num_ctm_seeds": 100,
}


def _load_frozen_d4_cfg(config_path: str | Path) -> dict[str, Any]:
    if not Path(config_path).exists():
        return dict(DEFAULT_D4_CFG)
    payload = read_json(config_path)
    selector = payload.get("selector", {})
    reliability = payload.get("reliability", {})
    matching = payload.get("matching", {})
    merged = dict(DEFAULT_D4_CFG)
    merged.update(
        {
            "w_conf": reliability.get("w_conf", merged["w_conf"]),
            "w_stab": reliability.get("w_stab", merged["w_stab"]),
            "eta": selector.get("eta", merged["eta"]),
            "G": selector.get("G", merged["G"]),
            "order": selector.get("order", merged["order"]),
            "burn_in": selector.get("burn_in", merged["burn_in"]),
            "confidence_power": matching.get("confidence_power", merged["confidence_power"]),
        }
    )
    return merged


def _audit_has_raw_selected_bits(rows: list[dict[str, str]]) -> bool:
    if not rows:
        return False
    raw_columns = {"selected_bits", "selected_indices", "bit_indices", "indices_json"}
    return any(column in rows[0] for column in raw_columns)


def load_d4_selected_mask(config: dict[str, Any]) -> tuple[np.ndarray, dict[str, Any]]:
    cache_path = Path(CACHE_DIR) / "d4_selected_mask.npz"
    meta_path = Path(CACHE_DIR) / "d4_selected_mask_meta.json"
    if cache_path.exists() and meta_path.exists():
        with np.load(cache_path, allow_pickle=False) as data:
            mask = np.asarray(data["mask"], dtype=bool)
        return mask, read_json(meta_path)

    audit_rows = read_csv_rows(config["input_paths"]["final_d4_selected_bits_csv"])
    d4_cfg = _load_frozen_d4_cfg(config["input_paths"]["final_d4_config_json"])
    baseline_train = load_embedding_npz(config["input_paths"]["baseline_train_embedding_path"], "train")
    if baseline_train.embeddings is None:
        raise ValueError("baseline train embeddings missing for D4 selected mask reconstruction")
    train_z = np.asarray(baseline_train.embeddings, dtype=np.float32)
    train_bits = hard_sign_binary(train_z)
    _, train_arrays, _ = compute_exact_per_bit_quality("train", train_z, train_bits, baseline_train)
    reliability = compute_reliability_score(
        np.asarray(train_arrays["abs_confidence_mean"], dtype=np.float64),
        np.asarray(train_arrays["genuine_flip_rate"], dtype=np.float64),
        w_conf=float(d4_cfg["w_conf"]),
        w_stab=float(d4_cfg["w_stab"]),
    )
    source = prepare_d4_source(
        baseline_train,
        train_bits,
        np.abs(train_z),
        confidence_power=float(d4_cfg["confidence_power"]),
    )
    pack = build_selected_index_pack(
        source.users,
        reliability,
        seed_prefix=str(d4_cfg["seed_prefix"]),
        num_seeds=int(d4_cfg["num_ctm_seeds"]),
        dim=int(source.dim),
        G=int(d4_cfg["G"]),
        eta=float(d4_cfg["eta"]),
        order=int(d4_cfg["order"]),
        burn_in=int(d4_cfg["burn_in"]),
    )

    dim = int(source.dim)
    frequency = np.zeros(dim, dtype=np.int64)
    total_instances = 0
    for seed_map in pack.correct.values():
        for user_id in source.users:
            selected = np.asarray(seed_map[user_id], dtype=np.int64)
            frequency[selected] += 1
            total_instances += int(selected.size)
    topk = int(d4_cfg["G"])
    selected_indices = np.argsort(-frequency, kind="mergesort")[:topk].astype(np.int64, copy=False)
    mask = np.zeros(dim, dtype=bool)
    mask[selected_indices] = True
    union_mask = frequency > 0
    meta = {
        "mask_source": (
            "audit_summary_only_reconstructed_from_frozen_selector_frequency_topG"
            if not _audit_has_raw_selected_bits(audit_rows)
            else "audit_selected_bits_frequency_topG"
        ),
        "num_selected_bits": int(topk),
        "selected_bit_overlap_with_frozen": float(np.sum(mask & union_mask) / max(1, topk)),
        "seed_prefix": str(d4_cfg["seed_prefix"]),
        "num_ctm_seeds": int(d4_cfg["num_ctm_seeds"]),
        "selected_frequency_mean": float(np.mean(frequency[selected_indices])),
        "selected_frequency_min": int(np.min(frequency[selected_indices])),
        "selected_frequency_max": int(np.max(frequency[selected_indices])),
        "total_selected_instances": int(total_instances),
        "audit_csv_has_raw_selected_bits": bool(_audit_has_raw_selected_bits(audit_rows)),
    }
    np.savez_compressed(cache_path, mask=mask.astype(np.uint8), selected_indices=selected_indices, frequency=frequency)
    meta_path.write_text(__import__("json").dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return mask, meta


def compute_d4_selected_losses(
    student_z: torch.Tensor,
    teacher_z: torch.Tensor,
    selected_mask: torch.Tensor,
    *,
    high_conf_threshold: float,
    sign_margin: float,
) -> dict[str, torch.Tensor]:
    teacher_z = teacher_z.detach()
    selected_mask = selected_mask.to(device=student_z.device, dtype=torch.bool)
    selected_indices = torch.nonzero(selected_mask, as_tuple=False).view(-1)
    zero = torch.zeros((), device=student_z.device, dtype=student_z.dtype)
    if int(selected_indices.numel()) == 0:
        return {
            "loss_d4_mse": zero,
            "loss_d4_sign": zero,
            "loss_high_conf_sign": zero,
        }

    student_sel = student_z.index_select(1, selected_indices)
    teacher_sel = teacher_z.index_select(1, selected_indices)
    loss_d4_mse = torch.mean((student_sel - teacher_sel) ** 2)

    teacher_sign_sel = torch.where(teacher_sel >= 0.0, torch.ones_like(teacher_sel), -torch.ones_like(teacher_sel))
    high_conf_sel = (torch.abs(teacher_sel) >= float(high_conf_threshold)).to(student_z.dtype)
    sign_term_sel = F.relu(float(sign_margin) - student_sel * teacher_sign_sel) ** 2
    denom_sel = torch.sum(high_conf_sel)
    if float(denom_sel.item()) > 0.0:
        loss_d4_sign = torch.sum(high_conf_sel * sign_term_sel) / denom_sel
    else:
        loss_d4_sign = zero

    teacher_sign = torch.where(teacher_z >= 0.0, torch.ones_like(teacher_z), -torch.ones_like(teacher_z))
    high_conf_global = (torch.abs(teacher_z) >= float(high_conf_threshold)).to(student_z.dtype)
    sign_term_global = F.relu(float(sign_margin) - student_z * teacher_sign) ** 2
    denom_global = torch.sum(high_conf_global)
    if float(denom_global.item()) > 0.0:
        loss_high_conf_sign = torch.sum(high_conf_global * sign_term_global) / denom_global
    else:
        loss_high_conf_sign = zero

    return {
        "loss_d4_mse": loss_d4_mse,
        "loss_d4_sign": loss_d4_sign,
        "loss_high_conf_sign": loss_high_conf_sign,
    }


def compute_d4_selected_bit_drift(
    *,
    group_name: str,
    checkpoint_tag: str,
    current_split,
    baseline_split,
    selected_mask: np.ndarray,
) -> dict[str, Any]:
    current, baseline, _ = align_split_embeddings(current_split, baseline_split)
    selected_mask = np.asarray(selected_mask, dtype=bool)
    current_sel = np.asarray(current[:, selected_mask], dtype=np.float32)
    baseline_sel = np.asarray(baseline[:, selected_mask], dtype=np.float32)
    current_bits = hard_sign_binary(current_sel)
    baseline_bits = hard_sign_binary(baseline_sel)
    high_conf_sel = np.abs(baseline_sel) >= 0.20
    current_near_zero = float(np.mean(np.abs(current_sel) <= 0.10)) if current_sel.size else 0.0
    current_rows, current_arrays, _ = compute_exact_per_bit_quality(
        "selected_current",
        np.asarray(current_split.embeddings, dtype=np.float32),
        hard_sign_binary(np.asarray(current_split.embeddings, dtype=np.float32)),
        current_split,
    )
    _ = current_rows
    baseline_rows, baseline_arrays, _ = compute_exact_per_bit_quality(
        "selected_baseline",
        np.asarray(baseline_split.embeddings, dtype=np.float32),
        hard_sign_binary(np.asarray(baseline_split.embeddings, dtype=np.float32)),
        baseline_split,
    )
    _ = baseline_rows
    current_quality_gap = float(np.mean(np.asarray(current_arrays["quality_gap"], dtype=np.float64)[selected_mask]))
    baseline_quality_gap = float(np.mean(np.asarray(baseline_arrays["quality_gap"], dtype=np.float64)[selected_mask]))
    interpretation = "selected_quality_gap_improved"
    if current_quality_gap < baseline_quality_gap - 1e-6:
        interpretation = "selected_quality_gap_degraded"
    elif abs(current_quality_gap - baseline_quality_gap) <= 1e-6:
        interpretation = "selected_quality_gap_unchanged"
    return {
        "group_name": str(group_name),
        "checkpoint_tag": str(checkpoint_tag),
        "num_selected_bits": int(np.sum(selected_mask)),
        "d4_selected_bit_flip_vs_R0": float(np.mean(current_bits != baseline_bits)),
        "d4_selected_high_conf_flip_vs_R0": float(np.mean((current_bits != baseline_bits)[high_conf_sel])) if np.any(high_conf_sel) else 0.0,
        "d4_selected_near_zero_ratio": current_near_zero,
        "d4_selected_abs_z_mean_ratio": float(np.mean(np.abs(current_sel)) / (np.mean(np.abs(baseline_sel)) + 1e-8)),
        "d4_selected_z_std_ratio": float(np.std(current_sel) / (np.std(baseline_sel) + 1e-8)),
        "d4_selected_genuine_flip_mean": float(np.mean(np.asarray(current_arrays["genuine_flip_rate"], dtype=np.float64)[selected_mask])),
        "d4_selected_impostor_diff_mean": float(np.mean(np.asarray(current_arrays["impostor_diff_rate"], dtype=np.float64)[selected_mask])),
        "d4_selected_quality_gap": current_quality_gap,
        "interpretation": interpretation,
    }

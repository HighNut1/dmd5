from __future__ import annotations

import math

import numpy as np

from load_global_branch_audit_resources import GUARD


def load_baseline_split(path: str) -> dict:
    data = np.load(path, allow_pickle=True)
    z = np.asarray(data.get("embeddings", data.get("z_prebinary")), dtype=np.float32)
    return {
        "z": z,
        "labels": np.asarray(data.get("labels", data.get("identity_ids")), dtype=np.int64),
        "finger_ids": np.asarray([str(x) for x in np.asarray(data.get("user_ids", data.get("finger_ids"))).tolist()], dtype=object),
        "paths": np.asarray([str(x) for x in np.asarray(data.get("image_paths", data.get("paths"))).tolist()], dtype=object),
    }


def align_reference(global_payload: dict, baseline_payload: dict) -> tuple[np.ndarray, str, dict]:
    global_paths = [str(x) for x in global_payload["paths"].tolist()]
    baseline_paths = [str(x) for x in baseline_payload["paths"].tolist()]
    path_to_idx = {p: i for i, p in enumerate(baseline_paths)}
    if all(p in path_to_idx for p in global_paths):
        idx = np.asarray([path_to_idx[p] for p in global_paths], dtype=np.int64)
        return baseline_payload["z"][idx], "paths", {"path_alignment_count": int(len(idx))}
    if len(global_payload["z"]) == len(baseline_payload["z"]):
        same_labels = bool(np.array_equal(global_payload["labels"], baseline_payload["labels"]))
        same_fids = bool(np.array_equal(global_payload["finger_ids"].astype(str), baseline_payload["finger_ids"].astype(str)))
        if same_labels and same_fids:
            return baseline_payload["z"], "npz_order_with_label_finger_verification", {"same_labels": same_labels, "same_finger_ids": same_fids}
    return np.full_like(global_payload["z"], np.nan), "alignment_failed", {"same_length": bool(len(global_payload["z"]) == len(baseline_payload["z"]))}


def evaluate_stability(global_payload: dict, baseline_payload: dict, selected_bits: np.ndarray | None = None) -> dict:
    ref, method, audit = align_reference(global_payload, baseline_payload)
    z = np.asarray(global_payload["z"], dtype=np.float32)
    if np.isnan(ref).all():
        return {
            "global_bit_flip_vs_R0": math.nan,
            "global_high_conf_bit_flip_020": math.nan,
            "global_selected_bit_flip_vs_R0": math.nan,
            "global_z_cosine_vs_R0": math.nan,
            "global_mean_abs_delta_z": math.nan,
            "global_selected_mean_abs_delta_z": math.nan,
            "global_bit_flip_pass": False,
            "global_stability_metrics_complete": False,
            "alignment_method": method,
            **audit,
        }
    flips = (z >= 0) != (ref >= 0)
    high_conf = np.abs(ref) >= 0.20
    cos = np.sum(z * ref, axis=1) / (np.linalg.norm(z, axis=1) * np.linalg.norm(ref, axis=1) + 1e-12)
    if selected_bits is None:
        selected_bits = np.arange(min(768, z.shape[1]), dtype=np.int64)
    row = {
        "global_bit_flip_vs_R0": float(np.mean(flips)),
        "global_high_conf_bit_flip_020": float(np.mean(flips[high_conf])) if high_conf.any() else 0.0,
        "global_selected_bit_flip_vs_R0": float(np.mean(flips[:, selected_bits])),
        "global_z_cosine_vs_R0": float(np.mean(cos)),
        "global_mean_abs_delta_z": float(np.mean(np.abs(z - ref))),
        "global_selected_mean_abs_delta_z": float(np.mean(np.abs(z[:, selected_bits] - ref[:, selected_bits]))),
        "global_bit_flip_pass": bool(float(np.mean(flips)) <= GUARD["bit_flip_guardrail"]),
        "global_stability_metrics_complete": True,
        "alignment_method": method,
    }
    row.update(audit)
    return row


"""Audit whether Week5B exported embeddings differ by group."""

from __future__ import annotations

from typing import Any

import numpy as np

from . import ROOT, WEEK5B, cosine_mean, npz_scalar, sha256_file, write_csv, write_json


def run(config: dict[str, Any]) -> dict[str, Any]:
    tol = float(config.get("embedding_effect_tol", 1e-7))
    dims = np.arange(int(config.get("selected_dims_count", 768)))
    g0_path = WEEK5B / "embeddings/G0_no_train_replay_db1_embeddings.npz"
    g0 = np.load(g0_path, allow_pickle=True)
    z0 = g0["prebinary_z"].astype(np.float32)
    p0 = g0["image_paths"].astype(str)
    s0 = g0["split"].astype(str)
    rows = []
    for group in config["trained_groups"]:
        p = WEEK5B / "embeddings" / f"{group}_db1_embeddings.npz"
        exists = p.exists()
        row: dict[str, Any] = {"group": group, "npz_exists": exists}
        if exists:
            z = np.load(p, allow_pickle=True)
            zz = z["prebinary_z"].astype(np.float32)
            paths_match = bool(np.array_equal(p0, z["image_paths"].astype(str)))
            splits_match = bool(np.array_equal(s0, z["split"].astype(str)))
            diff = zz - z0
            sel_diff = diff[:, dims]
            sign0 = np.sign(z0)
            sign = np.sign(zz)
            sel_sign0 = np.sign(z0[:, dims])
            sel_sign = np.sign(zz[:, dims])
            active0 = np.abs(z0[:, dims]) >= 0.02
            active = np.abs(zz[:, dims]) >= 0.02
            pre_mae = float(np.mean(np.abs(diff)))
            sel_mae = float(np.mean(np.abs(sel_diff)))
            sign_flip = float(np.mean(sign != sign0))
            sign_flip_sel = float(np.mean(sel_sign != sel_sign0))
            active_flip = float(np.mean(active != active0))
            effect = bool(paths_match and (pre_mae > tol or sel_mae > tol or sign_flip_sel > 0))
            row.update(
                {
                    "image_paths_match": paths_match,
                    "split_labels_match": splits_match,
                    "prebinary_shape": f"{zz.shape[0]}x{zz.shape[1]}",
                    "prebinary_MAE": pre_mae,
                    "prebinary_max_abs_diff": float(np.max(np.abs(diff))),
                    "cosine_mean": cosine_mean(z0, zz),
                    "selected_MAE": sel_mae,
                    "selected_max_abs_diff": float(np.max(np.abs(sel_diff))),
                    "sign_flip_rate_full1024": sign_flip,
                    "sign_flip_rate_selected": sign_flip_sel,
                    "active_mask_flip_rate_selected": active_flip,
                    "hard_binary_diff": "",
                    "embedding_file_hash": sha256_file(p),
                    "embedding_effect_pass": effect,
                    "npz_group": npz_scalar(z["group"]) if "group" in z.files else "",
                    "npz_checkpoint": npz_scalar(z["checkpoint"]) if "checkpoint" in z.files else "",
                }
            )
        rows.append(row)
    write_csv(ROOT / "results/embedding_delta_audit.csv", rows, ["group", "npz_exists", "image_paths_match", "split_labels_match", "prebinary_shape", "prebinary_MAE", "prebinary_max_abs_diff", "cosine_mean", "selected_MAE", "selected_max_abs_diff", "sign_flip_rate_full1024", "sign_flip_rate_selected", "active_mask_flip_rate_selected", "hard_binary_diff", "embedding_file_hash", "embedding_effect_pass", "npz_group", "npz_checkpoint"])
    payload = {"rows": rows, "embedding_effect_pass_any": any(r.get("embedding_effect_pass") for r in rows), "all_groups_embedding_mae_zero": all(float(r.get("prebinary_MAE", 0) or 0) == 0 for r in rows), "DB2_accessed": False}
    write_json(ROOT / "results/embedding_delta_audit.json", payload)
    return payload

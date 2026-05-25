"""Compute DB1 pair-level active-overlap/component features."""

from __future__ import annotations

from typing import Any

import numpy as np

from . import ROOT, component_arrays, load_npz, pair_rows, summary, write_csv, write_json


def _features_for_split(split: str, comps: dict[str, np.ndarray]) -> list[dict[str, Any]]:
    rows = pair_rows(split)
    active = comps["active"] > 0
    soft = comps["soft"]
    ternary = comps["ternary"]
    out = []
    for p in rows:
        li = int(p["left_index"])
        ri = int(p["right_index"])
        a = active[li]
        b = active[ri]
        overlap = int(np.logical_and(a, b).sum())
        denom = int(max(np.logical_or(a, b).sum(), 1))
        soft_a, soft_b = soft[li], soft[ri]
        tern_a, tern_b = ternary[li], ternary[ri]
        soft_score = float(np.dot(soft_a, soft_b) / max(float(np.linalg.norm(soft_a) * np.linalg.norm(soft_b)), 1e-12))
        tern_score = float(np.dot(tern_a, tern_b) / max(float(np.linalg.norm(tern_a) * np.linalg.norm(tern_b)), 1e-12))
        out.append(
            {
                "pair_id": p["pair_id"],
                "left_index": li,
                "right_index": ri,
                "label": int(p["label"]),
                "split": split,
                "soft_dist": soft_score,
                "ternary_dist": tern_score,
                "fusion_original": 0.05 * soft_score + 0.95 * tern_score,
                "active_overlap": overlap,
                "active_denominator": denom,
                "enroll_active_count": int(a.sum()),
                "probe_active_count": int(b.sum()),
                "active_ratio_mean": float((a.mean() + b.mean()) / 2.0),
                "soft_norm_enroll": float(np.linalg.norm(soft_a)),
                "soft_norm_probe": float(np.linalg.norm(soft_b)),
                "ternary_norm_enroll": float(np.linalg.norm(tern_a)),
                "ternary_norm_probe": float(np.linalg.norm(tern_b)),
                "quality_proxy": float(overlap / denom),
            }
        )
    return out


def run() -> dict[str, Any]:
    data = load_npz()
    comps = component_arrays(data["z"])
    payload: dict[str, Any] = {"splits": {}, "component_issue_confirmed": True}
    fieldnames = [
        "pair_id",
        "left_index",
        "right_index",
        "label",
        "split",
        "soft_dist",
        "ternary_dist",
        "fusion_original",
        "active_overlap",
        "active_denominator",
        "enroll_active_count",
        "probe_active_count",
        "active_ratio_mean",
        "soft_norm_enroll",
        "soft_norm_probe",
        "ternary_norm_enroll",
        "ternary_norm_probe",
        "quality_proxy",
    ]
    names = {"calibration": "calibration", "validation": "validation", "final_test": "final_diagnostic"}
    for split, out_name in names.items():
        rows = _features_for_split(split, comps)
        write_csv(ROOT / f"results/db1_pair_features_{out_name}.csv", rows, fieldnames)
        overlap = np.asarray([r["active_overlap"] for r in rows], dtype=np.float64)
        denom = np.asarray([r["active_denominator"] for r in rows], dtype=np.float64)
        payload["splits"][split] = {
            "num_pairs": len(rows),
            "active_overlap": summary(overlap),
            "active_denominator": summary(denom),
        }
    write_json(ROOT / "results/active_overlap_feature_summary.json", payload)
    return payload


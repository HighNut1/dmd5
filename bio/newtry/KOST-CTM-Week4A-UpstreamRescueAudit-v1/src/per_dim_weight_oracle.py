"""Per-dimension reliability weighting oracle."""

from __future__ import annotations

from typing import Any

import numpy as np

from . import ROOT, calval_dev_eval, dim_set, final_diagnostic_eval, load_npz, read_csv_dicts, write_csv, write_json


def _weights_for_dims(dims: np.ndarray) -> dict[str, np.ndarray]:
    rows = read_csv_dicts(ROOT / "results/dim_reliability_table.csv")
    by_dim = {int(r["dim"]): r for r in rows}
    def arr(key: str) -> np.ndarray:
        x = np.asarray([float(by_dim[int(d)][key]) for d in dims], dtype=np.float64)
        x = np.maximum(x, 0.0)
        if np.all(x == 0):
            x = np.ones_like(x)
        return x / max(float(np.mean(x)), 1e-12)
    return {
        "W0_uniform": np.ones(dims.size, dtype=np.float64),
        "W1_sign_stability": arr("genuine_sign_stability"),
        "W2_impostor_separation": arr("impostor_sign_separation"),
        "W3_active_stability": arr("active_stability"),
        "W4_combined_reliability": arr("reliability_score"),
    }


def run() -> dict[str, Any]:
    z = load_npz()["z"]
    rows = []
    manifest: dict[str, Any] = {"fit_data": "DB1 calibration reliability only", "DB1_final_used_for_weight_fitting": False, "DB2_accessed": False, "schemes": {}}
    for space in ("selected768", "full1024"):
        dims = dim_set(space)
        schemes = _weights_for_dims(dims)
        for scheme, weights in schemes.items():
            manifest["schemes"][f"{space}:{scheme}"] = {
                "min": float(np.min(weights)),
                "max": float(np.max(weights)),
                "mean": float(np.mean(weights)),
            }
            for score_type, soft_weight in (("soft", 1.0), ("ternary", 0.0), ("fusion", 0.05)):
                dev = calval_dev_eval(z, dims, soft_weight=soft_weight, weights=weights)
                final = final_diagnostic_eval(z, dims, soft_weight=soft_weight, weights=weights)
                rows.append(
                    {
                        "space": space,
                        "scheme": scheme,
                        "score_type": score_type,
                        "val_eer": dev["cal_to_val"]["eer"],
                        "val_balanced": dev["cal_to_val"]["balanced"],
                        "dev_eer": dev["dev_eer"],
                        "dev_balanced": dev["dev_balanced"],
                        "final_diag_eer": final["eer"],
                        "final_diag_balanced": final["balanced"],
                        "final_diag_only": True,
                    }
                )
    rows.sort(key=lambda r: (float(r["dev_balanced"]), float(r["dev_eer"])))
    fieldnames = ["space", "scheme", "score_type", "val_eer", "val_balanced", "dev_eer", "dev_balanced", "final_diag_eer", "final_diag_balanced", "final_diag_only"]
    write_csv(ROOT / "results/per_dim_weight_oracle_summary.csv", rows, fieldnames)
    write_json(ROOT / "results/per_dim_weight_manifest.json", manifest)
    return {"best": rows[0] if rows else None}

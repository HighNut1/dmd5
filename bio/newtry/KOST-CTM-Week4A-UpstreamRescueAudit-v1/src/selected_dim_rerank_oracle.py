"""Reliability-reranked selected dimension oracle."""

from __future__ import annotations

from typing import Any

import numpy as np

from . import K_VALUES, ROOT, calval_dev_eval, final_diagnostic_eval, load_npz, read_csv_dicts, write_csv, write_json


def _ranked_dims() -> np.ndarray:
    rows = read_csv_dicts(ROOT / "results/dim_reliability_table.csv")
    scored = [(int(r["dim"]), float(r["reliability_score"])) for r in rows]
    scored.sort(key=lambda x: x[1], reverse=True)
    return np.asarray([d for d, _ in scored], dtype=np.int64)


def run() -> dict[str, Any]:
    z = load_npz()["z"]
    ranked = _ranked_dims()
    rows = []
    for k in K_VALUES:
        dims = ranked[:k]
        write_json(ROOT / f"results/selected_dim_sets/top{k}_calibration_reliability.json", {
            "K": int(k),
            "selected_dim_source": "DB1 calibration reliability score",
            "DB1_final_used": False,
            "DB2_accessed": False,
            "dims": [int(x) for x in dims.tolist()],
        })
        for score_type, soft_weight in (("soft", 1.0), ("ternary", 0.0), ("fusion", 0.05)):
            dev = calval_dev_eval(z, dims, soft_weight=soft_weight)
            final = final_diagnostic_eval(z, dims, soft_weight=soft_weight)
            rows.append(
                {
                    "K": int(k),
                    "score_type": score_type,
                    "val_eer": dev["cal_to_val"]["eer"],
                    "val_balanced": dev["cal_to_val"]["balanced"],
                    "dev_eer": dev["dev_eer"],
                    "dev_balanced": dev["dev_balanced"],
                    "final_diag_eer": final["eer"],
                    "final_diag_balanced": final["balanced"],
                    "selected_dim_source": "calibration_reliability_rerank",
                    "final_diag_only": True,
                }
            )
    rows.sort(key=lambda r: (float(r["dev_balanced"]), float(r["dev_eer"])))
    fieldnames = ["K", "score_type", "val_eer", "val_balanced", "dev_eer", "dev_balanced", "final_diag_eer", "final_diag_balanced", "selected_dim_source", "final_diag_only"]
    write_csv(ROOT / "results/selected_dim_rerank_oracle_summary.csv", rows, fieldnames)
    return {"best": rows[0] if rows else None}

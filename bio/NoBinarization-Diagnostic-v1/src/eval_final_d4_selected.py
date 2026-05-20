from __future__ import annotations

import csv
from pathlib import Path
from typing import Any


FIELDS = [
    "method_id",
    "source_method_id",
    "source_experiment",
    "source_family",
    "checkpoint_tag",
    "representation_type",
    "beta",
    "tau",
    "w_max",
    "selected_dims_used",
    "selected_resource_mode",
    "effective_dim",
    "average_effective_dim",
    "EER",
    "AUC",
    "allpairs_eer",
    "allpairs_auc",
    "overlap_proxy",
    "r0_hard_final_d4_baseline",
    "selected_available",
    "diagnostic_only",
    "deploy_candidate",
]


def write_selected_dim_eval(config: dict[str, Any], rows: list[dict[str, Any]], selected_available: bool) -> list[dict[str, Any]]:
    out = [row for row in rows if str(row.get("selected_dims_used", "")).lower() in {"true", "1"} or row.get("selected_dims_used") is True]
    if not selected_available:
        out = [
            {
                "method_id": "selected_unavailable",
                "selected_resource_mode": "unavailable",
                "selected_available": False,
                "diagnostic_only": True,
                "deploy_candidate": False,
                "r0_hard_final_d4_baseline": config["anchors"]["hard_final_d4_eer"],
            }
        ]
    for row in out:
        row["r0_hard_final_d4_baseline"] = config["anchors"]["hard_final_d4_eer"]
        row["selected_available"] = bool(selected_available)
        row["diagnostic_only"] = True
        row["deploy_candidate"] = False
    path = Path(config["experiment_root"]) / "results" / "selected_dim_eval.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        for row in out:
            writer.writerow({key: row.get(key, "") for key in FIELDS})
    return out

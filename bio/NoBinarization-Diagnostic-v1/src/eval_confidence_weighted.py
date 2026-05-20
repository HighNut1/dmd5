from __future__ import annotations

import csv
from pathlib import Path
from typing import Any


FIELDS = ["method_id", "source_method_id", "source_experiment", "source_family", "checkpoint_tag", "representation_type", "w_max", "selected_dims_used", "EER", "AUC", "allpairs_eer", "overlap_proxy", "diagnostic_only", "deploy_candidate", "best_weighted_for_source"]


def write_weighted_hamming_sweep(config: dict[str, Any], rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = [row for row in rows if row.get("representation_type") == "confidence_weighted_hamming"]
    best_by_source: dict[str, str] = {}
    for source in sorted({row["source_method_id"] for row in out}):
        source_rows = [row for row in out if row["source_method_id"] == source]
        best = min(source_rows, key=lambda row: float(row["EER"]) if row.get("EER") not in {None, ""} else 999.0)
        best_by_source[source] = best["method_id"]
    for row in out:
        row["diagnostic_only"] = True
        row["deploy_candidate"] = False
        row["best_weighted_for_source"] = row["method_id"] == best_by_source.get(row["source_method_id"])
    path = Path(config["experiment_root"]) / "results" / "weighted_hamming_sweep.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        for row in out:
            writer.writerow({key: row.get(key, "") for key in FIELDS})
    return out

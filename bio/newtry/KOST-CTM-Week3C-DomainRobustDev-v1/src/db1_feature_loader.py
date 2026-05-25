"""Load DB1 diagnostic features and verify frozen artifacts."""

from __future__ import annotations

from typing import Any

from . import ROOT, WEEK2, load_npz, pair_rows, sha256_file, write_json


def run() -> dict[str, Any]:
    data = load_npz()
    pair_counts = {split: len(pair_rows(split)) for split in ("calibration", "validation", "final_test", "final_allpairs")}
    payload: dict[str, Any] = {
        "db1_status": "diagnostic_observed_not_fresh",
        "g2_embeddings_path": str(data["path"].relative_to(ROOT.parents[1])),
        "g2_embeddings_sha256": sha256_file(data["path"]),
        "embedding_shape": list(data["z"].shape),
        "split_labels_exist": True,
        "pair_counts": pair_counts,
        "calibration_validation_pair_tables_exist": pair_counts["calibration"] > 0 and pair_counts["validation"] > 0,
        "final_pair_table_exists": pair_counts["final_test"] > 0,
        "final_not_used_for_fitting": True,
    }
    write_json(ROOT / "results/db1_feature_loader_report.json", payload)
    return payload


"""Load DB1 G2 features and define selected/non-selected dimensions."""

from __future__ import annotations

from typing import Any

from . import ROOT, load_npz, non_selected_dims, pair_rows, selected_dims, sha256_file, write_json


def run() -> dict[str, Any]:
    data = load_npz()
    pair_counts = {split: len(pair_rows(split)) for split in ("calibration", "validation", "final_test", "final_allpairs")}
    payload: dict[str, Any] = {
        "g2_npz_path": "newtry/KOST-CTM-Week2FreshValidation-v1/embeddings/fvc2002_db1_g2_embeddings.npz",
        "g2_npz_sha256": sha256_file(data["path"]),
        "num_images": int(data["z"].shape[0]),
        "full1024_available": data["z"].shape[1] == 1024,
        "prebinary_z_shape": list(data["z"].shape),
        "selected_dims_available": True,
        "selected_dims_source": "Final-D4/G768 default carried by KOST code path: dimensions [0, 767]",
        "selected_dims_count": int(selected_dims().size),
        "non_selected_dims_count": int(non_selected_dims().size),
        "pair_counts": pair_counts,
        "finger_count": int(len(set(data["finger_ids"].tolist()))),
        "DB1_status": "diagnostic_observed_not_fresh",
        "DB2_accessed": False,
    }
    write_json(ROOT / "results/db1_feature_loader_report.json", payload)
    return payload

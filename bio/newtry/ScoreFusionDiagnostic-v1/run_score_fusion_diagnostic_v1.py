from __future__ import annotations

import csv
import json
import sys
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np


SCHEME_ROOT = Path(__file__).resolve().parent
BIO_ROOT = SCHEME_ROOT.parents[1]
NOBIN_ROOT = BIO_ROOT / "NoBinarization-Diagnostic-v1"
RESULTS_DIR = SCHEME_ROOT / "results"

if str(NOBIN_ROOT) not in sys.path:
    sys.path.insert(0, str(NOBIN_ROOT))

from src.distance_metrics import (  # noqa: E402
    all_pairs,
    compute_distance,
    protocol_pairs,
    roc_metrics_from_distances,
    selected_indices_by_user,
)


CONFIG = json.loads((NOBIN_ROOT / "configs/no_binarization_default.json").read_text(encoding="utf-8"))


SOURCES = {
    "r0": {
        "npz": Path(CONFIG["r0_test_npz"]),
        "method_id": "R0_DataHub_Replay",
    },
    "ofg_g2": {
        "npz": Path("/root/autodl-tmp/cui/bio/OFG-HashNet-v1/embeddings/G2_OFG_multichannel/epoch001/test_embeddings.npz"),
        "method_id": "OFGv1_G2_multichannel_epoch001",
    },
    "ofg_g1": {
        "npz": Path("/root/autodl-tmp/cui/bio/OFG-HashNet-v1/embeddings/G1_RGB_train_control/epoch001/test_embeddings.npz"),
        "method_id": "OFGv1_G1_RGB_epoch001",
    },
    "ofg_g3": {
        "npz": Path("/root/autodl-tmp/cui/bio/OFG-HashNet-v1/embeddings/G3_OFG_dualstream_gate/epoch001/test_embeddings.npz"),
        "method_id": "OFGv1_G3_dualstream_epoch001",
    },
}


COMPONENT_SPECS = [
    ("r0_w1_sel", "r0", {"representation_type": "confidence_weighted_hamming", "w_max": 1.0, "selected_dims_used": True, "effective_dim": 768}),
    ("r0_hard_sel", "r0", {"representation_type": "hard_binary_sign", "selected_dims_used": True, "effective_dim": 768}),
    ("ofg_g2_w2_sel", "ofg_g2", {"representation_type": "confidence_weighted_hamming", "w_max": 2.0, "selected_dims_used": True, "effective_dim": 768}),
    ("ofg_g2_w05_full", "ofg_g2", {"representation_type": "confidence_weighted_hamming", "w_max": 0.5, "selected_dims_used": False, "effective_dim": 1024}),
    ("ofg_g2_ternary_t01_sel", "ofg_g2", {"representation_type": "ternary_code", "tau": 0.10, "selected_dims_used": True, "effective_dim": 768}),
    ("ofg_g2_ternary_t02_sel", "ofg_g2", {"representation_type": "ternary_code", "tau": 0.02, "selected_dims_used": True, "effective_dim": 768}),
    ("ofg_g2_soft_b10_sel", "ofg_g2", {"representation_type": "soft_tanh_beta", "beta": 10.0, "selected_dims_used": True, "effective_dim": 768}),
    ("ofg_g1_ternary_t05_sel", "ofg_g1", {"representation_type": "ternary_code", "tau": 0.05, "selected_dims_used": True, "effective_dim": 768}),
    ("ofg_g3_soft_b31_sel", "ofg_g3", {"representation_type": "soft_tanh_beta", "beta": 31.0, "selected_dims_used": True, "effective_dim": 768}),
]


def load_split(npz_path: Path) -> dict[str, Any]:
    data = np.load(npz_path, allow_pickle=True)
    z = None
    for key in ("prebinary_z", "embeddings", "z_prebinary", "raw_embeddings"):
        if key in data.files:
            z = np.asarray(data[key], dtype=np.float32)
            break
    if z is None:
        raise RuntimeError(f"no z key in {npz_path}")
    users = np.asarray(data["user_ids"]).astype(str)
    if "impression_ids" in data.files:
        impressions = np.asarray(data["impression_ids"], dtype=np.int64)
    else:
        impressions = np.arange(len(users), dtype=np.int64)
    return {"z": z, "user_ids": users, "impression_ids": impressions}


def normalize(values: np.ndarray, mode: str) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if mode == "raw":
        return arr.astype(np.float32)
    if mode == "zscore":
        return ((arr - np.mean(arr)) / max(float(np.std(arr)), 1e-8)).astype(np.float32)
    if mode == "robust":
        med = float(np.median(arr))
        iqr = float(np.percentile(arr, 75) - np.percentile(arr, 25))
        return ((arr - med) / max(iqr, 1e-8)).astype(np.float32)
    raise ValueError(mode)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fields})


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    loaded = {name: load_split(meta["npz"]) for name, meta in SOURCES.items()}
    base = loaded["r0"]
    p_left, p_right, p_y = protocol_pairs(base["user_ids"], base["impression_ids"])
    a_left, a_right, a_y = all_pairs(base["user_ids"])

    selected_cache: dict[str, tuple[dict[str, np.ndarray], dict[str, Any]]] = {}
    component_rows: list[dict[str, Any]] = []
    components: dict[str, dict[str, np.ndarray]] = {}
    for name, source_name, spec in COMPONENT_SPECS:
        source = loaded[source_name]
        if not np.all(source["user_ids"].astype(str) == base["user_ids"].astype(str)):
            raise RuntimeError(f"user order mismatch: {name}")
        selected = None
        if bool(spec.get("selected_dims_used")):
            method_id = SOURCES[source_name]["method_id"]
            if method_id not in selected_cache:
                selected_cache[method_id] = selected_indices_by_user(source["user_ids"], CONFIG, int(source["z"].shape[1]))
            selected = selected_cache[method_id][0]
        proto_dist, _ = compute_distance(source["z"], source["user_ids"], p_left, p_right, spec, selected_by_user=selected)
        all_dist, _ = compute_distance(source["z"], source["user_ids"], a_left, a_right, spec, selected_by_user=selected)
        proto = roc_metrics_from_distances(proto_dist, p_y)
        allm = roc_metrics_from_distances(all_dist, a_y)
        overlap = float(np.percentile(all_dist[a_y == 1], 95) - np.percentile(all_dist[a_y == 0], 5))
        components[name] = {"proto": proto_dist.astype(np.float32), "all": all_dist.astype(np.float32)}
        component_rows.append(
            {
                "component": name,
                "source": source_name,
                "EER": proto["EER"],
                "AUC": proto["AUC"],
                "allpairs_eer": allm["EER"],
                "overlap_proxy": overlap,
            }
        )

    fusion_rows: list[dict[str, Any]] = []
    alpha_grid = [round(x * 0.05, 2) for x in range(21)]
    for a_name, b_name in combinations(components, 2):
        for norm_mode in ("raw", "zscore", "robust"):
            a_proto = normalize(components[a_name]["proto"], norm_mode)
            b_proto = normalize(components[b_name]["proto"], norm_mode)
            a_all = normalize(components[a_name]["all"], norm_mode)
            b_all = normalize(components[b_name]["all"], norm_mode)
            for alpha in alpha_grid:
                fused = float(alpha) * a_proto + (1.0 - float(alpha)) * b_proto
                fused_all = float(alpha) * a_all + (1.0 - float(alpha)) * b_all
                proto = roc_metrics_from_distances(fused, p_y)
                allm = roc_metrics_from_distances(fused_all, a_y)
                overlap = float(np.percentile(fused_all[a_y == 1], 95) - np.percentile(fused_all[a_y == 0], 5))
                fusion_rows.append(
                    {
                        "fusion": f"{alpha:.2f}*{a_name}+{1-alpha:.2f}*{b_name}",
                        "component_a": a_name,
                        "component_b": b_name,
                        "alpha": alpha,
                        "normalization": norm_mode,
                        "EER": proto["EER"],
                        "AUC": proto["AUC"],
                        "allpairs_eer": allm["EER"],
                        "overlap_proxy": overlap,
                        "diagnostic_only": True,
                        "deploy_candidate": False,
                    }
                )
    component_rows = sorted(component_rows, key=lambda row: float(row["EER"]))
    fusion_rows = sorted(fusion_rows, key=lambda row: float(row["EER"]))
    write_csv(RESULTS_DIR / "component_eval.csv", component_rows)
    write_csv(RESULTS_DIR / "fusion_sweep.csv", fusion_rows)
    report = {
        "best_component": component_rows[0],
        "best_fusion": fusion_rows[0],
        "sub7_available": bool(float(fusion_rows[0]["EER"]) < 0.07 or float(component_rows[0]["EER"]) < 0.07),
        "diagnostic_only": True,
        "reason": "fusion weights/components are selected on final protocol distances",
    }
    (RESULTS_DIR / "score_fusion_decision_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()


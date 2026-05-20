from __future__ import annotations

from typing import Any

import numpy as np

from .fa_fr_analysis import score_summary
from .load_pair_scores import rows_to_arrays, unique_fingers
from .reporting import ROOT, write_csv, write_json
from .robust_fusion_search import fused_score


def run_bootstrap(rows: list[dict[str, Any]], consensus_cfg: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    arr = rows_to_arrays(rows)
    threshold = float(consensus_cfg["threshold"])
    candidate_scores = fused_score(arr, consensus_cfg, threshold)
    pair_fingers = np.asarray([str(row["finger_a"]) for row in rows])
    fingers = unique_fingers(rows)
    n_boot = int(config.get("num_bootstrap", 1000))
    rng = np.random.default_rng(int(config.get("bootstrap_seed", 20260519)))
    boot_rows: list[dict[str, Any]] = []
    improvements: list[float] = []
    for b in range(n_boot):
        sampled = rng.choice(fingers, size=len(fingers), replace=True)
        idx_chunks = [np.where(pair_fingers == finger)[0] for finger in sampled]
        idx = np.concatenate(idx_chunks)
        labels = arr["labels"][idx]
        base = arr["global"][idx]
        cand = candidate_scores[idx]
        base_eer = score_summary(labels, base, compute_auc=False)["eer"]
        cand_eer = score_summary(labels, cand, compute_auc=False)["eer"]
        improvement = float(base_eer - cand_eer)
        improvements.append(improvement)
        boot_rows.append({"bootstrap_id": b, "baseline_eer": base_eer, "candidate_eer": cand_eer, "improvement": improvement})
    imp = np.asarray(improvements, dtype=np.float64)
    summary = {
        "num_bootstrap": n_boot,
        "bootstrap_mean_improvement": float(np.mean(imp)),
        "bootstrap_ci95": [float(np.quantile(imp, 0.025)), float(np.quantile(imp, 0.975))],
        "bootstrap_p_improve": float(np.mean(imp > 0.0)),
        "improvement_statistically_stable": bool(float(np.quantile(imp, 0.025)) > 0.0),
    }
    write_csv(ROOT / "results" / "bootstrap_significance.csv", boot_rows)
    write_json(ROOT / "results" / "bootstrap_summary.json", summary)
    return summary

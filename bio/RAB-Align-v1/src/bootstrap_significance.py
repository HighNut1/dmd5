from __future__ import annotations

from typing import Any

import numpy as np

from .fa_fr_analysis import score_summary
from .load_pair_scores import rows_to_arrays, unique_fingers
from .nested_cv_eval import consensus_config_for_variant, fused_score
from .reporting import ROOT, write_csv, write_json


def run_bootstrap_by_alignment(
    rows: list[dict[str, Any]],
    variants: dict[str, dict[str, Any]],
    nested: dict[str, Any],
    config: dict[str, Any],
) -> dict[str, Any]:
    arr = rows_to_arrays(rows)
    fingers = unique_fingers(rows)
    pair_fingers = np.asarray([str(r["finger_a"]) for r in rows])
    n_boot = int(config.get("num_bootstrap", 1000))
    rng = np.random.default_rng(int(config.get("bootstrap_seed", 20260519)))
    boot_rows: list[dict[str, Any]] = []
    summary: dict[str, Any] = {}
    for variant, payload in variants.items():
        cfg = consensus_config_for_variant(nested["fold_results"], variant)
        scores = fused_score(arr["global"], payload["scores"].astype(np.float32), cfg, float(cfg["threshold"]))
        improvements: list[float] = []
        for b in range(n_boot):
            sampled = rng.choice(fingers, size=len(fingers), replace=True)
            idx = np.concatenate([np.where(pair_fingers == finger)[0] for finger in sampled])
            labels = arr["labels"][idx]
            base_eer = score_summary(labels, arr["global"][idx], compute_auc=False)["eer"]
            cand_eer = score_summary(labels, scores[idx], compute_auc=False)["eer"]
            improvement = float(base_eer - cand_eer)
            improvements.append(improvement)
            boot_rows.append({"variant": variant, "bootstrap_id": b, "baseline_eer": base_eer, "candidate_eer": cand_eer, "improvement": improvement})
        imp = np.asarray(improvements, dtype=np.float64)
        summary[variant] = {
            "variant": variant,
            "num_bootstrap": n_boot,
            "bootstrap_mean_improvement": float(np.mean(imp)),
            "bootstrap_ci95": [float(np.quantile(imp, 0.025)), float(np.quantile(imp, 0.975))],
            "bootstrap_p_improve": float(np.mean(imp > 0.0)),
            "improvement_statistically_stable": bool(float(np.quantile(imp, 0.025)) > 0.0),
            "consensus_config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.items()},
        }
    best_variant = nested["summary"]["best_variant"]
    payload = {"best_variant": best_variant, "best": summary[best_variant], "per_variant": summary}
    write_csv(ROOT / "results" / "bootstrap_by_alignment.csv", boot_rows)
    write_json(ROOT / "results" / "bootstrap_alignment_summary.json", payload)
    return payload


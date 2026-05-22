from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from . import EXPECTED_G2_FINAL_EER, H1_FINAL_D4_EER, RESULTS_DIR, TEMPLATES_DIR, write_csv, write_json
from .g2_score_replay import read_score_table, roc_metrics


def distribution(scores: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    scores = np.asarray(scores, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.int8)
    genuine = scores[labels == 1]
    impostor = scores[labels == 0]
    return {
        "genuine_mean": float(np.mean(genuine)),
        "genuine_std": float(np.std(genuine)),
        "genuine_p95": float(np.percentile(genuine, 95)),
        "genuine_p99": float(np.percentile(genuine, 99)),
        "impostor_mean": float(np.mean(impostor)),
        "impostor_std": float(np.std(impostor)),
        "impostor_p1": float(np.percentile(impostor, 1)),
        "impostor_p5": float(np.percentile(impostor, 5)),
        "separation_gap": float(np.mean(impostor) - np.mean(genuine)),
    }


def manifest_storage_bits(variant: str) -> int:
    path = TEMPLATES_DIR / variant / "template_manifest.json"
    if not path.exists():
        return 0
    return int(json.loads(path.read_text(encoding="utf-8")).get("storage_bits_per_template", 0))


def run_systemb_eval(variant_names: list[str], threshold_rows: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    threshold_by_variant = {row["variant"]: row for row in (threshold_rows or [])}
    rows: list[dict[str, Any]] = []
    for variant in variant_names:
        final_path = RESULTS_DIR / variant / "scores_final_test.csv"
        if not final_path.exists():
            continue
        final_scores, final_labels = read_score_table(final_path, score_col="qctf_fusion_score")
        final_metrics = roc_metrics(final_scores, final_labels)
        allpairs = None
        allpairs_path = RESULTS_DIR / variant / "scores_final_allpairs.csv"
        all_auc = None
        if allpairs_path.exists():
            all_scores, all_labels = read_score_table(allpairs_path, score_col="qctf_fusion_score")
            all_m = roc_metrics(all_scores, all_labels)
            allpairs = float(all_m["EER"])
            all_auc = float(all_m["AUC"])
        dist = distribution(final_scores, final_labels)
        storage = manifest_storage_bits(variant)
        is_protected = variant.startswith("V") and not variant.startswith("V0")
        reference_sub7 = bool(float(final_metrics["EER"]) < 0.070)
        allpairs_guardrail = bool(allpairs is not None and allpairs <= 0.09278)
        row = {
            "variant": variant,
            "final_EER": float(final_metrics["EER"]),
            "delta_vs_H1": float(final_metrics["EER"] - H1_FINAL_D4_EER),
            "delta_vs_G2_oracle": float(final_metrics["EER"] - EXPECTED_G2_FINAL_EER),
            "allpairs": allpairs,
            "allpairs_AUC": all_auc,
            "AUC": float(final_metrics["AUC"]),
            "threshold": float(final_metrics["threshold"]),
            **dist,
            "storage_bits_per_template": int(storage),
            "reference_sub7_pass": reference_sub7,
            "allpairs_guardrail_pass": allpairs_guardrail,
            "oracle_replay_pass": bool(variant == "V0_replay_float_oracle" and abs(float(final_metrics["EER"]) - EXPECTED_G2_FINAL_EER) <= 1e-6),
            "protected_variant_pass": bool(is_protected and reference_sub7 and allpairs_guardrail and storage > 0),
            "threshold_transfer_pass": bool(threshold_by_variant.get(variant, {}).get("threshold_transfer_pass", False)),
            "final_test_used_for_selection": False,
        }
        rows.append(row)
    write_csv(RESULTS_DIR / "systemb_eval_summary.csv", rows)
    write_json(RESULTS_DIR / "systemb_eval_summary.json", {"rows": rows, "final_test_used_for_selection": False})
    return {"rows": rows}

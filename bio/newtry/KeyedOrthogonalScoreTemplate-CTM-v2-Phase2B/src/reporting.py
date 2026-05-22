from __future__ import annotations

import json
from typing import Any

import pandas as pd

from . import REPORTS_DIR, RESULTS_DIR


NOTICE = "KOST Phase2B is diagnostic/frozen because previous final-reference results have been observed. Any formal deploy claim requires later frozen confirm or fresh held-out protocol."


def _md_table(df: pd.DataFrame, cols: list[str], limit: int | None = None) -> list[str]:
    if limit is not None:
        df = df.head(limit)
    rows = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, row in df.iterrows():
        vals = []
        for col in cols:
            val = row.get(col, "")
            if isinstance(val, float):
                vals.append(f"{val:.6g}")
            else:
                vals.append(str(val))
        rows.append("| " + " | ".join(vals) + " |")
    return rows


def write_report(*, selftest: dict[str, Any], decision: dict[str, Any]) -> None:
    registry_payload = json.loads((RESULTS_DIR / "frozen_phase2b_registry.json").read_text(encoding="utf-8"))
    registry = pd.DataFrame(registry_payload["candidates"])
    equiv = pd.read_csv(RESULTS_DIR / "correct_key_equivalence_summary.csv")
    unknown = pd.read_csv(RESULTS_DIR / "unknown_key_summary.csv")
    leakage = pd.read_csv(RESULTS_DIR / "leakage_summary.csv")
    stolen = pd.read_csv(RESULTS_DIR / "stolen_key_summary.csv")
    rev = pd.read_csv(RESULTS_DIR / "revocation_summary.csv")
    thresh = pd.read_csv(RESULTS_DIR / "threshold_summary.csv")
    drop = pd.read_csv(RESULTS_DIR / "dropout_ablation_summary.csv")
    lines: list[str] = [
        "# KOST-CTM Phase2B Key-Gated Storage Report",
        "",
        NOTICE,
        "",
        "## Frozen Registry",
        "",
    ]
    lines += _md_table(registry, ["candidate", "base", "wrapper", "dropout_rate", "q_bits", "frozen"])
    lines += [
        "",
        "## Key-Gated Storage Selftest",
        "",
        f"- correct unwrap MAE: `{selftest['correct_unwrap_MAE']}`",
        f"- wrong unwrap MAE: `{selftest['wrong_unwrap_MAE']}`",
        f"- direct stored-order NN: `{selftest['direct_stored_order_NN_top1']}`",
        f"- correct canonical NN: `{selftest['correct_canonical_NN_top1']}`",
        f"- selftest pass: `{selftest['key_gated_selftest_pass']}`",
        "",
        "## Correct-Key Equivalence",
        "",
    ]
    lines += _md_table(equiv, ["candidate", "v1_EER", "KG_EER", "EER_diff", "score_MAE", "allpairs_diff", "equivalence_pass"])
    lines += ["", "## Unknown-Key Evaluation", ""]
    lines += _md_table(unknown, ["candidate", "wrong_user_key", "wrong_version_key", "wrong_component_key", "no_key_stored_order", "strict_reject_FAR", "key_check_fail_rate", "unknown_key_pass"])
    lines += ["", "## Leakage Evaluation", ""]
    lines += _md_table(leakage, ["candidate", "v1_NN_top1", "KG_no_key_NN_top1", "KG_wrong_key_NN_top1", "soft_only_NN", "ternary_only_NN", "active_only_NN", "leakage_improved", "leakage_flag"])
    lines += ["", "## Stolen-Key / Revocation", ""]
    merged = stolen.merge(rev[["candidate", "revocation", "revocation_pass", "linkability_EER"]], on="candidate", how="left")
    lines += _md_table(merged, ["candidate", "stolen_key_EER", "stolen_key_sub7_pass", "revocation", "revocation_pass", "linkability_EER"])
    lines += ["", "## Threshold Transfer", ""]
    lines += _md_table(thresh, ["candidate", "dev_threshold", "final_optimal_threshold", "FAR_at_dev", "FRR_at_dev", "balanced_error", "threshold_transfer_pass"])
    lines += ["", "## Dropout Ablation", ""]
    lines += _md_table(drop, ["candidate", "dropout", "EER", "allpairs", "unknown", "leakage", "revocation", "status"])
    lines += [
        "",
        "## Decision",
        "",
        f"- key_gated_success: `{decision['key_gated_success']}`",
        f"- phase2b_partial_success: `{decision['phase2b_partial_success']}`",
        f"- phase2b_strong_success: `{decision['phase2b_strong_success']}`",
        f"- best_candidate: `{decision['best_candidate']}`",
        f"- remaining_blocker: `{decision['remaining_blocker']}`",
        f"- recommended_next_phase: {decision['recommended_next_phase']}",
    ]
    (REPORTS_DIR / "kost_phase2b_key_gated_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

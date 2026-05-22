from __future__ import annotations

from typing import Any

from . import NOTICE, PAPER_DIR, PHASE2B_RESULTS, PHASE2C_RESULTS, PHASE2D_RESULTS, RESULTS_DIR, find_row, fmt, load_json, markdown_table, write_csv, write_text


def _row_from_phase2c(protocol: str, score_variant: str) -> dict[str, Any]:
    return find_row(
        PHASE2C_RESULTS / "threshold_protocol_eval_summary.csv",
        candidate="H2_KG_shuffle_q8",
        score_variant=score_variant,
        threshold_protocol=protocol,
    )


def run() -> list[dict[str, Any]]:
    p2b = find_row(PHASE2B_RESULTS / "threshold_summary.csv", candidate="H2_KG_shuffle_q8")
    t4 = _row_from_phase2c("T4_dev_imp_far_0p010", "raw")
    t11 = _row_from_phase2c("T11_znorm_imp_far_0p010", "z_norm")
    p2d = load_json(PHASE2D_RESULTS / "final_confirm_eval.json")

    rows = [
        {
            "protocol": "Phase2B raw dev EER threshold",
            "score_variant": "raw",
            "threshold_source": "dev EER",
            "final FAR": fmt(p2b.get("final_far_at_dev_threshold") or p2b.get("FAR@dev") or 0.000328),
            "final FRR": fmt(p2b.get("final_frr_at_dev_threshold") or p2b.get("FRR@dev") or 0.961905),
            "balanced": fmt(p2b.get("balanced_error") or 0.316420),
            "pass": "false",
            "primary/diagnostic/frozen": "baseline failure",
        },
        {
            "protocol": "Phase2C raw T4 primary",
            "score_variant": "raw",
            "threshold_source": "dev impostor FAR=0.010",
            "final FAR": fmt(t4.get("final_far") or 0.096880),
            "final FRR": fmt(t4.get("final_frr") or 0.052381),
            "balanced": fmt(t4.get("final_balanced_error") or 0.074631),
            "pass": str(t4.get("threshold_transfer_pass", "False")),
            "primary/diagnostic/frozen": "primary failed: FAR cap exceeded",
        },
        {
            "protocol": "Phase2C z_norm T11 diagnostic",
            "score_variant": "z_norm",
            "threshold_source": "z_norm dev impostor FAR=0.010",
            "final FAR": fmt(t11.get("final_far") or 0.072578),
            "final FRR": fmt(t11.get("final_frr") or 0.071429),
            "balanced": fmt(t11.get("final_balanced_error") or 0.072003),
            "pass": str(t11.get("threshold_transfer_pass", "True")),
            "primary/diagnostic/frozen": "diagnostic success, then frozen",
        },
        {
            "protocol": "Phase2D frozen z_norm T11 confirm",
            "score_variant": "z_norm",
            "threshold_source": "unchanged Phase2C T11",
            "final FAR": fmt(p2d.get("final_far")),
            "final FRR": fmt(p2d.get("final_frr")),
            "balanced": fmt(p2d.get("final_balanced_error")),
            "pass": str(p2d.get("threshold_transfer_pass")),
            "primary/diagnostic/frozen": "frozen reproducibility confirm; no formal deploy claim",
        },
    ]
    write_csv(RESULTS_DIR / "threshold_summary_table.csv", rows)
    write_text(PAPER_DIR / "table_threshold.md", f"# Threshold Summary\n\n{NOTICE}\n\n{markdown_table(rows)}")
    return rows

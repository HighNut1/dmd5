from __future__ import annotations

import json
from typing import Any

import pandas as pd

from . import PRIMARY_PROTOCOL, REPORTS_DIR, RESULTS_DIR


NOTICE = "KOST Phase2C is diagnostic/frozen because previous final-reference results have been observed. Any formal deploy claim requires later frozen single-candidate confirm or fresh held-out protocol."


def _fmt(val: Any) -> str:
    if isinstance(val, float):
        return f"{val:.6g}"
    return str(val)


def _table(df: pd.DataFrame, cols: list[str], limit: int | None = None) -> list[str]:
    if limit is not None:
        df = df.head(limit)
    rows = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, row in df.iterrows():
        rows.append("| " + " | ".join(_fmt(row.get(col, "")) for col in cols) + " |")
    return rows


def write_report(decision: dict[str, Any]) -> None:
    replay = pd.read_csv(RESULTS_DIR / "score_replay_summary.csv")
    shift = pd.read_csv(RESULTS_DIR / "split_shift_audit.csv")
    protocols = json.loads((RESULTS_DIR / "pre_registered_threshold_protocols.json").read_text(encoding="utf-8"))
    imp = pd.read_csv(RESULTS_DIR / "impostor_tail_thresholds.csv")
    eval_df = pd.read_csv(RESULTS_DIR / "threshold_protocol_eval_summary.csv")
    sec = pd.read_csv(RESULTS_DIR / "security_recheck_summary.csv")
    cohort = json.loads((RESULTS_DIR / "cohort_normalization_manifest.json").read_text(encoding="utf-8"))
    quality = json.loads((RESULTS_DIR / "quality_norm_fit_report.json").read_text(encoding="utf-8"))
    primary = eval_df[eval_df["threshold_protocol"] == PRIMARY_PROTOCOL]
    passing = eval_df[eval_df["threshold_transfer_pass"].astype(bool)].sort_values(["final_balanced_error", "final_far_frr_gap"])
    lines = [
        "# KOST-CTM Phase2C Threshold Refinement Report",
        "",
        NOTICE,
        "",
        "## Score Replay",
        "",
    ]
    lines += _table(replay, ["candidate", "EER", "allpairs", "dev_threshold", "final_opt_threshold", "FAR_at_dev", "FRR_at_dev", "balanced", "replay_pass"])
    lines += ["", "## Split Shift", ""]
    compact_shift = pd.DataFrame(
        {
            "candidate": shift["candidate"],
            "dev_genuine_p95": shift["dev_genuine_p95"],
            "final_genuine_p95_ref": shift["final_genuine_ref_p95"],
            "dev_impostor_p1": shift["dev_impostor_p1"],
            "final_impostor_p1_ref": shift["final_impostor_ref_p1"],
            "threshold_gap": shift["threshold_gap"],
            "diagnosis": shift["diagnosis"],
        }
    )
    lines += _table(compact_shift, list(compact_shift.columns))
    lines += [
        "",
        "## Protocol Registry",
        "",
        f"- primary protocol: `{protocols['primary_protocol']}`",
        f"- diagnostic protocols: `{protocols['num_diagnostic_protocols']}`",
        "- registry before eval: `true`",
        "",
        "## Primary Protocol Reference",
        "",
    ]
    lines += _table(primary, ["candidate", "score_variant", "threshold_protocol", "threshold", "final_far", "final_frr", "final_balanced_error", "final_far_frr_gap", "threshold_transfer_pass", "primary_protocol"])
    lines += ["", "## Passing Diagnostic Protocols", ""]
    lines += _table(passing, ["candidate", "score_variant", "threshold_protocol", "threshold", "final_far", "final_frr", "final_balanced_error", "final_far_frr_gap", "threshold_transfer_pass"], limit=20) if len(passing) else ["No diagnostic protocol passed."]
    lines += ["", "## Impostor Tail Thresholds", ""]
    lines += _table(imp[imp["protocol"].isin(["T1_dev_imp_far_0p001", "T2_dev_imp_far_0p002", "T3_dev_imp_far_0p005", PRIMARY_PROTOCOL])], ["candidate", "protocol", "threshold", "target_far", "dev_far", "dev_frr", "cal_val_gap"])
    lines += [
        "",
        "## Normalization",
        "",
        f"- cohort norm source: `{cohort['cohort_source']}`; final fit used: `{cohort['final_test_used_for_normalization_fit']}`",
        f"- quality norm source: `{quality['fit_source']}`; effective parameters: `{quality['effective_number_of_parameters']}`; unstable: `{quality['quality_norm_unstable']}`",
        "",
        "## Security Recheck",
        "",
    ]
    lines += _table(sec[sec["threshold_protocol"].isin([PRIMARY_PROTOCOL, decision["best_protocol"]["threshold_protocol"]])], ["candidate", "score_variant", "threshold_protocol", "unknown_key_pass", "stolen_key_sub7_pass", "revocation_pass", "leakage_improved", "allpairs_guardrail_pass"])
    lines += [
        "",
        "## Decision",
        "",
        f"- phase2c_primary_success: `{decision['phase2c_primary_success']}`",
        f"- phase2c_diagnostic_success: `{decision['phase2c_diagnostic_success']}`",
        f"- best_protocol: `{decision['best_protocol']}`",
        f"- can_claim_deploy_ready_now: `{decision['can_claim_deploy_ready_now']}`",
        f"- recommended_next_phase: {decision['recommended_next_phase']}",
    ]
    (REPORTS_DIR / "kost_phase2c_threshold_refinement_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

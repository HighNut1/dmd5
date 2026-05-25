"""Select a Week3C development candidate without using DB1 final."""

from __future__ import annotations

from typing import Any

from . import ROOT, markdown_table, read_csv_dicts, write_json, write_text


def _as_float(row: dict[str, str], key: str) -> float:
    try:
        return float(row[key])
    except Exception:
        return float("inf")


def run() -> dict[str, Any]:
    dev_rows = read_csv_dicts(ROOT / "results/week3c_dev_eval_summary.csv")
    sec_rows = {r["candidate"]: r for r in read_csv_dicts(ROOT / "results/week3c_security_guardrail_summary.csv")}
    if not dev_rows:
        payload = {
            "dev_selected_candidate": None,
            "candidate_ready_to_freeze_for_DB2": False,
            "reason": "missing_dev_eval",
            "DB1_final_used_for_selection": False,
        }
        write_json(ROOT / "results/week3c_candidate_selection.json", payload)
        return payload
    c0 = next(r for r in dev_rows if r["candidate"] == "C0_original_KOST_KG_zNorm_T11")
    c0_bal = _as_float(c0, "dev_balanced_mean")
    c0_eer = _as_float(c0, "dev_eer_mean")
    c0_stability = _as_float(c0, "dev_threshold_stability")
    ranked = sorted(dev_rows, key=lambda r: (_as_float(r, "dev_balanced_mean"), _as_float(r, "dev_eer_mean")))
    best = ranked[0]
    best_bal = _as_float(best, "dev_balanced_mean")
    best_eer = _as_float(best, "dev_eer_mean")
    absolute_gain = c0_bal - best_bal
    relative_gain = absolute_gain / c0_bal if c0_bal > 0 else 0.0
    stability_not_worse = _as_float(best, "dev_threshold_stability") <= max(c0_stability * 1.25, c0_stability + 0.05)
    far_ok = _as_float(best, "dev_far_mean") <= 0.08
    frr_ok = _as_float(best, "dev_frr_mean") <= 0.25
    security_ok = sec_rows.get(best["candidate"], {}).get("security_guardrail_not_worse", "False") == "True"
    beats_c0 = (absolute_gain >= 0.05 or relative_gain >= 0.20) and best_eer < c0_eer
    ready = bool(beats_c0 and stability_not_worse and far_ok and frr_ok and security_ok)
    reason_parts = []
    if not beats_c0:
        reason_parts.append("best candidate did not beat C0 by the pre-registered dev margin")
    if not stability_not_worse:
        reason_parts.append("threshold stability was worse than C0")
    if not far_ok or not frr_ok:
        reason_parts.append("dev FAR/FRR guardrail not satisfied")
    if not security_ok:
        reason_parts.append("security guardrail not satisfied")
    if ready:
        reason_parts.append("candidate met all pre-registered dev selection checks")
    payload: dict[str, Any] = {
        "dev_selected_candidate": best["candidate"],
        "selection_basis": "DB1 calibration+validation symmetric development summary only",
        "DB1_final_used_for_selection": False,
        "DB2_used_for_selection": False,
        "C0_dev_balanced": c0_bal,
        "C0_dev_eer": c0_eer,
        "selected_dev_balanced": best_bal,
        "selected_dev_eer": best_eer,
        "absolute_balanced_gain_vs_C0": absolute_gain,
        "relative_balanced_gain_vs_C0": relative_gain,
        "candidate_ready_to_freeze_for_DB2": ready,
        "reason": "; ".join(reason_parts),
        "ranked_candidates": ranked,
    }
    write_json(ROOT / "results/week3c_candidate_selection.json", payload)
    rows = [
        [r["candidate"], r["dev_eer_mean"], r["dev_far_mean"], r["dev_frr_mean"], r["dev_balanced_mean"], r["candidate_stable"]]
        for r in ranked
    ]
    report = "# Week3C Candidate Selection\n\n"
    report += "Selection used only DB1 calibration/validation development results. DB1 final and DB2 were not used.\n\n"
    report += markdown_table(["candidate", "dev_eer", "dev_far", "dev_frr", "dev_balanced", "stable"], rows)
    report += f"\n\nSelected candidate: `{payload['dev_selected_candidate']}`\n\n"
    report += f"Ready to freeze for DB2: `{str(ready).lower()}`\n\nReason: {payload['reason']}\n"
    write_text(ROOT / "reports/week3c_candidate_selection.md", report)
    return payload

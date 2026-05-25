"""Audit RAB / region-aware branches."""

from __future__ import annotations

from typing import Any

from . import BIO_ROOT, ROOT, as_float, markdown_table, read_csv_dicts, read_json, write_json, write_text


def run() -> dict[str, Any]:
    base = BIO_ROOT / "RAB-CTM"
    summary = read_csv_dicts(base / "results/rab_all_summary.csv")
    decision = read_json(base / "results/rab_decision_report.json")
    v05 = read_json(BIO_ROOT / "RAB-CTM-v0_5-CalibratedFusion/results/rab_v0_5_decision_report.json")
    v06 = read_json(BIO_ROOT / "RAB-CTM-v0_6-StableRegionFusion/results/rab_v0_6_decision_report.json")
    align = read_json(BIO_ROOT / "RAB-Align-v1/results/rab_align_v1_decision_report.json")
    best_eer = decision.get("best_rab_eer")
    payload: dict[str, Any] = {
        "code_available": base.exists(),
        "has_checkpoint": (base / "checkpoints").exists(),
        "has_feature_token_outputs": (base / "cache").exists(),
        "has_reports": (base / "reports").exists(),
        "best_prior_result": best_eer,
        "best_version": decision.get("best_version"),
        "cv_mean": v06.get("nested_cv_mean_eer") or v05.get("best_cv_mean_eer"),
        "cv_std": v06.get("nested_cv_std_eer") or v05.get("best_cv_std_eer"),
        "high_variance_or_bootstrap_instability": bool((v06.get("nested_cv_std_eer") or 0) > 0.02 or align.get("best_alignment_cv_std", 0) > 0.02),
        "new_FA_gt_corrected_FA": bool((decision.get("new_FA_count") or 0) > (decision.get("corrected_FA_count") or 0)),
        "unknown_key_available": decision.get("unknown_key_eer") is not None,
        "revocation_available": decision.get("revocation") is not None,
        "KOST_integration_feasibility": "medium: region tokens can be wrapped per token, but storage/security cost and variance are high",
        "worth_continuing": "not as top path; useful as reference/failure history",
        "recommendation": "Do not revive RAB-KOST as primary Week5B path unless paired with new robust backbone/local descriptor.",
        "source_decisions": {"rab": decision, "v0_5": v05, "v0_6": v06, "align": align},
        "DB2_accessed": False,
    }
    write_json(ROOT / "results/rab_branch_audit.json", payload)
    rows = [[r.get("version"), r.get("fusion_type"), r.get("stolen_key_eer"), r.get("new_FA_count"), r.get("corrected_FA_count")] for r in summary]
    text = "# RAB Branch Audit\n\n"
    text += f"- Code available: `{payload['code_available']}`\n"
    text += f"- Best prior EER: `{best_eer}` via `{payload['best_version']}`\n"
    text += f"- CV mean/std: `{payload['cv_mean']}` / `{payload['cv_std']}`\n"
    text += f"- Stability issue: `{payload['high_variance_or_bootstrap_instability']}`\n"
    text += f"- New FA > corrected FA: `{payload['new_FA_gt_corrected_FA']}`\n\n"
    text += markdown_table(["version", "fusion", "eer", "new_FA", "corrected_FA"], rows)
    text += f"\n\nRecommendation: {payload['recommendation']}\n"
    write_text(ROOT / "reports/rab_branch_audit.md", text)
    return payload

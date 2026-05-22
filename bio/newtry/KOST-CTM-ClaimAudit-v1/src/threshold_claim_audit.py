from __future__ import annotations

from typing import Any

from . import FINAL_REPORTS, FINAL_RESULTS, PHASE2D_RESULTS, RESULTS_DIR, read_csv, write_csv, write_json


def run() -> dict[str, Any]:
    threshold_rows = read_csv(FINAL_RESULTS / "threshold_summary_table.csv")
    text = " ".join(str(row) for row in threshold_rows).lower()
    final_report = (FINAL_REPORTS / "kost_ctm_final_candidate_report.md").read_text(encoding="utf-8", errors="replace").lower()
    checks = {
        "raw_dev_eer_failed": "phase2b raw dev eer threshold" in text and "baseline failure" in text,
        "raw_t4_primary_failed_far_cap": "t4" in text and "far cap" in text,
        "znorm_t11_diagnostic_passed": "z_norm t11" in text and "diagnostic success" in text,
        "phase2d_frozen_confirm": "phase2d frozen" in text and "no formal deploy claim" in text,
        "fresh_validation_caveat": "fresh validation" in final_report,
    }
    rows = [{"check": key, "pass": value} for key, value in checks.items()]
    phase2d = (PHASE2D_RESULTS / "phase2d_decision.json").read_text(encoding="utf-8").lower()
    payload = {
        "checks": checks,
        "phase2d_diagnostic_only_caveat_present": "confirmatory/diagnostic only" in phase2d or "formal deploy claim" in phase2d,
        "pass": all(checks.values()),
    }
    write_csv(RESULTS_DIR / "threshold_claim_audit.csv", rows)
    write_json(RESULTS_DIR / "threshold_claim_audit.json", payload)
    return payload

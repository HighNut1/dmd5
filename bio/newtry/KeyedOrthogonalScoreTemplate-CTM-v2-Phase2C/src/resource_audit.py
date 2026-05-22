from __future__ import annotations

from typing import Any

from . import CANDIDATES, PAIR_ROOT, PHASE2A_RESULTS, PHASE2B_RESULTS, RESULTS_DIR, file_record, write_json


def run_resource_audit() -> dict[str, Any]:
    paths = {
        "phase2b_registry": PHASE2B_RESULTS / "frozen_phase2b_registry.json",
        "phase2b_equivalence": PHASE2B_RESULTS / "correct_key_equivalence_summary.csv",
        "phase2b_unknown": PHASE2B_RESULTS / "unknown_key_summary.csv",
        "phase2b_leakage": PHASE2B_RESULTS / "leakage_summary.csv",
        "phase2b_stolen": PHASE2B_RESULTS / "stolen_key_summary.csv",
        "phase2b_revocation": PHASE2B_RESULTS / "revocation_summary.csv",
        "phase2b_threshold": PHASE2B_RESULTS / "threshold_summary.csv",
        "phase2a_attribution": PHASE2A_RESULTS / "security_failure_attribution.json",
        "pairs_calibration": PAIR_ROOT / "pairs_calibration.csv",
        "pairs_validation": PAIR_ROOT / "pairs_validation.csv",
        "pairs_final_test": PAIR_ROOT / "pairs_final_test.csv",
    }
    records = {name: file_record(path) for name, path in paths.items()}
    for candidate in CANDIDATES:
        for split in ("calibration", "validation", "final_test", "final_allpairs"):
            records[f"{candidate}_scores_{split}"] = file_record(PHASE2B_RESULTS / candidate / f"scores_{split}.csv")
    missing = [name for name, rec in records.items() if rec["critical"] and not rec["found"]]
    payload = {
        "scheme": "KOST-CTM-v2-Phase2C",
        "records": records,
        "all_critical_found": not missing,
        "missing_critical": missing,
        "final_test_used_for_selection": False,
    }
    write_json(RESULTS_DIR / "input_resource_audit.json", payload)
    return payload

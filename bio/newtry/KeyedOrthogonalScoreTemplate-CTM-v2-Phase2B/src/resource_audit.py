from __future__ import annotations

from typing import Any

from . import (
    BASE_CANDIDATES,
    KOST_V1_RESULTS,
    KOST_V1_TEMPLATES,
    PAIR_ROOT,
    PHASE2A_RESULTS,
    RESULTS_DIR,
    file_record,
    write_json,
)


def run_resource_audit() -> dict[str, Any]:
    records: dict[str, Any] = {}
    paths = {
        "kost_v1_eval": KOST_V1_RESULTS / "kost_eval_summary.csv",
        "kost_v1_unknown": KOST_V1_RESULTS / "security_unknown_key_summary.csv",
        "kost_v1_stolen": KOST_V1_RESULTS / "security_stolen_key_summary.csv",
        "kost_v1_revocation": KOST_V1_RESULTS / "security_revocation_summary.csv",
        "kost_v1_leakage": KOST_V1_RESULTS / "leakage_summary.csv",
        "kost_v1_threshold": KOST_V1_RESULTS / "threshold_transfer_summary.csv",
        "phase2a_attribution": PHASE2A_RESULTS / "security_failure_attribution.json",
        "phase2a_unknown": PHASE2A_RESULTS / "unknown_key_mode_summary.csv",
        "phase2a_leakage": PHASE2A_RESULTS / "leakage_component_summary.csv",
        "phase2a_threshold": PHASE2A_RESULTS / "threshold_shift_summary.csv",
        "pairs_calibration": PAIR_ROOT / "pairs_calibration.csv",
        "pairs_validation": PAIR_ROOT / "pairs_validation.csv",
        "pairs_final_test": PAIR_ROOT / "pairs_final_test.csv",
    }
    for name, path in paths.items():
        records[name] = file_record(path)
    for short, cand in BASE_CANDIDATES.items():
        records[f"{short}_v1_template_dir"] = file_record(KOST_V1_TEMPLATES / cand)
        records[f"{short}_v1_train_templates"] = file_record(KOST_V1_TEMPLATES / cand / "train_templates.jsonl")
        records[f"{short}_v1_test_templates"] = file_record(KOST_V1_TEMPLATES / cand / "test_templates.jsonl")
        for split in ("calibration", "validation", "final_test", "final_allpairs"):
            records[f"{short}_scores_{split}"] = file_record(KOST_V1_RESULTS / cand / f"scores_{split}.csv")
    missing = [name for name, rec in records.items() if rec["critical"] and not rec["found"]]
    payload = {
        "scheme": "KOST-CTM-v2-Phase2B",
        "records": records,
        "all_critical_found": not missing,
        "missing_critical": missing,
        "final_test_used_for_selection": False,
    }
    write_json(RESULTS_DIR / "input_resource_audit.json", payload)
    return payload

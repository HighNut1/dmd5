from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from . import BIO_ROOT, CANDIDATES, KOST_V1_RESULTS, KOST_V1_TEMPLATES, RESULTS_DIR, write_json


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str | None:
    if not path.exists() or not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def record(path: Path) -> dict[str, Any]:
    out = {"found": path.exists() and path.is_file(), "path": str(path), "sha256": None, "read_only": True, "final_test_used_for_selection": False}
    if out["found"]:
        out["size"] = int(path.stat().st_size)
        out["sha256"] = sha256_file(path)
    return out


def run_resource_audit() -> dict[str, Any]:
    paths: dict[str, dict[str, Path]] = {
        "kost_v1_summaries": {
            "kost_eval": KOST_V1_RESULTS / "kost_eval_summary.csv",
            "threshold": KOST_V1_RESULTS / "threshold_transfer_summary.csv",
            "unknown": KOST_V1_RESULTS / "security_unknown_key_summary.csv",
            "stolen": KOST_V1_RESULTS / "security_stolen_key_summary.csv",
            "revocation": KOST_V1_RESULTS / "security_revocation_summary.csv",
            "unlinkability": KOST_V1_RESULTS / "unlinkability_summary.csv",
            "leakage": KOST_V1_RESULTS / "leakage_summary.csv",
        },
        "g2_component_cache": {
            "calibration": BIO_ROOT / "newtry/KeyedOrthogonalScoreTemplate-CTM-v1/cache/g2_components_calibration.csv",
            "validation": BIO_ROOT / "newtry/KeyedOrthogonalScoreTemplate-CTM-v1/cache/g2_components_validation.csv",
            "final_test": BIO_ROOT / "newtry/KeyedOrthogonalScoreTemplate-CTM-v1/cache/g2_components_final_test.csv",
            "final_allpairs": BIO_ROOT / "newtry/KeyedOrthogonalScoreTemplate-CTM-v1/cache/g2_components_final_allpairs.csv",
        },
        "pair_tables": {
            "calibration": BIO_ROOT / "ConfidenceWeighted-CTM-Calibrated-v1/cache/pairs_calibration.csv",
            "validation": BIO_ROOT / "ConfidenceWeighted-CTM-Calibrated-v1/cache/pairs_validation.csv",
            "final_test": BIO_ROOT / "ConfidenceWeighted-CTM-Calibrated-v1/cache/pairs_final_test.csv",
        },
        "selected_dims_key_files": {
            "final_d4_config": BIO_ROOT / "CTM-chaotic/Final-D4-Freeze/final_d4_config.json",
            "profile_cache": BIO_ROOT / "CTM-chaotic/Deploy-Refine/cache/profile_cache.pkl",
            "nobinarization_config": BIO_ROOT / "NoBinarization-Diagnostic-v1/configs/no_binarization_default.json",
            "distance_metrics": BIO_ROOT / "NoBinarization-Diagnostic-v1/src/distance_metrics.py",
            "user_keys_768": BIO_ROOT / "results/ctm_eval/user_keys_768.json",
        },
    }
    for cand in CANDIDATES:
        paths[f"kost_v1_{cand}"] = {
            "template_manifest": KOST_V1_TEMPLATES / cand / "template_manifest.json",
            "scores_calibration": KOST_V1_RESULTS / cand / "scores_calibration.csv",
            "scores_validation": KOST_V1_RESULTS / cand / "scores_validation.csv",
            "scores_final_test": KOST_V1_RESULTS / cand / "scores_final_test.csv",
            "scores_final_allpairs": KOST_V1_RESULTS / cand / "scores_final_allpairs.csv",
            "unknown_eval": KOST_V1_RESULTS / cand / "unknown_key_eval.json",
            "stolen_eval": KOST_V1_RESULTS / cand / "stolen_key_eval.json",
            "revocation_eval": KOST_V1_RESULTS / cand / "revocation_eval.json",
            "leakage_eval": KOST_V1_RESULTS / cand / "leakage_audit.json",
        }
    groups = {group: {key: record(path) for key, path in items.items()} for group, items in paths.items()}
    critical = [item for group in groups.values() for item in group.values()]
    missing = [item["path"] for item in critical if not item["found"]]
    payload = {"groups": groups, "all_critical_found": not missing, "missing_critical": missing, "read_only": True, "final_test_used_for_selection": False}
    write_json(RESULTS_DIR / "input_resource_audit.json", payload)
    return payload

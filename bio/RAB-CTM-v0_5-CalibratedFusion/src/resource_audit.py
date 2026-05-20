from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from .load_rab_outputs import REQUIRED_RAB_FILES
from .reporting import BIO_ROOT, BASELINE_EER, BASELINE_REVOCATION, BASELINE_UNKNOWN, OLD_RAB_ROOT, ROOT, read_json, write_json


def sha256(path: Path) -> str | None:
    if not path.exists() or not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def file_item(path: Path) -> dict[str, Any]:
    return {"path": str(path), "found": path.exists(), "sha256": sha256(path) if path.is_file() else None}


def run_resource_audit(config: dict[str, Any]) -> dict[str, Any]:
    old_results = OLD_RAB_ROOT / "results"
    found_files: list[str] = []
    missing_files: list[str] = []
    for name in REQUIRED_RAB_FILES:
        path = old_results / name
        (found_files if path.exists() else missing_files).append(str(path))
    pair_score_candidates = [
        old_results / "pair_level_scores.csv",
        OLD_RAB_ROOT / "cache" / "pair_level_scores.csv",
    ]
    pair_score_table_available = any(path.exists() for path in pair_score_candidates)
    final_mask = BIO_ROOT / "Quality-Aware-MultiMask-CTM" / "v1" / "masks" / "B0_FinalD4_single.json"
    final_results = BIO_ROOT / "CTM-chaotic" / "Final-D4-Freeze" / "final_d4_results.json"
    train_embedding = Path(config["train_embeddings"])
    test_embedding = Path(config["test_embeddings"])
    security_files = [
        old_results / "rab_v3_unknown_key_eval.csv",
        old_results / "rab_v3_revocation_eval.csv",
    ]
    audit = {
        "found_files": found_files,
        "missing_files": missing_files,
        "fallback_used": not pair_score_table_available,
        "pair_score_table_available": pair_score_table_available,
        "pair_score_table_rebuilt": not pair_score_table_available,
        "final_d4_available": final_mask.exists() and final_results.exists(),
        "security_eval_available": all(path.exists() for path in security_files),
        "evaluation_valid": len(missing_files) == 0 and test_embedding.exists() and final_mask.exists(),
        "baseline": {
            "eer": BASELINE_EER,
            "unknown_key_eer": BASELINE_UNKNOWN,
            "revocation": BASELINE_REVOCATION,
        },
        "old_rab_results_dir": file_item(old_results),
        "final_d4": {
            "mask": file_item(final_mask),
            "results": file_item(final_results),
            "baseline_values": read_json(final_results, default={}),
            "pair_scores": {"found": False, "path": "", "fallback": "pair scores rebuilt from embeddings and selected bits"},
            "fa_fr_pair_list": {"found": False, "path": "", "fallback": "FA/FR lists derived from rebuilt pair_level_scores.csv"},
        },
        "embeddings": {
            "train": file_item(train_embedding),
            "test": file_item(test_embedding),
        },
        "protocol_expected_counts": {"num_genuine": 210, "num_impostor": 6090},
        "write_root": str(ROOT),
    }
    write_json(ROOT / "results" / "input_resource_audit.json", audit)
    return audit


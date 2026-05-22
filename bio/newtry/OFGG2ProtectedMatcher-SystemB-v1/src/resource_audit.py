from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from . import BIO_ROOT, RESULTS_DIR, write_json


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
    path = Path(path)
    out = {
        "found": bool(path.exists() and path.is_file()),
        "path": str(path),
        "size": None,
        "sha256": None,
        "read_only": True,
        "final_test_used_for_selection": False,
    }
    if out["found"]:
        out["size"] = int(path.stat().st_size)
        out["sha256"] = sha256_file(path)
    return out


def run_resource_audit() -> dict[str, Any]:
    paths = {
        "g2_teacher": {
            "script": BIO_ROOT / "newtry/OFGG2ScoreFusionCalibrated-v1/run_ofg_g2_score_fusion_calibrated_v1.py",
            "grid": BIO_ROOT / "newtry/OFGG2ScoreFusionCalibrated-v1/results/calibrated_fusion_grid.csv",
            "selected_config": BIO_ROOT / "newtry/OFGG2ScoreFusionCalibrated-v1/results/selected_frozen_config.json",
            "final_eval": BIO_ROOT / "newtry/OFGG2ScoreFusionCalibrated-v1/results/final_test_eval.csv",
            "g2_train_embeddings": BIO_ROOT / "OFG-HashNet-v1/embeddings/G2_OFG_multichannel/epoch001/train_embeddings.npz",
            "g2_test_embeddings": BIO_ROOT / "OFG-HashNet-v1/embeddings/G2_OFG_multichannel/epoch001/test_embeddings.npz",
        },
        "pair_tables": {
            "calibration": BIO_ROOT / "ConfidenceWeighted-CTM-Calibrated-v1/cache/pairs_calibration.csv",
            "validation": BIO_ROOT / "ConfidenceWeighted-CTM-Calibrated-v1/cache/pairs_validation.csv",
            "final_test": BIO_ROOT / "ConfidenceWeighted-CTM-Calibrated-v1/cache/pairs_final_test.csv",
        },
        "h1_embeddings": {
            "train": BIO_ROOT / "newtry/OFGScoreDataHubDistill-v1/embeddings/H1_datahub_score_soft_step6/train_embeddings.npz",
            "test": BIO_ROOT / "newtry/OFGScoreDataHubDistill-v1/embeddings/H1_datahub_score_soft_step6/test_embeddings.npz",
        },
        "d4_ctm": {
            "final_d4_config": BIO_ROOT / "CTM-chaotic/Final-D4-Freeze/final_d4_config.json",
            "profile_cache": BIO_ROOT / "CTM-chaotic/Deploy-Refine/cache/profile_cache.pkl",
            "nobinarization_config": BIO_ROOT / "NoBinarization-Diagnostic-v1/configs/no_binarization_default.json",
        },
        "user_key_files": {
            "user_keys_768": BIO_ROOT / "results/ctm_eval/user_keys_768.json",
            "user_keys_128": BIO_ROOT / "results/ctm_eval_more/user_keys_128.json",
            "user_keys_256": BIO_ROOT / "results/ctm_eval_more/user_keys_256.json",
            "user_keys_512": BIO_ROOT / "results/ctm_eval_more/user_keys_512.json",
            "user_keys_768_more": BIO_ROOT / "results/ctm_eval_more/user_keys_768.json",
            "user_keys_1024": BIO_ROOT / "results/ctm_eval_more/user_keys_1024.json",
        },
        "common_security": {
            "common_evaluator": BIO_ROOT / "newtry/common/evaluate_embeddings.py",
            "d4_eval_adapter": BIO_ROOT / "RawBinary-Backbone-TailImprove/stageA/d4_eval_adapter.py",
            "unknown_key_eval": BIO_ROOT / "models/EA_CTM/eval_ctm_unknown_key.py",
            "stolen_key_eval": BIO_ROOT / "models/EA_CTM/eval_ctm_stolen_key.py",
        },
        "threshold_transfer": {
            "report": BIO_ROOT / "newtry/ThresholdTransfer-v1/results/threshold_transfer_report.json",
            "frozen_eval": BIO_ROOT / "newtry/ThresholdTransfer-v1/results/final_frozen_threshold_eval.csv",
            "threshold_candidates": BIO_ROOT / "newtry/ThresholdTransfer-v1/results/threshold_candidates.csv",
        },
        "replay_fallback": {
            "v2_teacher_calibration": BIO_ROOT / "newtry/OFGG2FusionThresholdDistill-v2/cache/teacher_scores_calibration.csv",
            "v2_teacher_validation": BIO_ROOT / "newtry/OFGG2FusionThresholdDistill-v2/cache/teacher_scores_validation.csv",
            "v2_teacher_final_test": BIO_ROOT / "newtry/OFGG2FusionThresholdDistill-v2/cache/teacher_scores_final_test.csv",
            "v2_teacher_final_allpairs": BIO_ROOT / "newtry/OFGG2FusionThresholdDistill-v2/cache/teacher_scores_final_allpairs.csv",
        },
    }
    groups = {group: {key: record(path) for key, path in items.items()} for group, items in paths.items()}
    critical = [
        groups["g2_teacher"]["script"],
        groups["g2_teacher"]["grid"],
        groups["g2_teacher"]["selected_config"],
        groups["g2_teacher"]["final_eval"],
        groups["g2_teacher"]["g2_train_embeddings"],
        groups["g2_teacher"]["g2_test_embeddings"],
        groups["pair_tables"]["calibration"],
        groups["pair_tables"]["validation"],
        groups["pair_tables"]["final_test"],
        groups["d4_ctm"]["final_d4_config"],
        groups["d4_ctm"]["profile_cache"],
        groups["common_security"]["common_evaluator"],
        groups["threshold_transfer"]["report"],
        groups["threshold_transfer"]["frozen_eval"],
    ]
    missing = [item["path"] for item in critical if not item["found"]]
    payload = {
        "groups": groups,
        "all_critical_found": not missing,
        "missing_critical": missing,
        "read_only": True,
        "final_test_used_for_selection": False,
    }
    write_json(RESULTS_DIR / "input_resource_audit.json", payload)
    return payload

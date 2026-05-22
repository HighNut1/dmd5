from __future__ import annotations

import csv
import shutil
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import auc, roc_curve

from . import BIO_ROOT, CACHE_DIR, EXPECTED_G2_ALLPAIRS_EER, EXPECTED_G2_FINAL_EER, RESULTS_DIR, write_json


FORMULA = "0.05*g2_soft_b10_sel+0.95*g2_ternary_t02_sel"
SOURCE_CACHE = BIO_ROOT / "newtry/OFGG2FusionThresholdDistill-v2/cache"
SPLITS = ("calibration", "validation", "final_test", "final_allpairs")


def roc_metrics(scores: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    scores = np.asarray(scores, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.int8)
    if scores.size == 0 or np.unique(labels).size < 2:
        return {
            "EER": None,
            "AUC": None,
            "threshold": None,
            "FAR_at_EER": None,
            "FRR_at_EER": None,
        }
    y_score = -scores
    fpr, tpr, thresholds = roc_curve(labels, y_score)
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fpr - fnr)))
    return {
        "EER": float(fpr[idx]),
        "AUC": float(auc(fpr, tpr)),
        "threshold": float(-thresholds[idx]),
        "FAR_at_EER": float(fpr[idx]),
        "FRR_at_EER": float(fnr[idx]),
    }


def read_score_table(path: Path, score_col: str = "fusion_score") -> tuple[np.ndarray, np.ndarray]:
    scores: list[float] = []
    labels: list[int] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            scores.append(float(row[score_col]))
            labels.append(int(row["label"]))
    return np.asarray(scores, dtype=np.float32), np.asarray(labels, dtype=np.int8)


def copy_replay_cache(force: bool = False) -> dict[str, Any]:
    fallback_log: list[dict[str, Any]] = []
    for split in SPLITS:
        src = SOURCE_CACHE / f"teacher_scores_{split}.csv"
        dst = CACHE_DIR / f"g2_scores_{split}.csv"
        if not src.exists():
            fallback_log.append({"split": split, "source": str(src), "status": "missing"})
            continue
        if force or not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
            fallback_log.append({"split": split, "source": str(src), "dest": str(dst), "status": "copied_from_v2_read_only_cache"})
        else:
            fallback_log.append({"split": split, "source": str(src), "dest": str(dst), "status": "kept_existing"})
    return {"fallback_log": fallback_log}


def run_g2_score_replay(force_rebuild: bool = False) -> dict[str, Any]:
    copy_info = copy_replay_cache(force=force_rebuild)
    split_metrics: dict[str, Any] = {}
    for split in SPLITS:
        path = CACHE_DIR / f"g2_scores_{split}.csv"
        if not path.exists():
            continue
        scores, labels = read_score_table(path)
        split_metrics[split] = {
            **roc_metrics(scores, labels),
            "num_pairs": int(scores.size),
            "num_genuine": int(np.sum(labels == 1)),
            "num_impostor": int(np.sum(labels == 0)),
            "path": str(path),
        }
    final_actual = split_metrics.get("final_test", {}).get("EER")
    all_actual = split_metrics.get("final_allpairs", {}).get("EER")
    final_diff = abs(float(final_actual) - EXPECTED_G2_FINAL_EER) if final_actual is not None else None
    all_diff = abs(float(all_actual) - EXPECTED_G2_ALLPAIRS_EER) if all_actual is not None else None
    payload = {
        "formula": FORMULA,
        "alpha_soft": 0.05,
        "alpha_ternary": 0.95,
        "weight_search_run": False,
        "source": "copied from OFGG2FusionThresholdDistill-v2 read-only teacher cache; original G2 script remains unmodified",
        "splits": split_metrics,
        "final_eer_expected": EXPECTED_G2_FINAL_EER,
        "final_eer_actual": final_actual,
        "final_eer_diff": final_diff,
        "allpairs_eer_expected": EXPECTED_G2_ALLPAIRS_EER,
        "allpairs_eer_actual": all_actual,
        "allpairs_eer_diff": all_diff,
        "g2_replay_pass": bool(
            final_diff is not None
            and final_diff <= 1e-6
            and (all_diff is None or all_diff <= 1e-6)
        ),
        "final_test_used_for_selection": False,
        **copy_info,
    }
    write_json(RESULTS_DIR / "g2_score_replay_report.json", payload)
    return payload

"""Full-1024 hard-binary evaluation for R0 replay."""

from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from sklearn.metrics import auc, roc_curve


def load_npz(npz_path: Path) -> Dict[str, np.ndarray]:
    with np.load(npz_path, allow_pickle=False) as data:
        return {key: np.asarray(data[key]) for key in data.files}


def roc_metrics(genuine: np.ndarray, impostor: np.ndarray) -> Dict[str, Any]:
    genuine = np.asarray(genuine, dtype=np.float32)
    impostor = np.asarray(impostor, dtype=np.float32)
    if genuine.size == 0 or impostor.size == 0:
        return {"EER": None, "AUC": None, "threshold": None}
    y_true = np.concatenate([np.ones(genuine.size, dtype=np.int32), np.zeros(impostor.size, dtype=np.int32)])
    y_score = -np.concatenate([genuine, impostor]).astype(np.float32)
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fpr - fnr)))
    return {
        "EER": float(fpr[idx]),
        "AUC": float(auc(fpr, tpr)),
        "threshold": float(-thresholds[idx]),
    }


def summarize(values: np.ndarray) -> Dict[str, Any]:
    values = np.asarray(values, dtype=np.float32)
    if values.size == 0:
        return {"mean": None, "p5": None, "p10": None, "p90": None, "p95": None, "num": 0}
    return {
        "mean": float(np.mean(values)),
        "p5": float(np.percentile(values, 5)),
        "p10": float(np.percentile(values, 10)),
        "p90": float(np.percentile(values, 90)),
        "p95": float(np.percentile(values, 95)),
        "num": int(values.size),
    }


def protocol_distances(bits: np.ndarray, user_ids: np.ndarray, impression_ids: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    by_user: Dict[str, List[int]] = defaultdict(list)
    for idx, user in enumerate(user_ids):
        by_user[str(user)].append(idx)
    for user, indices in list(by_user.items()):
        by_user[user] = sorted(indices, key=lambda i: (int(impression_ids[i]), i))

    genuine: List[float] = []
    impostor: List[float] = []
    for target_user, indices in by_user.items():
        if len(indices) < 2:
            continue
        enroll = indices[0]
        for probe in indices[1:]:
            genuine.append(float(np.mean(bits[enroll] != bits[probe])))
        for attacker_user, attacker_indices in by_user.items():
            if attacker_user == target_user:
                continue
            for probe in attacker_indices[1:]:
                impostor.append(float(np.mean(bits[enroll] != bits[probe])))
    return np.asarray(genuine, dtype=np.float32), np.asarray(impostor, dtype=np.float32)


def allpair_distances(bits: np.ndarray, user_ids: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    genuine: List[float] = []
    impostor: List[float] = []
    for i in range(bits.shape[0]):
        for j in range(i + 1, bits.shape[0]):
            dist = float(np.mean(bits[i] != bits[j]))
            if str(user_ids[i]) == str(user_ids[j]):
                genuine.append(dist)
            else:
                impostor.append(dist)
    return np.asarray(genuine, dtype=np.float32), np.asarray(impostor, dtype=np.float32)


def evaluate_full1024(
    embeddings_npz: Path,
    checkpoint: str,
    output_csv: Path,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    unavailable: List[Dict[str, Any]] = []
    data = load_npz(embeddings_npz)
    embeddings = data["embeddings"].astype(np.float32, copy=False)
    user_ids = data["user_ids"].astype(str)
    impression_ids = data["impression_ids"].astype(np.int64)
    bits = embeddings >= 0.0

    genuine, impostor = protocol_distances(bits, user_ids, impression_ids)
    all_genuine, all_impostor = allpair_distances(bits, user_ids)
    roc = roc_metrics(genuine, impostor)
    all_roc = roc_metrics(all_genuine, all_impostor)
    gen_summary = summarize(genuine)
    imp_summary = summarize(impostor)
    all_gen_summary = summarize(all_genuine)
    all_imp_summary = summarize(all_impostor)

    overlap_proxy = None
    if all_gen_summary["p95"] is not None and all_imp_summary["p5"] is not None:
        overlap_proxy = float(all_gen_summary["p95"] - all_imp_summary["p5"])
    else:
        unavailable.append({"metric": "overlap_proxy", "value": None, "reason": "all-pair percentiles unavailable"})

    row = {
        "source": str(embeddings_npz),
        "checkpoint": checkpoint,
        "genuine_mean": gen_summary["mean"],
        "impostor_mean": imp_summary["mean"],
        "gap": None if gen_summary["mean"] is None or imp_summary["mean"] is None else float(imp_summary["mean"] - gen_summary["mean"]),
        "EER": roc["EER"],
        "AUC": roc["AUC"],
        "threshold": roc["threshold"],
        "genuine_p90": gen_summary["p90"],
        "genuine_p95": gen_summary["p95"],
        "impostor_p5": imp_summary["p5"],
        "impostor_p10": imp_summary["p10"],
        "num_genuine": gen_summary["num"],
        "num_impostor": imp_summary["num"],
        "allpairs_eer": all_roc["EER"],
        "allpairs_auc": all_roc["AUC"],
        "allpairs_genuine_p95": all_gen_summary["p95"],
        "allpairs_impostor_p5": all_imp_summary["p5"],
        "overlap_proxy": overlap_proxy,
    }
    write_single_row_csv(output_csv, row)
    return row, unavailable


def write_single_row_csv(path: Path, row: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
        writer.writeheader()
        writer.writerow({key: _csv_value(value) for key, value in row.items()})


def _csv_value(value: Any) -> Any:
    if value is None:
        return "null"
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return "null"
    return value

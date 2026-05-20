from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import auc, roc_curve


def append_csv(path: Path, row: dict[str, Any], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        writer.writerow({key: _csv_value(row.get(key)) for key in fieldnames})


def _csv_value(value: Any) -> Any:
    if value is None:
        return "null"
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return "null"
    return value


def load_npz(npz_path: Path) -> dict[str, np.ndarray]:
    with np.load(npz_path, allow_pickle=False) as data:
        return {key: np.asarray(data[key]) for key in data.files}


def roc_metrics(genuine: np.ndarray, impostor: np.ndarray) -> dict[str, Any]:
    genuine = np.asarray(genuine, dtype=np.float32)
    impostor = np.asarray(impostor, dtype=np.float32)
    if genuine.size == 0 or impostor.size == 0:
        return {"EER": None, "AUC": None, "threshold": None}
    y_true = np.concatenate([np.ones(genuine.size, dtype=np.int32), np.zeros(impostor.size, dtype=np.int32)])
    y_score = -np.concatenate([genuine, impostor]).astype(np.float32)
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fpr - fnr)))
    return {"EER": float(fpr[idx]), "AUC": float(auc(fpr, tpr)), "threshold": float(-thresholds[idx])}


def summarize(values: np.ndarray) -> dict[str, Any]:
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


def protocol_distances(bits: np.ndarray, user_ids: np.ndarray, impression_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    by_user: dict[str, list[int]] = defaultdict(list)
    for idx, user in enumerate(user_ids):
        by_user[str(user)].append(idx)
    for user, indices in list(by_user.items()):
        by_user[user] = sorted(indices, key=lambda i: (int(impression_ids[i]), i))
    genuine: list[float] = []
    impostor: list[float] = []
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


def allpair_distances(bits: np.ndarray, user_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    genuine: list[float] = []
    impostor: list[float] = []
    for i in range(bits.shape[0]):
        for j in range(i + 1, bits.shape[0]):
            dist = float(np.mean(bits[i] != bits[j]))
            if str(user_ids[i]) == str(user_ids[j]):
                genuine.append(dist)
            else:
                impostor.append(dist)
    return np.asarray(genuine, dtype=np.float32), np.asarray(impostor, dtype=np.float32)


def evaluate_full1024(group: str, checkpoint_tag: str, test_embeddings_npz: Path, config: dict[str, Any]) -> dict[str, Any]:
    data = load_npz(test_embeddings_npz)
    embeddings = data["prebinary_z"].astype(np.float32, copy=False)
    user_ids = data["user_ids"].astype(str)
    impression_ids = data["impression_ids"].astype(np.int64)
    bits = embeddings >= 0.0
    genuine, impostor = protocol_distances(bits, user_ids, impression_ids)
    all_genuine, all_impostor = allpair_distances(bits, user_ids)
    roc = roc_metrics(genuine, impostor)
    all_roc = roc_metrics(all_genuine, all_impostor)
    gen = summarize(genuine)
    imp = summarize(impostor)
    all_gen = summarize(all_genuine)
    all_imp = summarize(all_impostor)
    overlap_proxy = None
    if all_gen["p95"] is not None and all_imp["p5"] is not None:
        overlap_proxy = float(all_gen["p95"] - all_imp["p5"])
    row = {
        "group": group,
        "checkpoint_tag": checkpoint_tag,
        "source": str(test_embeddings_npz),
        "genuine_mean": gen["mean"],
        "impostor_mean": imp["mean"],
        "gap": None if gen["mean"] is None or imp["mean"] is None else float(imp["mean"] - gen["mean"]),
        "EER": roc["EER"],
        "AUC": roc["AUC"],
        "threshold": roc["threshold"],
        "genuine_p90": gen["p90"],
        "genuine_p95": gen["p95"],
        "impostor_p5": imp["p5"],
        "impostor_p10": imp["p10"],
        "num_genuine": gen["num"],
        "num_impostor": imp["num"],
        "allpairs_eer": all_roc["EER"],
        "allpairs_auc": all_roc["AUC"],
        "allpairs_genuine_p95": all_gen["p95"],
        "allpairs_impostor_p5": all_imp["p5"],
        "overlap_proxy": overlap_proxy,
    }
    append_csv(
        Path(config["experiment_root"]) / "results" / "full1024_eval.csv",
        row,
        ["group", "checkpoint_tag", "source", "genuine_mean", "impostor_mean", "gap", "EER", "AUC", "threshold", "genuine_p90", "genuine_p95", "impostor_p5", "impostor_p10", "num_genuine", "num_impostor", "allpairs_eer", "allpairs_auc", "allpairs_genuine_p95", "allpairs_impostor_p5", "overlap_proxy"],
    )
    return row


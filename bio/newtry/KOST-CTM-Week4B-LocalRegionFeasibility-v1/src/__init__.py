"""Shared helpers for Week4B local-region feasibility audit."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BIO_ROOT = ROOT.parents[1]
WEEK2 = BIO_ROOT / "newtry/KOST-CTM-Week2FreshValidation-v1"
WEEK2F = BIO_ROOT / "newtry/KOST-CTM-Week2F-FreshFailureAttribution-v1"
WEEK3B = BIO_ROOT / "newtry/KOST-CTM-Week3B-BaselineRepair-DevProtocol-v1"
WEEK3C = BIO_ROOT / "newtry/KOST-CTM-Week3C-DomainRobustDev-v1"
WEEK4A = BIO_ROOT / "newtry/KOST-CTM-Week4A-UpstreamRescueAudit-v1"
FINAL_D4_MASK = BIO_ROOT / "Quality-Aware-MultiMask-CTM/v1/masks/B0_FinalD4_single.json"

TARGET_FAR = 0.010
GLOBAL_C0_DEV_BALANCED = 0.22497947454844008
GLOBAL_C0_DIAG_BALANCED = 0.2623755151098901
GLOBAL_C0_DEV_EER = 0.11011519909688014
GLOBAL_C0_DIAG_EER = 0.12226848672161172

_NPZ_CACHE: dict[str, Any] | None = None
_PAIR_CACHE: dict[str, list[dict[str, str]]] = {}


def ensure_dirs() -> None:
    for name in ("src", "configs", "results", "reports", "figures_data", "local_tokens", "week4c_plan", "results/local_region_score_tables"):
        (ROOT / name).mkdir(parents=True, exist_ok=True)


def read_json(path: Path, default: Any | None = None) -> Any:
    if not path.exists():
        return {} if default is None else default
    return json.loads(path.read_text())


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def read_csv_dicts(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: Iterable[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def sha256_file(path: Path) -> str | None:
    if not path.exists() or not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(BIO_ROOT))
    except ValueError:
        return str(path)


def file_record(path: Path, role: str, required: bool = True) -> dict[str, Any]:
    return {
        "role": role,
        "path": rel(path),
        "found": path.exists(),
        "missing": not path.exists(),
        "sha256": sha256_file(path),
        "read_only": True,
        "required": required,
    }


def markdown_table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(str(x) for x in row) + " |")
    return "\n".join(lines)


def load_npz() -> dict[str, Any]:
    global _NPZ_CACHE
    if _NPZ_CACHE is not None:
        return _NPZ_CACHE
    path = WEEK2 / "embeddings/fvc2002_db1_g2_embeddings.npz"
    data = np.load(path, allow_pickle=False)
    _NPZ_CACHE = {
        "path": path,
        "z": data["prebinary_z"].astype(np.float32),
        "image_paths": np.asarray(data["image_paths"]).astype(str),
        "finger_ids": np.asarray(data["finger_ids"]).astype(str),
        "impression_ids": np.asarray(data["impression_ids"]).astype(str),
        "split": np.asarray(data["split"]).astype(str),
    }
    return _NPZ_CACHE


def pair_rows(split: str) -> list[dict[str, str]]:
    if split in _PAIR_CACHE:
        return _PAIR_CACHE[split]
    if split == "calval":
        rows = read_csv_dicts(WEEK2 / "pair_tables/pairs_calibration.csv") + read_csv_dicts(WEEK2 / "pair_tables/pairs_validation.csv")
    else:
        rows = read_csv_dicts(WEEK2 / f"pair_tables/pairs_{split}.csv")
    _PAIR_CACHE[split] = rows
    return rows


def labels_from_pairs(pairs: list[dict[str, str]]) -> np.ndarray:
    return np.asarray([int(p["label"]) for p in pairs], dtype=np.int8)


def pair_indices(pairs: list[dict[str, str]]) -> tuple[np.ndarray, np.ndarray]:
    left = np.asarray([int(p["left_index"]) for p in pairs], dtype=np.int64)
    right = np.asarray([int(p["right_index"]) for p in pairs], dtype=np.int64)
    return left, right


def true_selected_dims() -> np.ndarray:
    data = read_json(FINAL_D4_MASK, {})
    masks = data.get("masks")
    if isinstance(masks, list) and masks and isinstance(masks[0], list):
        dims = np.asarray(masks[0], dtype=np.int64)
        if dims.size == 768 and len(set(dims.tolist())) == 768:
            return dims
    return np.arange(768, dtype=np.int64)


def split_indices(split: str) -> np.ndarray:
    data = load_npz()
    if split == "calval":
        return np.where((data["split"] == "calibration") | (data["split"] == "validation"))[0].astype(np.int64)
    return np.where(data["split"] == split)[0].astype(np.int64)


def transform_block(z: np.ndarray, dims: np.ndarray, fit_split: str, tau: float = 0.02) -> tuple[np.ndarray, np.ndarray]:
    x = z[:, dims].astype(np.float32)
    soft = np.tanh(10.0 * x).astype(np.float32)
    active = (np.abs(x) >= tau).astype(np.float32)
    ternary = (np.sign(x) * active).astype(np.float32)
    fit = split_indices(fit_split)
    for arr in (soft, ternary):
        mean = arr[fit].mean(axis=0)
        std = arr[fit].std(axis=0)
        std = np.where(std < 1e-6, 1.0, std)
        arr -= mean
        arr /= std
    return soft, ternary


def cosine(features: np.ndarray, pairs: list[dict[str, str]]) -> np.ndarray:
    left, right = pair_indices(pairs)
    a = features[left].astype(np.float64)
    b = features[right].astype(np.float64)
    num = np.sum(a * b, axis=1)
    denom = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    return num / np.maximum(denom, 1e-12)


def token_blocks(token_type: str) -> list[np.ndarray]:
    if token_type == "prebinary_full1024_16x64":
        base = np.arange(1024, dtype=np.int64)
        return [base[i : i + 64] for i in range(0, 1024, 64)]
    dims = true_selected_dims()
    if token_type == "prebinary_selected768_12x64":
        return [dims[i : i + 64] for i in range(0, 768, 64)]
    if token_type == "prebinary_selected768_24x32":
        return [dims[i : i + 32] for i in range(0, 768, 32)]
    raise ValueError(f"unknown token_type: {token_type}")


def region_score_matrix(token_type: str, fit_split: str, eval_split: str) -> tuple[np.ndarray, np.ndarray]:
    z = load_npz()["z"]
    pairs = pair_rows(eval_split)
    labels = labels_from_pairs(pairs)
    mats = []
    for dims in token_blocks(token_type):
        soft, tern = transform_block(z, dims, fit_split)
        score = 0.05 * cosine(soft, pairs) + 0.95 * cosine(tern, pairs)
        mats.append(score)
    return np.vstack(mats).T.astype(np.float64), labels


def far_frr(scores: np.ndarray, labels: np.ndarray, threshold: float) -> tuple[float, float, float]:
    gen = labels == 1
    imp = labels == 0
    far = float(np.mean(scores[imp] >= threshold)) if np.any(imp) else float("nan")
    frr = float(np.mean(scores[gen] < threshold)) if np.any(gen) else float("nan")
    return far, frr, (far + frr) / 2.0


def eer(scores: np.ndarray, labels: np.ndarray) -> tuple[float | None, float | None]:
    if scores.size == 0 or not np.any(labels == 0) or not np.any(labels == 1):
        return None, None
    order = np.argsort(scores)[::-1]
    sorted_scores = scores[order]
    sorted_labels = labels[order]
    imp_total = max(int(np.sum(labels == 0)), 1)
    gen_total = max(int(np.sum(labels == 1)), 1)
    far = np.cumsum(sorted_labels == 0) / imp_total
    frr = 1.0 - (np.cumsum(sorted_labels == 1) / gen_total)
    idx = int(np.argmin(np.abs(far - frr)))
    return float((far[idx] + frr[idx]) / 2.0), float(sorted_scores[idx])


def t11(scores: np.ndarray, labels: np.ndarray) -> float:
    imp = np.sort(scores[labels == 0])
    if imp.size == 0:
        return float("nan")
    return float(np.quantile(imp, 1.0 - TARGET_FAR, method="lower"))


def aggregate_scores(matrix: np.ndarray, aggregation: str, reliability: np.ndarray | None = None, region_thresholds: np.ndarray | None = None, global_scores: np.ndarray | None = None) -> np.ndarray:
    if aggregation == "mean":
        return matrix.mean(axis=1)
    if aggregation == "median":
        return np.median(matrix, axis=1)
    if aggregation == "trimmed_mean_20":
        k = max(int(matrix.shape[1] * 0.2), 1)
        sorted_m = np.sort(matrix, axis=1)
        return sorted_m[:, k:-k].mean(axis=1) if sorted_m.shape[1] > 2 * k else sorted_m.mean(axis=1)
    if aggregation == "topk_min_25pct":
        k = max(int(np.ceil(matrix.shape[1] * 0.25)), 1)
        return np.sort(matrix, axis=1)[:, -k:].mean(axis=1)
    if aggregation == "reliability_weighted":
        w = reliability if reliability is not None else np.ones(matrix.shape[1])
        w = np.maximum(w.astype(np.float64), 1e-6)
        return (matrix * w).sum(axis=1) / w.sum()
    if aggregation == "quorum_50pct":
        thresholds = region_thresholds if region_thresholds is not None else np.median(matrix, axis=0)
        return np.mean(matrix >= thresholds, axis=1)
    if aggregation == "global_local_hybrid_50_50":
        local = matrix.mean(axis=1)
        global_part = global_scores if global_scores is not None else local
        return 0.5 * local + 0.5 * global_part
    raise ValueError(f"unknown aggregation: {aggregation}")


def region_reliability(matrix: np.ndarray, labels: np.ndarray) -> np.ndarray:
    gen = matrix[labels == 1]
    imp = matrix[labels == 0]
    if gen.size == 0 or imp.size == 0:
        return np.ones(matrix.shape[1])
    sep = gen.mean(axis=0) - imp.mean(axis=0)
    sep = np.maximum(sep, 0.0)
    if np.all(sep == 0):
        return np.ones(matrix.shape[1])
    return sep / max(float(np.mean(sep)), 1e-12)


def global_selected_score(fit_split: str, eval_split: str) -> np.ndarray:
    matrix, _ = region_score_matrix("prebinary_selected768_12x64", fit_split, eval_split)
    return matrix.mean(axis=1)


def eval_aggregation(token_type: str, aggregation: str, fit_split: str, eval_split: str) -> dict[str, Any]:
    fit_matrix, fit_labels = region_score_matrix(token_type, fit_split, fit_split)
    eval_matrix, eval_labels = region_score_matrix(token_type, fit_split, eval_split)
    reliability = region_reliability(fit_matrix, fit_labels)
    region_thresholds = np.asarray([t11(fit_matrix[:, i], fit_labels) for i in range(fit_matrix.shape[1])], dtype=np.float64)
    fit_global = global_selected_score(fit_split, fit_split)
    eval_global = global_selected_score(fit_split, eval_split)
    fit_scores = aggregate_scores(fit_matrix, aggregation, reliability, region_thresholds, fit_global)
    eval_scores = aggregate_scores(eval_matrix, aggregation, reliability, region_thresholds, eval_global)
    threshold = t11(fit_scores, fit_labels)
    far, frr, balanced = far_frr(eval_scores, eval_labels, threshold)
    e, eth = eer(eval_scores, eval_labels)
    return {
        "token_type": token_type,
        "aggregation": aggregation,
        "fit_split": fit_split,
        "eval_split": eval_split,
        "eer": e,
        "eer_threshold": eth,
        "threshold": threshold,
        "far": far,
        "frr": frr,
        "balanced": balanced,
        "num_regions": int(fit_matrix.shape[1]),
    }


def as_float(value: Any, default: float = float("nan")) -> float:
    try:
        return float(value)
    except Exception:
        return default

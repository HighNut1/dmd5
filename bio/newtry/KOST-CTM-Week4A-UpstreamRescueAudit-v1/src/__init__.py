"""Shared helpers for Week4A upstream rescue audit."""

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
FINAL = BIO_ROOT / "newtry/KOST-CTM-FinalCandidate-v1"
KOST_V1 = BIO_ROOT / "newtry/KeyedOrthogonalScoreTemplate-CTM-v1"
FINAL_D4 = BIO_ROOT / "CTM-chaotic/Final-D4-Freeze"

TARGET_FAR = 0.010
DEV_SPLITS = ("calibration", "validation")
EVAL_SPLITS = ("calibration", "validation", "final_test")
WEIGHTS = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0)
TAUS = (0.0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.10)
K_VALUES = (384, 512, 640, 768, 896, 1024)

_NPZ_CACHE: dict[str, Any] | None = None
_PAIR_CACHE: dict[str, list[dict[str, str]]] = {}
_FEATURE_CACHE: dict[tuple[Any, ...], tuple[np.ndarray, np.ndarray]] = {}
_SCORE_CACHE: dict[tuple[Any, ...], np.ndarray] = {}


def ensure_dirs() -> None:
    for name in ("src", "configs", "results", "reports", "figures_data", "oracle_candidates", "results/selected_dim_sets"):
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


def selected_dims() -> np.ndarray:
    return np.arange(768, dtype=np.int64)


def non_selected_dims() -> np.ndarray:
    return np.arange(768, 1024, dtype=np.int64)


def dim_set(space: str) -> np.ndarray:
    if space == "full1024":
        return np.arange(1024, dtype=np.int64)
    if space == "selected768":
        return selected_dims()
    if space == "nonselected256":
        return non_selected_dims()
    if space == "selected_plus_nonselected":
        return np.arange(1024, dtype=np.int64)
    raise ValueError(f"unknown feature space: {space}")


def load_npz() -> dict[str, Any]:
    global _NPZ_CACHE
    if _NPZ_CACHE is not None:
        return _NPZ_CACHE
    path = WEEK2 / "embeddings/fvc2002_db1_g2_embeddings.npz"
    data = np.load(path, allow_pickle=False)
    _NPZ_CACHE = {
        "path": path,
        "z": data["prebinary_z"].astype(np.float32),
        "finger_ids": np.asarray(data["finger_ids"]).astype(str),
        "impression_ids": np.asarray(data["impression_ids"]).astype(str),
        "image_paths": np.asarray(data["image_paths"]).astype(str),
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


def transform_z(z: np.ndarray, tau: float = 0.02, dims: np.ndarray | None = None) -> dict[str, np.ndarray]:
    x = z if dims is None else z[:, dims]
    soft = np.tanh(10.0 * x).astype(np.float32)
    active = (np.abs(x) >= tau).astype(np.float32)
    ternary = (np.sign(x) * active).astype(np.float32)
    return {"soft": soft, "ternary": ternary, "active": active}


def fit_zscore(features: np.ndarray, image_indices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    cohort = features[image_indices]
    mean = cohort.mean(axis=0)
    std = cohort.std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    return mean.astype(np.float32), std.astype(np.float32)


def split_image_indices(split: str) -> np.ndarray:
    data = load_npz()
    if split == "calval":
        return np.where((data["split"] == "calibration") | (data["split"] == "validation"))[0].astype(np.int64)
    return np.where(data["split"] == split)[0].astype(np.int64)


def normalize_from_split(features: np.ndarray, fit_split: str) -> np.ndarray:
    mean, std = fit_zscore(features, split_image_indices(fit_split))
    return ((features - mean) / std).astype(np.float32)


def cosine_scores(features: np.ndarray, pairs: list[dict[str, str]], weights: np.ndarray | None = None) -> np.ndarray:
    left, right = pair_indices(pairs)
    a = features[left].astype(np.float64)
    b = features[right].astype(np.float64)
    if weights is not None:
        w = weights.astype(np.float64)
        num = np.sum(a * b * w, axis=1)
        denom = np.sqrt(np.sum((a * a) * w, axis=1)) * np.sqrt(np.sum((b * b) * w, axis=1))
    else:
        num = np.sum(a * b, axis=1)
        denom = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    return num / np.maximum(denom, 1e-12)


def pair_scores(z: np.ndarray, split: str, dims: np.ndarray, fit_split: str, tau: float = 0.02, soft_weight: float = 0.05, weights: np.ndarray | None = None, calibration: str = "none") -> tuple[np.ndarray, np.ndarray]:
    dims_key = dims.astype(np.int64, copy=False).tobytes()
    feature_key = (id(z), dims_key, fit_split, float(tau), calibration)
    cached = _FEATURE_CACHE.get(feature_key)
    if cached is None:
        zz = calibrate_z(z, fit_split, calibration)[:, dims]
        comps = transform_z(zz, tau=tau, dims=None)
        soft = normalize_from_split(comps["soft"], fit_split)
        ternary = normalize_from_split(comps["ternary"], fit_split)
        _FEATURE_CACHE[feature_key] = (soft, ternary)
    else:
        soft, ternary = cached
    pairs = pair_rows(split)
    labels = labels_from_pairs(pairs)
    if weights is None:
        weights_key = b"uniform"
    else:
        weights_key = weights.astype(np.float32, copy=False).tobytes()
    soft_key = (*feature_key, split, "soft", weights_key)
    tern_key = (*feature_key, split, "ternary", weights_key)
    soft_scores = _SCORE_CACHE.get(soft_key)
    if soft_scores is None:
        soft_scores = cosine_scores(soft, pairs, weights)
        _SCORE_CACHE[soft_key] = soft_scores
    tern_scores = _SCORE_CACHE.get(tern_key)
    if tern_scores is None:
        tern_scores = cosine_scores(ternary, pairs, weights)
        _SCORE_CACHE[tern_key] = tern_scores
    scores = soft_weight * soft_scores + (1.0 - soft_weight) * tern_scores
    return scores, labels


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


def eval_with_fit(z: np.ndarray, dims: np.ndarray, fit_split: str, eval_split: str, tau: float = 0.02, soft_weight: float = 0.05, weights: np.ndarray | None = None, calibration: str = "none") -> dict[str, Any]:
    fit_scores, fit_labels = pair_scores(z, fit_split, dims, fit_split, tau, soft_weight, weights, calibration)
    th = t11(fit_scores, fit_labels)
    scores, labels = pair_scores(z, eval_split, dims, fit_split, tau, soft_weight, weights, calibration)
    far, frr, balanced = far_frr(scores, labels, th)
    e, eth = eer(scores, labels)
    return {
        "fit_split": fit_split,
        "eval_split": eval_split,
        "eer": e,
        "eer_threshold": eth,
        "threshold": th,
        "far": far,
        "frr": frr,
        "balanced": balanced,
    }


def calval_dev_eval(z: np.ndarray, dims: np.ndarray, tau: float = 0.02, soft_weight: float = 0.05, weights: np.ndarray | None = None, calibration: str = "none") -> dict[str, Any]:
    c2v = eval_with_fit(z, dims, "calibration", "validation", tau, soft_weight, weights, calibration)
    v2c = eval_with_fit(z, dims, "validation", "calibration", tau, soft_weight, weights, calibration)
    return {
        "cal_to_val": c2v,
        "val_to_cal": v2c,
        "dev_eer": float(np.nanmean([c2v["eer"], v2c["eer"]])),
        "dev_far": float(np.nanmean([c2v["far"], v2c["far"]])),
        "dev_frr": float(np.nanmean([c2v["frr"], v2c["frr"]])),
        "dev_balanced": float(np.nanmean([c2v["balanced"], v2c["balanced"]])),
        "threshold_stability": abs(float(c2v["threshold"]) - float(v2c["threshold"])),
    }


def final_diagnostic_eval(z: np.ndarray, dims: np.ndarray, tau: float = 0.02, soft_weight: float = 0.05, weights: np.ndarray | None = None, calibration: str = "none") -> dict[str, Any]:
    return eval_with_fit(z, dims, "calval", "final_test", tau, soft_weight, weights, calibration)


def summary(values: np.ndarray) -> dict[str, Any]:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {"n": 0}
    return {
        "n": int(arr.size),
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "p10": float(np.percentile(arr, 10)),
        "p50": float(np.percentile(arr, 50)),
        "p90": float(np.percentile(arr, 90)),
    }


def calibrate_z(z: np.ndarray, fit_split: str, method: str) -> np.ndarray:
    if method == "none":
        return z.astype(np.float32)
    fit_idx = split_image_indices(fit_split)
    cohort = z[fit_idx].astype(np.float64)
    if method == "zscore":
        center = cohort.mean(axis=0)
        scale = cohort.std(axis=0)
    elif method == "iqr":
        center = np.median(cohort, axis=0)
        scale = np.percentile(cohort, 75, axis=0) - np.percentile(cohort, 25, axis=0)
    elif method == "clip_zscore":
        lo = np.percentile(cohort, 1, axis=0)
        hi = np.percentile(cohort, 99, axis=0)
        clipped = np.clip(z, lo, hi)
        cfit = np.clip(cohort, lo, hi)
        center = cfit.mean(axis=0)
        scale = cfit.std(axis=0)
        scale = np.where(scale < 1e-6, 1.0, scale)
        return ((clipped - center) / scale).astype(np.float32)
    else:
        raise ValueError(f"unknown calibration method: {method}")
    scale = np.where(scale < 1e-6, 1.0, scale)
    return ((z - center) / scale).astype(np.float32)


def as_float(value: Any, default: float = float("nan")) -> float:
    try:
        return float(value)
    except Exception:
        return default

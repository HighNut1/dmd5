"""Shared helpers for Week3C domain-robust diagnostic development."""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BIO_ROOT = ROOT.parents[1]
WEEK3B = BIO_ROOT / "newtry/KOST-CTM-Week3B-BaselineRepair-DevProtocol-v1"
WEEK3A = BIO_ROOT / "newtry/KOST-CTM-Week3A-FreshFailureResponse-v1"
WEEK2 = BIO_ROOT / "newtry/KOST-CTM-Week2FreshValidation-v1"
WEEK2F = BIO_ROOT / "newtry/KOST-CTM-Week2F-FreshFailureAttribution-v1"
FINAL = BIO_ROOT / "newtry/KOST-CTM-FinalCandidate-v1"
PHASE2B = BIO_ROOT / "newtry/KeyedOrthogonalScoreTemplate-CTM-v2-Phase2B"
KOST_V1 = BIO_ROOT / "newtry/KeyedOrthogonalScoreTemplate-CTM-v1"

SPLITS = ("calibration", "validation", "final_test")
DEV_SPLITS = ("calibration", "validation")
TARGET_FAR = 0.010


def ensure_dirs() -> None:
    for name in ("candidates", "results", "reports", "db2_freeze_package", "manuscript_updates", "figures_data", "configs"):
        (ROOT / name).mkdir(parents=True, exist_ok=True)


def read_json(path: Path, default: Any | None = None) -> Any:
    if not path.exists():
        return {} if default is None else default
    return json.loads(path.read_text())


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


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


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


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
    path = WEEK2 / "embeddings/fvc2002_db1_g2_embeddings.npz"
    data = np.load(path, allow_pickle=False)
    z = data["prebinary_z"].astype(np.float32)
    return {
        "path": path,
        "z": z,
        "image_paths": np.asarray(data["image_paths"]).astype(str),
        "finger_ids": np.asarray(data["finger_ids"]).astype(str),
        "impression_ids": np.asarray(data["impression_ids"]).astype(str),
        "split": np.asarray(data["split"]).astype(str),
    }


def component_arrays(z: np.ndarray) -> dict[str, np.ndarray]:
    zs = z[:, :768].astype(np.float32)
    soft = np.tanh(10.0 * zs).astype(np.float32)
    active = (np.abs(zs) >= 0.02).astype(np.float32)
    ternary = (np.sign(zs) * active).astype(np.float32)
    return {"soft": soft, "active": active, "ternary": ternary}


def pair_rows(split: str) -> list[dict[str, str]]:
    return read_csv_dicts(WEEK2 / f"pair_tables/pairs_{split}.csv")


def cosine_scores(features: np.ndarray, pairs: list[dict[str, str]]) -> np.ndarray:
    left = np.asarray([int(p["left_index"]) for p in pairs], dtype=np.int64)
    right = np.asarray([int(p["right_index"]) for p in pairs], dtype=np.int64)
    a = features[left].astype(np.float64)
    b = features[right].astype(np.float64)
    num = np.sum(a * b, axis=1)
    denom = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    return num / np.maximum(denom, 1e-12)


def fit_znorm(features: np.ndarray, indices: np.ndarray) -> dict[str, np.ndarray]:
    cohort = features[indices]
    mean = cohort.mean(axis=0)
    std = cohort.std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    return {"mean": mean.astype(np.float32), "std": std.astype(np.float32)}


def apply_znorm(features: np.ndarray, params: dict[str, np.ndarray]) -> np.ndarray:
    return ((features - params["mean"]) / params["std"]).astype(np.float32)


def labels_from_pairs(pairs: list[dict[str, str]]) -> np.ndarray:
    return np.asarray([int(p["label"]) for p in pairs], dtype=np.int8)


def far_frr(scores: np.ndarray, labels: np.ndarray, threshold: float) -> tuple[float, float, float]:
    genuine = scores[labels == 1]
    impostor = scores[labels == 0]
    far = float(np.mean(impostor >= threshold)) if impostor.size else float("nan")
    frr = float(np.mean(genuine < threshold)) if genuine.size else float("nan")
    return far, frr, (far + frr) / 2.0


def eer(scores: np.ndarray, labels: np.ndarray) -> tuple[float | None, float | None]:
    if scores.size == 0 or not np.any(labels == 0) or not np.any(labels == 1):
        return None, None
    order = np.argsort(scores)[::-1]
    sorted_scores = scores[order]
    sorted_labels = labels[order]
    imp_total = max(int(np.sum(labels == 0)), 1)
    gen_total = max(int(np.sum(labels == 1)), 1)
    cum_imp = np.cumsum(sorted_labels == 0)
    cum_gen = np.cumsum(sorted_labels == 1)
    far = cum_imp / imp_total
    frr = 1.0 - (cum_gen / gen_total)
    diff = np.abs(far - frr)
    idx = int(np.argmin(diff))
    return float((far[idx] + frr[idx]) / 2.0), float(sorted_scores[idx])


def t11(scores: np.ndarray, labels: np.ndarray, target_far: float = TARGET_FAR) -> float:
    imp = np.sort(scores[labels == 0])
    if imp.size == 0:
        return float("nan")
    return float(np.quantile(imp, 1.0 - target_far, method="lower"))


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


@dataclass(frozen=True)
class CandidateSpec:
    candidate: str
    fusion: str
    norm: str
    threshold: str
    soft_weight: float
    ternary_weight: float
    dynamic: bool = False
    quality_norm: bool = False
    active_bin_threshold: bool = False


def candidate_specs() -> list[CandidateSpec]:
    return [
        CandidateSpec("C0_original_KOST_KG_zNorm_T11", "0.05 soft + 0.95 ternary", "z_norm", "T11 target FAR 0.010", 0.05, 0.95),
        CandidateSpec("C1_soft_only_zNorm_T11", "soft only", "z_norm", "T11 target FAR 0.010", 1.0, 0.0),
        CandidateSpec("C2_soft50_ternary50_zNorm_T11", "0.50 soft + 0.50 ternary", "z_norm", "T11 target FAR 0.010", 0.5, 0.5),
        CandidateSpec("C3_soft30_ternary70_zNorm_T11", "0.30 soft + 0.70 ternary", "z_norm", "T11 target FAR 0.010", 0.3, 0.7),
        CandidateSpec("C4_active_overlap_dynamic_zNorm_T11", "active-overlap dynamic", "z_norm", "T11 target FAR 0.010", 0.05, 0.95, dynamic=True),
        CandidateSpec("C5_original_qualityNorm_T11", "0.05 soft + 0.95 ternary", "quality/active-conditioned normalization", "T11 target FAR 0.010", 0.05, 0.95, quality_norm=True),
        CandidateSpec("C6_dynamic_qualityNorm_T11", "active-overlap dynamic", "quality/active-conditioned normalization", "T11 target FAR 0.010", 0.05, 0.95, dynamic=True, quality_norm=True),
        CandidateSpec("C7_original_activeBin_T11", "0.05 soft + 0.95 ternary", "z_norm", "active-overlap bin T11 target FAR 0.010", 0.05, 0.95, active_bin_threshold=True),
        CandidateSpec("C8_soft50_activeBin_T11", "0.50 soft + 0.50 ternary", "z_norm", "active-overlap bin T11 target FAR 0.010", 0.5, 0.5, active_bin_threshold=True),
    ]


def split_indices() -> dict[str, np.ndarray]:
    rows = read_csv_dicts(WEEK2 / "results/fresh_split_manifest.csv")
    out: dict[str, list[int]] = {"calibration": [], "validation": [], "final": []}
    for r in rows:
        out.setdefault(r["split"], []).append(int(r["index"]))
    return {k: np.asarray(v, dtype=np.int64) for k, v in out.items()}

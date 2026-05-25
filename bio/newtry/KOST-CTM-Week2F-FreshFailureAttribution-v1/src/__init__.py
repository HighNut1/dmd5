"""Shared helpers for Week2F fresh-failure attribution.

This package is intentionally read-only with respect to prior experiment
directories. All writes go under the Week2F directory.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BIO_ROOT = ROOT.parents[1]
WEEK2 = BIO_ROOT / "newtry/KOST-CTM-Week2FreshValidation-v1"
WEEK1 = BIO_ROOT / "newtry/KOST-CTM-Week1Freeze-v1"
FINAL = BIO_ROOT / "newtry/KOST-CTM-FinalCandidate-v1"
PHASE2D = BIO_ROOT / "newtry/KeyedOrthogonalScoreTemplate-CTM-v2-Phase2D"

SPLITS = ("calibration", "validation", "final_test")
FINAL_METHOD = "KOST_KG_H2_zNorm_T11_final"
KOST_V1 = "KOST_v1_H2_hadamard_q8"
G2_ORACLE = "G2_score_oracle"
H1_BASELINE = "H1_FinalD4_baseline"
EXPECTED_SPLIT_HASH = "a80f9bafd90c851f96ea18126259943a3b6956c65f385dd107d3c13c7901f679"


def ensure_dirs() -> None:
    for name in ("results", "reports", "figures_data", "configs"):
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


def safe_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(out):
        return None
    return out


def scores_from_csv(path: Path) -> dict[str, np.ndarray]:
    rows = read_csv_dicts(path)
    labels = np.asarray([int(r["label"]) for r in rows], dtype=np.int8)
    scores = np.asarray([float(r["score"]) for r in rows], dtype=np.float64)
    pair_ids = np.asarray([r.get("pair_id", "") for r in rows])
    return {"rows": rows, "labels": labels, "scores": scores, "pair_ids": pair_ids}


def quantile_summary(values: np.ndarray) -> dict[str, Any]:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {"n": 0}
    percentiles = [1, 5, 10, 25, 50, 75, 90, 95, 99]
    out: dict[str, Any] = {
        "n": int(arr.size),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
    }
    out.update({f"p{p}": float(np.percentile(arr, p)) for p in percentiles})
    return out


def split_score_summary(score_path: Path) -> dict[str, Any]:
    data = scores_from_csv(score_path)
    labels = data["labels"]
    scores = data["scores"]
    genuine = scores[labels == 1]
    impostor = scores[labels == 0]
    eer, threshold, far, frr = eer_similarity(scores, labels)
    auc = auc_similarity(scores, labels)
    return {
        "path": rel(score_path),
        "num_pairs": int(scores.size),
        "num_genuine": int(genuine.size),
        "num_impostor": int(impostor.size),
        "genuine": quantile_summary(genuine),
        "impostor": quantile_summary(impostor),
        "median_gap_impostor_minus_genuine": _gap(impostor, genuine, 50, 50),
        "tail_gap_impostor_p90_minus_genuine_p10": _gap(impostor, genuine, 90, 10),
        "separation_gap_genuine_p10_minus_impostor_p90": _gap(genuine, impostor, 10, 90),
        "eer": eer,
        "eer_threshold": threshold,
        "far_at_eer_threshold": far,
        "frr_at_eer_threshold": frr,
        "auc_similarity": auc,
    }


def _gap(a: np.ndarray, b: np.ndarray, pa: float, pb: float) -> float | None:
    if a.size == 0 or b.size == 0:
        return None
    return float(np.percentile(a, pa) - np.percentile(b, pb))


def far_frr_similarity(scores: np.ndarray, labels: np.ndarray, threshold: float) -> tuple[float, float, float]:
    genuine = scores[labels == 1]
    impostor = scores[labels == 0]
    far = float(np.mean(impostor >= threshold)) if impostor.size else float("nan")
    frr = float(np.mean(genuine < threshold)) if genuine.size else float("nan")
    return far, frr, (far + frr) / 2.0


def eer_similarity(scores: np.ndarray, labels: np.ndarray) -> tuple[float | None, float | None, float | None, float | None]:
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int8)
    if scores.size == 0 or not np.any(labels == 1) or not np.any(labels == 0):
        return None, None, None, None
    thresholds = np.unique(scores)
    best = (float("inf"), None, None, None, None)
    for th in thresholds:
        far, frr, bal = far_frr_similarity(scores, labels, float(th))
        diff = abs(far - frr)
        if diff < best[0]:
            best = (diff, bal, float(th), far, frr)
    return best[1], best[2], best[3], best[4]


def auc_similarity(scores: np.ndarray, labels: np.ndarray) -> float | None:
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int8)
    genuine = np.sort(scores[labels == 1])
    impostor = np.sort(scores[labels == 0])
    if genuine.size == 0 or impostor.size == 0:
        return None
    # Similarity score: higher means more genuine-like. AUC=P(genuine>impostor)+0.5 ties.
    less = np.searchsorted(impostor, genuine, side="left")
    leq = np.searchsorted(impostor, genuine, side="right")
    wins = less
    ties = leq - less
    return float((wins + 0.5 * ties).sum() / (genuine.size * impostor.size))


def load_g2_npz() -> dict[str, Any]:
    path = WEEK2 / "embeddings/fvc2002_db1_g2_embeddings.npz"
    data = np.load(path, allow_pickle=False)
    z = data["prebinary_z"].astype(np.float32) if "prebinary_z" in data else data["embeddings"].astype(np.float32)
    return {
        "path": path,
        "z": z,
        "image_paths": np.asarray(data["image_paths"]).astype(str),
        "finger_ids": np.asarray(data["finger_ids"] if "finger_ids" in data else data["user_ids"]).astype(str),
        "impression_ids": np.asarray(data["impression_ids"]).astype(str),
        "prior_npz_paths": np.asarray(data["prior_npz_paths"]).astype(str) if "prior_npz_paths" in data else np.asarray([], dtype=str),
    }


def selected_z(z: np.ndarray, m: int = 768) -> np.ndarray:
    if z.shape[1] < m:
        raise ValueError(f"embedding dim {z.shape[1]} < {m}")
    return z[:, :m]


def component_features(z: np.ndarray) -> dict[str, np.ndarray]:
    zs = selected_z(z)
    soft = np.tanh(10.0 * zs).astype(np.float32)
    active = (np.abs(zs) >= 0.02).astype(np.float32)
    ternary = (np.sign(zs) * active).astype(np.float32)
    fusion = (0.05 * soft + 0.95 * ternary).astype(np.float32)
    return {"soft": soft, "active": active, "ternary": ternary, "fusion": fusion}


def cosine_pairs(features: np.ndarray, pair_rows: list[dict[str, str]]) -> np.ndarray:
    out = np.empty(len(pair_rows), dtype=np.float64)
    for idx, row in enumerate(pair_rows):
        left = int(row["left_index"])
        right = int(row["right_index"])
        a = features[left]
        b = features[right]
        denom = float(np.linalg.norm(a) * np.linalg.norm(b))
        out[idx] = float(np.dot(a, b) / max(denom, 1e-12))
    return out


def markdown_table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(str(x) for x in row) + " |")
    return "\n".join(lines)


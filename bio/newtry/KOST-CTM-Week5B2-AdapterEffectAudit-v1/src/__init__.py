"""Shared helpers for Week5B2 adapter effect audit."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np

BIO_ROOT = Path(__file__).resolve().parents[3]
ROOT = Path(__file__).resolve().parents[1]
WEEK5B = BIO_ROOT / "newtry/KOST-CTM-Week5B-BackboneDGSmoke-v1"
WEEK2 = BIO_ROOT / "newtry/KOST-CTM-Week2FreshValidation-v1"


def ensure_dirs() -> None:
    for name in ("src", "configs", "results", "reports", "diagnostic_exports"):
        (ROOT / name).mkdir(parents=True, exist_ok=True)


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(BIO_ROOT))
    except ValueError:
        return str(path)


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
    with path.open(newline="", errors="ignore") as f:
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


def file_record(path: Path, role: str, required: bool = False) -> dict[str, Any]:
    return {
        "role": role,
        "path": rel(path),
        "found": path.exists(),
        "missing": not path.exists(),
        "sha256": sha256_file(path),
        "read_only": True,
        "required": required,
    }


def load_config(path: str | Path) -> dict[str, Any]:
    return read_json(Path(path))


def npz_scalar(arr: Any) -> Any:
    a = np.asarray(arr)
    return a.item() if a.shape == () else arr


def cosine_mean(a: np.ndarray, b: np.ndarray) -> float:
    aa = a.reshape(a.shape[0], -1).astype(np.float64)
    bb = b.reshape(b.shape[0], -1).astype(np.float64)
    denom = np.linalg.norm(aa, axis=1) * np.linalg.norm(bb, axis=1)
    denom = np.maximum(denom, 1e-12)
    return float(np.mean(np.sum(aa * bb, axis=1) / denom))


def rankdata(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(len(x), dtype=np.float64)
    return ranks


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2:
        return float("nan")
    ra = rankdata(a)
    rb = rankdata(b)
    return float(np.corrcoef(ra, rb)[0, 1])


def tanh_binary(z: np.ndarray, beta: float = 10.0) -> np.ndarray:
    return np.tanh(beta * z.astype(np.float32))


def pair_distances(z: np.ndarray, pairs: list[dict[str, str]], dims: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    soft = tanh_binary(z[:, dims])
    dists: list[float] = []
    labels: list[int] = []
    for row in pairs:
        i = int(row["left_index"])
        j = int(row["right_index"])
        dists.append(float(np.mean(np.abs(soft[i] - soft[j]))))
        labels.append(int(row["label"]))
    return np.asarray(dists, dtype=np.float64), np.asarray(labels, dtype=np.int8)


def eer_from_distances(dists: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    thresholds = np.unique(dists)
    genuine = labels == 1
    impostor = labels == 0
    n_g = max(int(genuine.sum()), 1)
    n_i = max(int(impostor.sum()), 1)
    best_gap = float("inf")
    best_eer = float("nan")
    best_t = float("nan")
    for t in thresholds:
        far = float(((dists <= t) & impostor).sum() / n_i)
        frr = float(((dists > t) & genuine).sum() / n_g)
        gap = abs(far - frr)
        if gap < best_gap:
            best_gap = gap
            best_eer = (far + frr) / 2.0
            best_t = float(t)
    return float(best_eer), best_t


def threshold_at_far(dists: np.ndarray, labels: np.ndarray, target_far: float = 0.01) -> float:
    imp = np.sort(dists[labels == 0])
    if len(imp) == 0:
        return float("nan")
    idx = int(np.floor(target_far * max(len(imp) - 1, 0)))
    return float(imp[min(max(idx, 0), len(imp) - 1)])


def far_frr_balanced(dists: np.ndarray, labels: np.ndarray, threshold: float) -> tuple[float, float, float]:
    genuine = labels == 1
    impostor = labels == 0
    n_g = max(int(genuine.sum()), 1)
    n_i = max(int(impostor.sum()), 1)
    far = float(((dists <= threshold) & impostor).sum() / n_i)
    frr = float(((dists > threshold) & genuine).sum() / n_g)
    return far, frr, (far + frr) / 2.0


def markdown_table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(str(x) for x in row) + " |")
    return "\n".join(lines)

"""Shared helpers for Week7A RMDG upstream smoke."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import random
from pathlib import Path
from typing import Any, Iterable

import numpy as np

BIO_ROOT = Path(__file__).resolve().parents[3]
ROOT = Path(__file__).resolve().parents[1]

WEEK2 = BIO_ROOT / "newtry/KOST-CTM-Week2FreshValidation-v1"
WEEK3B = BIO_ROOT / "newtry/KOST-CTM-Week3B-BaselineRepair-DevProtocol-v1"
WEEK5A = BIO_ROOT / "newtry/KOST-CTM-Week5A-LocalBackboneAudit-v1"
WEEK5B2 = BIO_ROOT / "newtry/KOST-CTM-Week5B2-AdapterEffectAudit-v1"
WEEK6A = BIO_ROOT / "newtry/KOST-CTM-Week6A-MinutiaeLocalFeasibility-v1"
WEEK6B = BIO_ROOT / "newtry/KOST-CTM-Week6B-LocalSupervisedBackbone-v1"
AUX = BIO_ROOT / "Auxiliary-Enhanced-Global-Representation/v1"
DATAHUB = BIO_ROOT / "DataHub/v1"


def ensure_dirs() -> None:
    for name in ("src", "configs", "checkpoints", "embeddings", "results", "reports", "logs", "freeze_package", "week7b_plan"):
        (ROOT / name).mkdir(parents=True, exist_ok=True)


def _assert_week7a_write(path: Path) -> None:
    resolved = path.resolve()
    try:
        resolved.relative_to(ROOT.resolve())
    except ValueError as exc:
        raise ValueError(f"Refusing to write outside Week7A root: {path}") from exc


def rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(BIO_ROOT.resolve()))
    except ValueError:
        return str(path)


def project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else BIO_ROOT / path


def read_json(path: Path, default: Any | None = None) -> Any:
    if not path.exists():
        return {} if default is None else default
    return json.loads(path.read_text())


def write_json(path: Path, payload: Any) -> None:
    _assert_week7a_write(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def write_text(path: Path, text: str) -> None:
    _assert_week7a_write(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def read_csv_dicts(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", errors="ignore") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: Iterable[dict[str, Any]], fieldnames: list[str]) -> None:
    _assert_week7a_write(path)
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


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def finite_float(value: Any, default: float = math.nan) -> float:
    try:
        x = float(value)
    except (TypeError, ValueError):
        return default
    return x if math.isfinite(x) else default


def eer_from_scores(scores: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    if len(scores) == 0 or len(np.unique(labels)) < 2:
        return math.nan, math.nan
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    sorted_labels = labels[order]
    n_g = max(int((labels == 1).sum()), 1)
    n_i = max(int((labels == 0).sum()), 1)
    imp_accept = np.cumsum(sorted_labels == 0)
    gen_accept = np.cumsum(sorted_labels == 1)
    end_idx = np.r_[np.flatnonzero(sorted_scores[1:] != sorted_scores[:-1]), len(sorted_scores) - 1]
    far = imp_accept[end_idx].astype(np.float64) / n_i
    frr = (n_g - gen_accept[end_idx]).astype(np.float64) / n_g
    best = int(np.argmin(np.abs(far - frr)))
    return float((far[best] + frr[best]) / 2.0), float(sorted_scores[end_idx[best]])


def far_frr_balanced(scores: np.ndarray, labels: np.ndarray, threshold: float) -> tuple[float, float, float]:
    if len(scores) == 0 or not math.isfinite(threshold):
        return math.nan, math.nan, math.nan
    genuine = labels == 1
    impostor = labels == 0
    accepts = scores <= threshold
    far = float((accepts & impostor).sum() / max(int(impostor.sum()), 1))
    frr = float(((~accepts) & genuine).sum() / max(int(genuine.sum()), 1))
    return far, frr, (far + frr) / 2.0


def labels_scores(rows: list[dict[str, Any]], score_key: str = "score") -> tuple[np.ndarray, np.ndarray]:
    scores: list[float] = []
    labels: list[int] = []
    for row in rows:
        score = finite_float(row.get(score_key))
        if math.isfinite(score):
            scores.append(score)
            labels.append(int(float(row.get("label", 0))))
    return np.asarray(scores, dtype=np.float64), np.asarray(labels, dtype=np.int8)


def markdown_table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(str(x) for x in row) + " |")
    return "\n".join(lines)


def fmt_float(value: Any, digits: int = 6) -> str:
    x = finite_float(value)
    return "nan" if not math.isfinite(x) else f"{x:.{digits}f}"


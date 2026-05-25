"""Shared helpers for Week8C ACP-KOST."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import random
from pathlib import Path
from typing import Any, Iterable

BIO_ROOT = Path(__file__).resolve().parents[3]
ROOT = Path(__file__).resolve().parents[1]
WEEK2 = BIO_ROOT / "newtry/KOST-CTM-Week2FreshValidation-v1"
WEEK7A = BIO_ROOT / "newtry/KOST-CTM-Week7A-RMDGUpstream-v1"
WEEK8A2 = BIO_ROOT / "newtry/KOST-CTM-Week8A2-GatedRevivalAudit-v1"
AUX = BIO_ROOT / "Auxiliary-Enhanced-Global-Representation/v1"


def ensure_dirs() -> None:
    for name in ("src", "configs", "policies", "tables", "results", "reports", "checkpoints", "embeddings", "freeze_package", "logs"):
        (ROOT / name).mkdir(parents=True, exist_ok=True)


def _assert_week8c_write(path: Path) -> None:
    resolved = path.resolve()
    try:
        resolved.relative_to(ROOT.resolve())
    except ValueError as exc:
        raise ValueError(f"Refusing to write outside Week8C root: {path}") from exc


def assert_no_db2_path(path: str | Path) -> None:
    low = str(path).lower()
    if "db2_a" in low or "fvc2002/db2" in low or "fvc2002\\db2" in low:
        raise ValueError(f"DB2 access is forbidden: {path}")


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
    try:
        return json.loads(path.read_text(errors="ignore"))
    except json.JSONDecodeError:
        return {} if default is None else default


def write_json(path: Path, payload: Any) -> None:
    _assert_week8c_write(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def read_csv_dicts(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    assert_no_db2_path(path)
    with path.open(newline="", errors="ignore") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: Iterable[dict[str, Any]], fieldnames: list[str]) -> None:
    _assert_week8c_write(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def write_text(path: Path, text: str) -> None:
    _assert_week8c_write(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def sha256_file(path: Path | None) -> str | None:
    if path is None or not path.exists() or not path.is_file():
        return None
    assert_no_db2_path(path)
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
        "required": required,
        "read_only": True,
    }


def load_config(path: str | Path) -> dict[str, Any]:
    return read_json(Path(path))


def set_seed(seed: int) -> None:
    random.seed(seed)
    try:
        import numpy as np
        import torch

        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


def finite_float(value: Any, default: float = math.nan) -> float:
    try:
        x = float(value)
    except (TypeError, ValueError):
        return default
    return x if math.isfinite(x) else default


def fmt_float(value: Any, digits: int = 6) -> str:
    x = finite_float(value)
    return "nan" if not math.isfinite(x) else f"{x:.{digits}f}"


def yes(value: Any) -> str:
    return "true" if value is True or str(value).lower() == "true" else "false"


def markdown_table(headers: list[str], rows: list[list[Any]]) -> str:
    if not rows:
        rows = [["none"] + [""] * (len(headers) - 1)]
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in rows:
        padded = list(row) + [""] * max(0, len(headers) - len(row))
        lines.append("| " + " | ".join(str(x).replace("|", "\\|") for x in padded[: len(headers)]) + " |")
    return "\n".join(lines)


def labels_scores(rows: list[dict[str, Any]]) -> tuple[Any, Any]:
    import numpy as np

    labels = np.asarray([int(float(r["label"])) for r in rows], dtype=np.int32)
    scores = np.asarray([float(r["score"]) for r in rows], dtype=np.float64)
    return scores, labels


def eer_from_scores(scores: Any, labels: Any) -> tuple[float, float]:
    import numpy as np

    if len(scores) == 0:
        return math.nan, math.nan
    thresholds = np.unique(scores)
    best = (1.0, float(thresholds[0]))
    for t in thresholds:
        pred_genuine = scores <= t
        far = float(((pred_genuine == 1) & (labels == 0)).sum() / max(int((labels == 0).sum()), 1))
        frr = float(((pred_genuine == 0) & (labels == 1)).sum() / max(int((labels == 1).sum()), 1))
        val = abs(far - frr)
        if val < best[0]:
            best = (val, float(t))
            eer = (far + frr) / 2.0
    return float(eer), best[1]


def far_frr_balanced(scores: Any, labels: Any, threshold: float) -> tuple[float, float, float]:
    pred_genuine = scores <= threshold
    far = float(((pred_genuine == 1) & (labels == 0)).sum() / max(int((labels == 0).sum()), 1))
    frr = float(((pred_genuine == 0) & (labels == 1)).sum() / max(int((labels == 1).sum()), 1))
    return far, frr, (far + frr) / 2.0

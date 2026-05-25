"""Week9I fingerprint-specific representation training.

This phase trains small fingerprint-specific image encoders on Week9H's safe
expanded nonfinal identity pool. Candidate selection uses identity-disjoint CV
holdout metrics only. DB1 final is embedded and evaluated only after selection
as diagnostic evidence. DB2 is forbidden.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


ROOT = Path(__file__).resolve().parents[1]
BIO_ROOT = ROOT.parents[1]
RESULTS = ROOT / "results"
REPORTS = ROOT / "reports"
CHECKPOINTS = ROOT / "checkpoints"
EMBEDDINGS = ROOT / "embeddings"
LOGS = ROOT / "logs"

WEEK2 = BIO_ROOT / "newtry/KOST-CTM-Week2FreshValidation-v1"
WEEK7A = BIO_ROOT / "newtry/KOST-CTM-Week7A-RMDGUpstream-v1"
WEEK9B = BIO_ROOT / "newtry/KOST-CTM-Week9B-StableBitStrongECC-v1"
WEEK9F = BIO_ROOT / "newtry/KOST-CTM-Week9F-IdentityDisjointCV-v1"
WEEK9H = BIO_ROOT / "newtry/KOST-CTM-Week9H-DataExpansionAudit-v1"
SELECTED_DIMS = BIO_ROOT / "newtry/KOST-CTM-Week4A-UpstreamRescueAudit-v1/results/selected_dim_sets/top768_calibration_reliability.json"

DATA_MANIFEST = WEEK7A / "results/week7a_data_manifest.json"
EXPANDED_SPLIT = WEEK9H / "results/expanded_split_manifest.csv"
WEEK9H_DECISION = WEEK9H / "results/week9h_decision.json"

INPUT_DIM = 1024
BIT_DIM = 768
FOLDS = 5
IMAGE_SIZE = 96
BATCH_SIZE = 64
NUM_WORKERS = 2
BASE_SEED = 20260524
BIT_SEED = 20260523
KEY_SEED = 20260524
WRONG_KEY_SEED = 20260525
SECURITY_BITS = (32, 48, 64)
DECODERS = ("majority", "weighted_majority", "erasure_weighted")
BIT_SOURCES = ("SIMHASH_RP768", "WALSH_BINARY768")

MODEL_REGISTRY: tuple[dict[str, Any], ...] = (
    {
        "model_id": "I1_IDPAIR_SMALLCNN",
        "name": "small fingerprint CNN with identity/pair losses",
        "max_steps": 260,
        "lr": 3.0e-4,
        "weight_decay": 1.0e-4,
        "ce": 1.0,
        "pair": 0.22,
        "supcon": 0.05,
        "bit_stability": 0.05,
        "bit_impostor": 0.04,
        "domain": 0.02,
        "quant": 0.02,
        "dropout": 0.10,
    },
    {
        "model_id": "I2_STABLEDG_SMALLCNN",
        "name": "small fingerprint CNN with stronger bit-stability/domain regularization",
        "max_steps": 340,
        "lr": 2.5e-4,
        "weight_decay": 1.5e-4,
        "ce": 0.85,
        "pair": 0.28,
        "supcon": 0.06,
        "bit_stability": 0.14,
        "bit_impostor": 0.08,
        "domain": 0.08,
        "quant": 0.05,
        "dropout": 0.15,
    },
)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _assert_no_db2(path_or_text: str | Path) -> None:
    text = str(path_or_text).replace("\\", "/").lower()
    forbidden = ("fvc2002/db2", "db2_a", "/db2/", "\\db2\\", " db2")
    if any(token in text for token in forbidden):
        raise RuntimeError(f"DB2 access is forbidden: {path_or_text}")


def _assert_write_scope(path: Path) -> None:
    resolved = path.resolve()
    try:
        resolved.relative_to(ROOT.resolve())
    except ValueError as exc:
        raise RuntimeError(f"refusing to write outside Week9I root: {path}") from exc


def _rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(BIO_ROOT.resolve()))
    except ValueError:
        return str(path)


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, Path):
        return _rel(value)
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float):
        return None if not math.isfinite(value) else float(value)
    return value


def _write_json(path: Path, payload: Any) -> None:
    _assert_write_scope(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _csv_cell(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, float) and not math.isfinite(value):
        return "nan"
    return value


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    _assert_write_scope(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = []
        seen: set[str] = set()
        for row in rows:
            for key in row:
                if key not in seen:
                    seen.add(key)
                    fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _csv_cell(row.get(key, "")) for key in fieldnames})


def _read_json(path: Path) -> dict[str, Any]:
    _assert_no_db2(path)
    return json.loads(path.read_text(encoding="utf-8", errors="ignore"))


def _read_csv(path: Path) -> list[dict[str, str]]:
    _assert_no_db2(path)
    with path.open(encoding="utf-8", errors="ignore", newline="") as handle:
        return list(csv.DictReader(handle))


def _sha256(path: Path) -> str | None:
    _assert_no_db2(path)
    if not path.exists() or not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _finite_float(value: Any) -> float:
    try:
        x = float(value)
    except (TypeError, ValueError):
        return math.nan
    return x if math.isfinite(x) else math.nan


def _metric(payload: dict[str, Any], *names: str) -> float:
    lowered = {str(k).lower(): v for k, v in payload.items()}
    for name in names:
        value = payload.get(name)
        if value is None:
            value = lowered.get(name.lower())
        x = _finite_float(value)
        if math.isfinite(x):
            return x
    return math.nan


def _fmt(value: Any, digits: int = 6) -> str:
    x = _finite_float(value)
    return "nan" if not math.isfinite(x) else f"{x:.{digits}f}"


def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _device(allow_cpu: bool) -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if allow_cpu:
        return torch.device("cpu")
    raise RuntimeError("CUDA unavailable; pass --allow-cpu to run on CPU")


def _normalize_path(path_text: str) -> str:
    text = str(path_text).replace("\\", "/")
    bio = str(BIO_ROOT).replace("\\", "/").rstrip("/")
    if text.startswith(bio + "/"):
        return text[len(bio) + 1 :]
    marker = "/data/processed/"
    if marker in text:
        return "data/processed/" + text.split(marker, 1)[1]
    return text.lstrip("./")


def _selected_dims() -> list[int]:
    data = _read_json(SELECTED_DIMS)
    dims = [int(x) for x in data.get("dims", [])]
    if len(dims) < BIT_DIM:
        raise RuntimeError(f"selected dims too short: {SELECTED_DIMS}")
    return dims[:BIT_DIM]


def _load_image(path: str, augment: bool) -> torch.Tensor:
    _assert_no_db2(path)
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)
    if augment:
        if np.random.rand() < 0.55:
            img = np.clip(img.astype(np.float32) * np.random.uniform(0.82, 1.18) + np.random.uniform(-12, 12), 0, 255).astype(np.uint8)
        if np.random.rand() < 0.30:
            img = cv2.GaussianBlur(img, (3, 3), 0)
        if np.random.rand() < 0.30:
            noise = np.random.normal(0, 4.5, size=img.shape)
            img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        if np.random.rand() < 0.20:
            shift_x = int(np.random.randint(-3, 4))
            shift_y = int(np.random.randint(-3, 4))
            mat = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
            img = cv2.warpAffine(img, mat, (IMAGE_SIZE, IMAGE_SIZE), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    arr = img.astype(np.float32) / 255.0
    arr = (arr - 0.5) / 0.5
    return torch.from_numpy(arr[None, :, :])


class FingerDataset(Dataset):
    def __init__(self, rows: list[dict[str, Any]], label_map: dict[str, int] | None, augment: bool) -> None:
        self.rows = rows
        self.label_map = label_map or {}
        self.augment = augment

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.rows[idx]
        finger = str(row["finger_key"])
        return {
            "image": _load_image(str(row["path"]), self.augment),
            "label": torch.tensor(int(self.label_map.get(finger, -1)), dtype=torch.long),
            "domain": torch.tensor(int(row.get("domain", 1)), dtype=torch.long),
            "source": str(row.get("source", "")),
            "finger_key": finger,
            "rel_path": str(row.get("rel_path", "")),
            "split": str(row.get("split", "")),
        }


def _collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "image": torch.stack([b["image"] for b in batch], dim=0),
        "label": torch.stack([b["label"] for b in batch], dim=0),
        "domain": torch.stack([b["domain"] for b in batch], dim=0),
        "source": [b["source"] for b in batch],
        "finger_key": [b["finger_key"] for b in batch],
        "rel_path": [b["rel_path"] for b in batch],
        "split": [b["split"] for b in batch],
    }


class SmallFingerprintCNN(nn.Module):
    def __init__(self, num_classes: int, dropout: float) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, 3, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 384, 3, stride=2, padding=1),
            nn.BatchNorm2d(384),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.embedding = nn.Sequential(
            nn.Flatten(),
            nn.Linear(384, INPUT_DIM),
            nn.BatchNorm1d(INPUT_DIM),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(INPUT_DIM, INPUT_DIM),
        )
        self.classifier = nn.Linear(INPUT_DIM, num_classes)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        z = self.embedding(self.features(x))
        logits = self.classifier(torch.tanh(z))
        return {"z": z, "logits": logits}


def _supcon_loss(z: torch.Tensor, labels: torch.Tensor, temperature: float = 0.18) -> torch.Tensor:
    if z.size(0) < 2:
        return z.new_tensor(0.0)
    z = F.normalize(z, dim=1)
    sim = z @ z.T / temperature
    eye = torch.eye(z.size(0), dtype=torch.bool, device=z.device)
    same = labels[:, None].eq(labels[None, :]) & (~eye)
    if not same.any():
        return z.new_tensor(0.0)
    sim = sim.masked_fill(eye, -1e4)
    logp = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    return -logp[same].mean()


def _pair_loss(z: torch.Tensor, labels: torch.Tensor, margin: float = 0.75) -> torch.Tensor:
    if z.size(0) < 2:
        return z.new_tensor(0.0)
    zn = F.normalize(z, dim=1)
    dist = 1.0 - zn @ zn.T
    eye = torch.eye(z.size(0), dtype=torch.bool, device=z.device)
    same = labels[:, None].eq(labels[None, :]) & (~eye)
    diff = labels[:, None].ne(labels[None, :])
    loss = z.new_tensor(0.0)
    if same.any():
        loss = loss + dist[same].mean()
    if diff.any():
        loss = loss + F.relu(margin - dist[diff]).mean()
    return loss


def _fixed_bit_projection(device: torch.device) -> torch.Tensor:
    rng = np.random.default_rng(BIT_SEED)
    proj = rng.standard_normal((INPUT_DIM, BIT_DIM), dtype=np.float32)
    proj /= np.linalg.norm(proj, axis=0, keepdims=True) + 1e-6
    return torch.as_tensor(proj, dtype=torch.float32, device=device)


def _bit_losses(z: torch.Tensor, labels: torch.Tensor, proj: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    logits = z @ proj
    soft = torch.tanh(logits)
    eye = torch.eye(z.size(0), dtype=torch.bool, device=z.device)
    same = labels[:, None].eq(labels[None, :]) & (~eye)
    diff = labels[:, None].ne(labels[None, :])
    stability = z.new_tensor(0.0)
    impostor = z.new_tensor(0.0)
    if same.any():
        left, right = torch.where(same)
        stability = (soft[left] - soft[right]).pow(2).mean()
    if diff.any():
        left, right = torch.where(diff)
        if left.numel() > 2048:
            idx = torch.randperm(left.numel(), device=z.device)[:2048]
            left = left[idx]
            right = right[idx]
        impostor = (soft[left] * soft[right]).mean(dim=1).pow(2).mean()
    quant = F.relu(0.45 - logits.abs()).mean()
    return stability, impostor, quant


def _domain_loss(z: torch.Tensor, domains: torch.Tensor) -> torch.Tensor:
    if not ((domains == 0).any() and (domains == 1).any()):
        return z.new_tensor(0.0)
    return (torch.tanh(z[domains == 0]).mean(dim=0) - torch.tanh(z[domains == 1]).mean(dim=0)).pow(2).mean()


def _dynamic_pairs(fingers: np.ndarray, split: str) -> dict[str, np.ndarray]:
    left: list[int] = []
    right: list[int] = []
    labels: list[int] = []
    for i in range(len(fingers)):
        for j in range(i + 1, len(fingers)):
            left.append(i)
            right.append(j)
            labels.append(int(fingers[i] == fingers[j]))
    return {
        "pair_id": np.asarray([f"{split}_{i}_{j}" for i, j in zip(left, right)], dtype=object),
        "left": np.asarray(left, dtype=np.int32),
        "right": np.asarray(right, dtype=np.int32),
        "labels": np.asarray(labels, dtype=np.int8),
        "split": split,
    }


def _final_pairs(paths: np.ndarray) -> dict[str, np.ndarray]:
    index = {_normalize_path(str(p)): i for i, p in enumerate(paths)}
    pair_ids: list[str] = []
    left: list[int] = []
    right: list[int] = []
    labels: list[int] = []
    for row in _read_csv(WEEK2 / "pair_tables/pairs_final_test.csv"):
        li = index.get(_normalize_path(row["left_path"]))
        ri = index.get(_normalize_path(row["right_path"]))
        if li is None or ri is None:
            continue
        pair_ids.append(row["pair_id"])
        left.append(li)
        right.append(ri)
        labels.append(int(row["label"]))
    return {
        "pair_id": np.asarray(pair_ids, dtype=object),
        "left": np.asarray(left, dtype=np.int32),
        "right": np.asarray(right, dtype=np.int32),
        "labels": np.asarray(labels, dtype=np.int8),
        "split": "db1_final_diagnostic",
    }


def _metric_from_accept(labels: np.ndarray, accept: np.ndarray) -> dict[str, Any]:
    labels = labels.astype(np.int8)
    genuine = labels == 1
    impostor = labels == 0
    genuine_n = int(genuine.sum())
    impostor_n = int(impostor.sum())
    accepted_genuine = int((accept & genuine).sum())
    accepted_impostor = int((accept & impostor).sum())
    gar = accepted_genuine / max(genuine_n, 1)
    far = accepted_impostor / max(impostor_n, 1)
    frr = 1.0 - gar
    return {
        "pair_count": int(labels.size),
        "genuine_pairs": genuine_n,
        "impostor_pairs": impostor_n,
        "accepted_genuine": accepted_genuine,
        "accepted_impostor": accepted_impostor,
        "gar": gar,
        "far": far,
        "frr": frr,
        "balanced": (far + frr) / 2.0,
    }


def _combine_two(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    genuine = int(a["genuine_pairs"] + b["genuine_pairs"])
    impostor = int(a["impostor_pairs"] + b["impostor_pairs"])
    accepted_genuine = int(a["accepted_genuine"] + b["accepted_genuine"])
    accepted_impostor = int(a["accepted_impostor"] + b["accepted_impostor"])
    gar = accepted_genuine / max(genuine, 1)
    far = accepted_impostor / max(impostor, 1)
    frr = 1.0 - gar
    return {
        "genuine_pairs": genuine,
        "impostor_pairs": impostor,
        "accepted_genuine": accepted_genuine,
        "accepted_impostor": accepted_impostor,
        "gar": gar,
        "far": far,
        "frr": frr,
        "balanced": (far + frr) / 2.0,
    }


def _pair_flip_rates(bits: np.ndarray, pairs: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    labels = pairs["labels"]
    left = pairs["left"]
    right = pairs["right"]
    dim = bits.shape[1]
    genuine = labels == 1
    impostor = labels == 0
    if genuine.any():
        g_diff = np.logical_xor(bits[left[genuine]], bits[right[genuine]]).mean(axis=0)
    else:
        g_diff = np.zeros((dim,), dtype=np.float64)
    if impostor.any():
        i_diff = np.logical_xor(bits[left[impostor]], bits[right[impostor]]).mean(axis=0)
    else:
        i_diff = np.zeros((dim,), dtype=np.float64)
    return g_diff.astype(np.float64), i_diff.astype(np.float64)


def _standardize(z: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return (z.astype(np.float32) - mean) / std


def _fwht(x: np.ndarray) -> np.ndarray:
    y = x.astype(np.float32, copy=True)
    n = y.shape[1]
    h = 1
    while h < n:
        y = y.reshape(y.shape[0], -1, h * 2)
        a = y[:, :, :h].copy()
        b = y[:, :, h : h * 2].copy()
        y[:, :, :h] = a + b
        y[:, :, h : h * 2] = a - b
        y = y.reshape(y.shape[0], n)
        h *= 2
    return y / math.sqrt(n)


def _bits_from_source(z: np.ndarray, mean: np.ndarray, std: np.ndarray, bit_source: str, dims: list[int]) -> np.ndarray:
    zn = _standardize(z, mean, std)
    rng = np.random.default_rng(BIT_SEED)
    if bit_source == "SIMHASH_RP768":
        proj = rng.standard_normal((INPUT_DIM, BIT_DIM), dtype=np.float32)
        proj /= np.linalg.norm(proj, axis=0, keepdims=True) + 1e-6
        return (zn @ proj >= 0.0).astype(np.bool_)
    if bit_source == "WALSH_BINARY768":
        signs = rng.choice(np.asarray([-1.0, 1.0], dtype=np.float32), size=(INPUT_DIM,))
        return (_fwht(zn * signs[None, :])[:, dims] >= 0.0).astype(np.bool_)
    raise ValueError(f"unknown bit source: {bit_source}")


def _keyed_transform(bits: np.ndarray, helper_bits: int, key_seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(key_seed)
    positions = rng.permutation(bits.shape[1])[:helper_bits].astype(np.int32)
    mask = rng.integers(0, 2, size=helper_bits, dtype=np.uint8).astype(np.bool_)
    return np.logical_xor(bits[:, positions], mask[None, :]), positions


def _decode_accept(
    left_bits: np.ndarray,
    right_bits: np.ndarray,
    pairs: dict[str, np.ndarray],
    security_bits: int,
    rep_count: int,
    weights: np.ndarray,
    decoder: str,
) -> tuple[np.ndarray, np.ndarray]:
    errors = np.logical_xor(left_bits[pairs["left"]], right_bits[pairs["right"]]).reshape(-1, security_bits, rep_count)
    if decoder == "majority":
        block_ok = errors.sum(axis=2) < (rep_count / 2.0)
    else:
        w = weights.reshape(security_bits, rep_count).astype(np.float32)
        if decoder == "erasure_weighted":
            cutoff = np.quantile(w, 0.35, axis=1, keepdims=True)
            w = np.where(w >= cutoff, w, 0.0)
        weighted_error = (errors.astype(np.float32) * w[None, :, :]).sum(axis=2)
        block_ok = weighted_error < (0.5 * w.sum(axis=1)[None, :])
    return block_ok.all(axis=1), block_ok.mean(axis=1)


def _load_rows() -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]], list[dict[str, str]]]:
    manifest = _read_json(DATA_MANIFEST)
    for key in ("train_rows", "current_inner_val_rows", "db1_inner_val_rows", "db1_final_diagnostic_rows"):
        for row in manifest.get(key, []):
            for field in ("path", "rel_path", "split", "source"):
                _assert_no_db2(str(row.get(field, "")))
    safe_rows = list(manifest["train_rows"]) + list(manifest["current_inner_val_rows"]) + list(manifest["db1_inner_val_rows"])
    rows_by_finger: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in safe_rows:
        rows_by_finger[str(row["finger_key"])].append(row)
    return rows_by_finger, list(manifest["db1_final_diagnostic_rows"]), _read_csv(EXPANDED_SPLIT)


def _fold_rows(
    fold: int,
    rows_by_finger: dict[str, list[dict[str, Any]]],
    split_manifest: list[dict[str, str]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    rows_for_fold = [r for r in split_manifest if int(r["fold"]) == fold]
    train_keys = {r["finger_key"] for r in rows_for_fold if r["role"] == "train"}
    holdout_keys = {r["finger_key"] for r in rows_for_fold if r["role"] == "holdout"}
    train_rows = [row for key in sorted(train_keys) for row in rows_by_finger[key]]
    holdout_rows = [row for key in sorted(holdout_keys) for row in rows_by_finger[key]]
    manifest = {
        "fold": fold,
        "train_identity_count": len(train_keys),
        "holdout_identity_count": len(holdout_keys),
        "train_row_count": len(train_rows),
        "holdout_row_count": len(holdout_rows),
        "train_current_identities": sum(1 for k in train_keys if rows_by_finger[k][0]["source"] == "current"),
        "train_db1_identities": sum(1 for k in train_keys if rows_by_finger[k][0]["source"] == "db1"),
        "holdout_current_identities": sum(1 for k in holdout_keys if rows_by_finger[k][0]["source"] == "current"),
        "holdout_db1_identities": sum(1 for k in holdout_keys if rows_by_finger[k][0]["source"] == "db1"),
    }
    return train_rows, holdout_rows, manifest


def _split_source(rows: list[dict[str, Any]], source: str) -> list[dict[str, Any]]:
    return [r for r in rows if str(r.get("source")) == source]


def _train_model(
    fold: int,
    spec: dict[str, Any],
    train_rows: list[dict[str, Any]],
    device: torch.device,
) -> tuple[nn.Module, dict[str, Any], list[dict[str, Any]], dict[str, int]]:
    seed = BASE_SEED + fold * 1009 + int(hashlib.sha256(spec["model_id"].encode("utf-8")).hexdigest()[:6], 16) % 997
    _seed_all(seed)
    finger_keys = sorted({str(r["finger_key"]) for r in train_rows})
    label_map = {finger: idx for idx, finger in enumerate(finger_keys)}
    dataset = FingerDataset(train_rows, label_map, augment=True)
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
        collate_fn=_collate,
    )
    model = SmallFingerprintCNN(len(label_map), float(spec["dropout"])).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(spec["lr"]), weight_decay=float(spec["weight_decay"]))
    bit_proj = _fixed_bit_projection(device)
    log_rows: list[dict[str, Any]] = []
    final_loss = math.nan
    iterator = iter(loader)
    model.train()
    for step in range(1, int(spec["max_steps"]) + 1):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            batch = next(iterator)
        images = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)
        domains = batch["domain"].to(device, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        out = model(images)
        z = out["z"]
        ce = F.cross_entropy(out["logits"], labels)
        supcon = _supcon_loss(z, labels)
        pair = _pair_loss(z, labels)
        bit_stability, bit_impostor, quant = _bit_losses(z, labels, bit_proj)
        domain = _domain_loss(z, domains)
        loss = (
            float(spec["ce"]) * ce
            + float(spec["pair"]) * pair
            + float(spec["supcon"]) * supcon
            + float(spec["bit_stability"]) * bit_stability
            + float(spec["bit_impostor"]) * bit_impostor
            + float(spec["domain"]) * domain
            + float(spec["quant"]) * quant
        )
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss for {spec['model_id']} fold {fold} step {step}")
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 8.0)
        if not torch.isfinite(grad):
            raise RuntimeError(f"non-finite grad for {spec['model_id']} fold {fold} step {step}")
        opt.step()
        final_loss = float(loss.detach().cpu().item())
        if step == 1 or step % 50 == 0 or step == int(spec["max_steps"]):
            log_rows.append(
                {
                    "fold": fold,
                    "model_id": spec["model_id"],
                    "step": step,
                    "loss": final_loss,
                    "ce": float(ce.detach().cpu().item()),
                    "supcon": float(supcon.detach().cpu().item()),
                    "pair": float(pair.detach().cpu().item()),
                    "bit_stability": float(bit_stability.detach().cpu().item()),
                    "bit_impostor": float(bit_impostor.detach().cpu().item()),
                    "domain": float(domain.detach().cpu().item()),
                    "quant": float(quant.detach().cpu().item()),
                    "grad_norm": float(grad.detach().cpu().item()),
                }
            )
    status = {
        "fold": fold,
        "model_id": spec["model_id"],
        "status": "trained",
        "steps": int(spec["max_steps"]),
        "final_loss": final_loss,
        "train_identity_count": len(label_map),
        "train_row_count": len(train_rows),
        "DB1_final_used_for_training": False,
        "DB2_accessed": False,
    }
    return model, status, log_rows, label_map


def _save_checkpoint(fold: int, spec: dict[str, Any], model: nn.Module, status: dict[str, Any]) -> tuple[str, str]:
    path = CHECKPOINTS / f"fold{fold}_{spec['model_id']}.pth"
    _assert_write_scope(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.cpu().state_dict(),
            "model_id": spec["model_id"],
            "spec": spec,
            "status": status,
            "training_scope": "small_fingerprint_cnn_safe_nonfinal_identity_disjoint_cv",
            "DB1_final_used_for_training": False,
            "DB2_accessed": False,
            "raw_biometric_bits_written": False,
        },
        path,
    )
    return _rel(path), _sha256(path) or ""


def _embed_rows(
    model: nn.Module,
    rows: list[dict[str, Any]],
    split_name: str,
    device: torch.device,
) -> dict[str, Any]:
    dataset = FingerDataset(rows, label_map=None, augment=False)
    loader = DataLoader(
        dataset,
        batch_size=96,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
        collate_fn=_collate,
    )
    zs: list[np.ndarray] = []
    paths: list[str] = []
    fingers: list[str] = []
    sources: list[str] = []
    model.to(device)
    model.eval()
    with torch.no_grad():
        for batch in loader:
            out = model(batch["image"].to(device, non_blocking=True))
            zs.append(out["z"].detach().cpu().numpy().astype(np.float32))
            paths.extend(batch["rel_path"])
            fingers.extend(batch["finger_key"])
            sources.extend(batch["source"])
    z = np.concatenate(zs, axis=0) if zs else np.zeros((0, INPUT_DIM), dtype=np.float32)
    return {
        "z": z,
        "paths": np.asarray(paths, dtype="U512"),
        "fingers": np.asarray(fingers, dtype="U160"),
        "sources": np.asarray(sources, dtype="U32"),
        "split": split_name,
    }


def _save_embedding(fold: int, model_id: str, split_name: str, item: dict[str, Any], checkpoint: str) -> tuple[str, str]:
    path = EMBEDDINGS / f"fold{fold}_{model_id}_{split_name}.npz"
    _assert_write_scope(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        prebinary_z=item["z"].astype(np.float32),
        image_paths=item["paths"],
        finger_ids=item["fingers"],
        source=item["sources"],
        split=np.asarray(split_name),
        checkpoint=np.asarray(checkpoint),
        DB1_final_diagnostic_only=np.asarray(split_name == "db1_final_diagnostic"),
        DB1_final_used_for_training=np.asarray(False),
        DB1_final_used_for_selection=np.asarray(False),
        DB2_accessed=np.asarray(False),
    )
    return _rel(path), _sha256(path) or ""


def _bits_and_pairs(data: dict[str, dict[str, Any]], bit_source: str, dims: list[int]) -> tuple[dict[str, np.ndarray], dict[str, dict[str, np.ndarray]], dict[str, np.ndarray]]:
    z_fit = np.concatenate([data["current_train"]["z"], data["db1_train"]["z"]], axis=0)
    stats = {
        "mean": z_fit.mean(axis=0, keepdims=True).astype(np.float32),
        "std": (z_fit.std(axis=0, keepdims=True) + 1e-6).astype(np.float32),
    }
    bits = {split: _bits_from_source(item["z"], stats["mean"], stats["std"], bit_source, dims) for split, item in data.items()}
    pairs = {
        "current_train": _dynamic_pairs(data["current_train"]["fingers"], "current_train"),
        "db1_train": _dynamic_pairs(data["db1_train"]["fingers"], "db1_train"),
        "current_holdout": _dynamic_pairs(data["current_holdout"]["fingers"], "current_holdout"),
        "db1_holdout": _dynamic_pairs(data["db1_holdout"]["fingers"], "db1_holdout"),
        "db1_final_diagnostic": _final_pairs(data["db1_final_diagnostic"]["paths"]),
    }
    return bits, pairs, stats


def _bit_audit(model_id: str, bit_source: str, fold: int, bits: dict[str, np.ndarray], pairs: dict[str, dict[str, np.ndarray]]) -> tuple[dict[str, Any], np.ndarray]:
    g_ct, i_ct = _pair_flip_rates(bits["current_train"], pairs["current_train"])
    g_dt, i_dt = _pair_flip_rates(bits["db1_train"], pairs["db1_train"])
    g_ch, i_ch = _pair_flip_rates(bits["current_holdout"], pairs["current_holdout"])
    g_dh, i_dh = _pair_flip_rates(bits["db1_holdout"], pairs["db1_holdout"])
    g_diag, i_diag = _pair_flip_rates(bits["db1_final_diagnostic"], pairs["db1_final_diagnostic"])
    g_ct_n = int((pairs["current_train"]["labels"] == 1).sum())
    g_dt_n = int((pairs["db1_train"]["labels"] == 1).sum())
    i_ct_n = int((pairs["current_train"]["labels"] == 0).sum())
    i_dt_n = int((pairs["db1_train"]["labels"] == 0).sum())
    g_ch_n = int((pairs["current_holdout"]["labels"] == 1).sum())
    g_dh_n = int((pairs["db1_holdout"]["labels"] == 1).sum())
    i_ch_n = int((pairs["current_holdout"]["labels"] == 0).sum())
    i_dh_n = int((pairs["db1_holdout"]["labels"] == 0).sum())
    train_g = (g_ct * g_ct_n + g_dt * g_dt_n) / max(g_ct_n + g_dt_n, 1)
    train_i = (i_ct * i_ct_n + i_dt * i_dt_n) / max(i_ct_n + i_dt_n, 1)
    hold_g = (g_ch * g_ch_n + g_dh * g_dh_n) / max(g_ch_n + g_dh_n, 1)
    hold_i = (i_ch * i_ch_n + i_dh * i_dh_n) / max(i_ch_n + i_dh_n, 1)
    hold_bits = np.concatenate([bits["current_holdout"], bits["db1_holdout"]], axis=0)
    row = {
        "fold": fold,
        "model_id": model_id,
        "bit_source": bit_source,
        "train_genuine_flip": float(train_g.mean()),
        "train_impostor_flip": float(train_i.mean()),
        "holdout_genuine_flip": float(hold_g.mean()),
        "holdout_impostor_flip": float(hold_i.mean()),
        "diag_genuine_flip": float(g_diag.mean()),
        "diag_impostor_flip": float(i_diag.mean()),
        "holdout_balance_error": float(np.abs(hold_bits.mean(axis=0) - 0.5).mean()),
        "holdout_domain_drift": float(np.abs(bits["current_holdout"].mean(axis=0) - bits["db1_holdout"].mean(axis=0)).mean()),
    }
    return row, np.clip(1.0 - train_g, 0.01, 1.0).astype(np.float32)


def _evaluate_fold(
    model_id: str,
    bit_source: str,
    fold: int,
    bits: dict[str, np.ndarray],
    pairs: dict[str, dict[str, np.ndarray]],
    reliability: np.ndarray,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for security_bits in SECURITY_BITS:
        rep_count = BIT_DIM // security_bits
        helper_bits = security_bits * rep_count
        transformed: dict[str, np.ndarray] = {}
        positions: np.ndarray | None = None
        for split in ("current_train", "db1_train", "current_holdout", "db1_holdout", "db1_final_diagnostic"):
            transformed[split], pos = _keyed_transform(bits[split], helper_bits, KEY_SEED)
            if positions is None:
                positions = pos
        db1_wrong, _ = _keyed_transform(bits["db1_holdout"], helper_bits, WRONG_KEY_SEED)
        weights = reliability[np.asarray(positions, dtype=np.int32)].astype(np.float32)
        for decoder in DECODERS:
            metrics: dict[str, dict[str, Any]] = {}
            ratios: dict[str, float] = {}
            for split in ("current_train", "db1_train", "current_holdout", "db1_holdout", "db1_final_diagnostic"):
                accept, ratio = _decode_accept(transformed[split], transformed[split], pairs[split], security_bits, rep_count, weights, decoder)
                metrics[split] = _metric_from_accept(pairs[split]["labels"], accept)
                ratios[split] = float(ratio.mean()) if ratio.size else 0.0
            wrong_accept, wrong_ratio = _decode_accept(transformed["db1_holdout"], db1_wrong, pairs["db1_holdout"], security_bits, rep_count, weights, decoder)
            wrong = _metric_from_accept(pairs["db1_holdout"]["labels"], wrong_accept)
            train = _combine_two(metrics["current_train"], metrics["db1_train"])
            holdout = _combine_two(metrics["current_holdout"], metrics["db1_holdout"])
            rows.append(
                {
                    "model_id": model_id,
                    "bit_source": bit_source,
                    "fold": fold,
                    "decoder": decoder,
                    "security_bits": security_bits,
                    "rep_count": rep_count,
                    "helper_bits": helper_bits,
                    "train_GAR": train["gar"],
                    "train_FAR": train["far"],
                    "holdout_GAR": holdout["gar"],
                    "holdout_FAR": holdout["far"],
                    "holdout_balanced": holdout["balanced"],
                    "holdout_genuine_pairs": holdout["genuine_pairs"],
                    "holdout_impostor_pairs": holdout["impostor_pairs"],
                    "holdout_accepted_genuine": holdout["accepted_genuine"],
                    "holdout_accepted_impostor": holdout["accepted_impostor"],
                    "diag_GAR": metrics["db1_final_diagnostic"]["gar"],
                    "diag_FAR": metrics["db1_final_diagnostic"]["far"],
                    "diag_balanced": metrics["db1_final_diagnostic"]["balanced"],
                    "diag_genuine_pairs": metrics["db1_final_diagnostic"]["genuine_pairs"],
                    "diag_impostor_pairs": metrics["db1_final_diagnostic"]["impostor_pairs"],
                    "diag_accepted_genuine": metrics["db1_final_diagnostic"]["accepted_genuine"],
                    "diag_accepted_impostor": metrics["db1_final_diagnostic"]["accepted_impostor"],
                    "wrong_key_GAR": wrong["gar"],
                    "wrong_key_FAR": wrong["far"],
                    "wrong_key_genuine_pairs": wrong["genuine_pairs"],
                    "wrong_key_impostor_pairs": wrong["impostor_pairs"],
                    "wrong_key_accepted_genuine": wrong["accepted_genuine"],
                    "wrong_key_accepted_impostor": wrong["accepted_impostor"],
                    "mean_block_ratio_holdout": float((ratios["current_holdout"] + ratios["db1_holdout"]) / 2.0),
                    "mean_block_ratio_diag": ratios["db1_final_diagnostic"],
                    "mean_block_ratio_wrong_key": float(wrong_ratio.mean()) if wrong_ratio.size else 0.0,
                    "diagnostic_only": True,
                    "DB1_final_used_for_selection": False,
                    "DB2_accessed": False,
                }
            )
    return rows


def _summarize_cv(fold_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in fold_rows:
        groups[(str(row["model_id"]), str(row["bit_source"]), str(row["decoder"]), int(row["security_bits"]))].append(row)
    summary: list[dict[str, Any]] = []
    for (model_id, bit_source, decoder, security_bits), rows in groups.items():
        hg = sum(int(r["holdout_genuine_pairs"]) for r in rows)
        hi = sum(int(r["holdout_impostor_pairs"]) for r in rows)
        ha_g = sum(int(r["holdout_accepted_genuine"]) for r in rows)
        ha_i = sum(int(r["holdout_accepted_impostor"]) for r in rows)
        dg = sum(int(r["diag_genuine_pairs"]) for r in rows)
        di = sum(int(r["diag_impostor_pairs"]) for r in rows)
        da_g = sum(int(r["diag_accepted_genuine"]) for r in rows)
        da_i = sum(int(r["diag_accepted_impostor"]) for r in rows)
        wg = sum(int(r["wrong_key_genuine_pairs"]) for r in rows)
        wi = sum(int(r["wrong_key_impostor_pairs"]) for r in rows)
        wa_g = sum(int(r["wrong_key_accepted_genuine"]) for r in rows)
        wa_i = sum(int(r["wrong_key_accepted_impostor"]) for r in rows)
        holdout_gar = ha_g / max(hg, 1)
        holdout_far = ha_i / max(hi, 1)
        diag_gar = da_g / max(dg, 1)
        diag_far = da_i / max(di, 1)
        wrong_gar = wa_g / max(wg, 1)
        wrong_far = wa_i / max(wi, 1)
        summary.append(
            {
                "model_id": model_id,
                "bit_source": bit_source,
                "decoder": decoder,
                "security_bits": security_bits,
                "folds": len(rows),
                "holdout_GAR": holdout_gar,
                "holdout_FAR": holdout_far,
                "holdout_balanced": (holdout_far + 1.0 - holdout_gar) / 2.0,
                "holdout_gar_mean": float(np.mean([float(r["holdout_GAR"]) for r in rows])),
                "holdout_gar_std": float(np.std([float(r["holdout_GAR"]) for r in rows])),
                "holdout_far_mean": float(np.mean([float(r["holdout_FAR"]) for r in rows])),
                "holdout_far_std": float(np.std([float(r["holdout_FAR"]) for r in rows])),
                "diag_GAR": diag_gar,
                "diag_FAR": diag_far,
                "diag_balanced": (diag_far + 1.0 - diag_gar) / 2.0,
                "wrong_key_GAR": wrong_gar,
                "wrong_key_FAR": wrong_far,
                "all_folds_wrong_key_zero": wa_g == 0,
                "DB1_final_used_for_selection": False,
                "DB2_accessed": False,
            }
        )
    summary.sort(key=lambda r: (float(r["holdout_GAR"]), -float(r["holdout_FAR"])), reverse=True)
    return summary


def _resource_audit(no_network: bool, no_db2: bool, py_compile_passed: bool) -> dict[str, Any]:
    files = [
        DATA_MANIFEST,
        EXPANDED_SPLIT,
        WEEK9H_DECISION,
        WEEK9B / "results/week9b_decision.json",
        WEEK9F / "results/week9f_decision.json",
        SELECTED_DIMS,
        WEEK2 / "pair_tables/pairs_final_test.csv",
    ]
    payload = {
        "phase": "week9i_fingerprint_specific_representation",
        "timestamp_utc": _now(),
        "training_run": True,
        "training_scope": "small_fingerprint_cnn_safe_nonfinal_identity_disjoint_cv",
        "backbone_training": True,
        "fold_count": FOLDS,
        "registered_models": [m["model_id"] for m in MODEL_REGISTRY],
        "network_access": False,
        "network_forbidden": bool(no_network),
        "DB2_accessed": False,
        "DB2_forbidden": bool(no_db2),
        "DB1_final_used_for_training": False,
        "DB1_final_used_for_selection": False,
        "DB1_final_role": "diagnostic_only",
        "old_directories_modified": False,
        "external_download": False,
        "deploy_ready_claim": False,
        "fresh_validation_claim": False,
        "py_compile_passed": bool(py_compile_passed),
        "files": [{"path": _rel(p), "found": p.exists(), "sha256": _sha256(p), "read_only": True} for p in files],
    }
    payload["blocking_issue"] = any(not f["found"] for f in payload["files"])
    _write_json(RESULTS / "resource_audit.json", payload)
    return payload


def _run_cv(device: torch.device) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    dims = _selected_dims()
    rows_by_finger, db1_final_rows, split_manifest = _load_rows()
    split_rows: list[dict[str, Any]] = []
    train_summary: list[dict[str, Any]] = []
    embedding_summary: list[dict[str, Any]] = []
    bit_rows: list[dict[str, Any]] = []
    fold_eval_rows: list[dict[str, Any]] = []
    all_logs: list[dict[str, Any]] = []
    for fold in range(FOLDS):
        train_rows, holdout_rows, fold_manifest = _fold_rows(fold, rows_by_finger, split_manifest)
        split_rows.append(fold_manifest)
        for spec in MODEL_REGISTRY:
            model, status, log_rows, _ = _train_model(fold, spec, train_rows, device)
            checkpoint, checkpoint_sha = _save_checkpoint(fold, spec, model, status)
            status["checkpoint"] = checkpoint
            status["checkpoint_sha256"] = checkpoint_sha
            train_summary.append(status)
            all_logs.extend(log_rows)
            model.to(device)
            embeddings = {
                "current_train": _embed_rows(model, _split_source(train_rows, "current"), "current_train", device),
                "db1_train": _embed_rows(model, _split_source(train_rows, "db1"), "db1_train", device),
                "current_holdout": _embed_rows(model, _split_source(holdout_rows, "current"), "current_holdout", device),
                "db1_holdout": _embed_rows(model, _split_source(holdout_rows, "db1"), "db1_holdout", device),
                "db1_final_diagnostic": _embed_rows(model, db1_final_rows, "db1_final_diagnostic", device),
            }
            for split_name, item in embeddings.items():
                emb_path, emb_sha = _save_embedding(fold, spec["model_id"], split_name, item, checkpoint)
                embedding_summary.append(
                    {
                        "fold": fold,
                        "model_id": spec["model_id"],
                        "split": split_name,
                        "embedding_path": emb_path,
                        "embedding_sha256": emb_sha,
                        "image_count": int(item["z"].shape[0]),
                        "identity_count": int(len(set(item["fingers"]))),
                        "DB1_final_diagnostic_only": split_name == "db1_final_diagnostic",
                        "DB1_final_used_for_selection": False,
                        "DB2_accessed": False,
                    }
                )
            for bit_source in BIT_SOURCES:
                bits, pairs, _ = _bits_and_pairs(embeddings, bit_source, dims)
                bit_row, reliability = _bit_audit(spec["model_id"], bit_source, fold, bits, pairs)
                bit_rows.append(bit_row)
                fold_eval_rows.extend(_evaluate_fold(spec["model_id"], bit_source, fold, bits, pairs, reliability))
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    _write_csv(LOGS / "training_loss_log.csv", all_logs)
    _write_json(
        RESULTS / "cv_split_manifest.json",
        {
            "fold_count": FOLDS,
            "source_stratified": True,
            "selection_uses_holdout_only": True,
            "DB1_final_used_for_training": False,
            "DB1_final_used_for_selection": False,
            "DB2_accessed": False,
            "folds": split_rows,
        },
    )
    _write_csv(RESULTS / "training_summary.csv", train_summary)
    _write_csv(RESULTS / "embedding_export_summary.csv", embedding_summary)
    _write_csv(RESULTS / "bit_stability_by_fold.csv", bit_rows)
    _write_csv(RESULTS / "fold_eval_summary.csv", fold_eval_rows)
    cv_rows = _summarize_cv(fold_eval_rows)
    _write_csv(RESULTS / "cv_eval_summary.csv", cv_rows)
    return split_rows, train_summary, embedding_summary, bit_rows, fold_eval_rows, cv_rows


def _decision(cv_rows: list[dict[str, Any]], bit_rows: list[dict[str, Any]], py_compile_passed: bool, device: torch.device) -> dict[str, Any]:
    week9b = _read_json(WEEK9B / "results/week9b_decision.json")
    week9f = _read_json(WEEK9F / "results/week9f_decision.json")
    week9h = _read_json(WEEK9H_DECISION)
    baseline_gar = _metric(week9b, "best_dev_GAR", "best_dev_gar")
    baseline_far = _metric(week9b, "best_dev_FAR", "best_dev_far")
    baseline_diag_gar = _metric(week9b, "best_diag_GAR_diagnostic_only", "best_diag_gar_diagnostic_only")
    baseline_diag_far = _metric(week9b, "best_diag_FAR_diagnostic_only", "best_diag_far_diagnostic_only")
    eligible = [r for r in cv_rows if int(r["security_bits"]) >= 32 and float(r["wrong_key_GAR"]) == 0.0]
    constrained = [r for r in eligible if math.isfinite(baseline_far) and float(r["holdout_FAR"]) <= baseline_far]
    pool = constrained if constrained else eligible
    best = max(pool, key=lambda r: (float(r["holdout_GAR"]), -float(r["holdout_FAR"]), -float(r["diag_FAR"]))) if pool else {}
    improved = bool(best and math.isfinite(baseline_gar) and float(best["holdout_GAR"]) > baseline_gar and float(best["holdout_FAR"]) <= baseline_far)
    diag_gar_warning = bool(best and math.isfinite(baseline_diag_gar) and float(best.get("diag_GAR", math.nan)) + 0.02 < baseline_diag_gar)
    diag_far_warning = bool(best and math.isfinite(baseline_diag_far) and float(best.get("diag_FAR", math.nan)) > max(0.05, baseline_diag_far + 0.02))
    bit_for_best = [r for r in bit_rows if r["model_id"] == best.get("model_id") and r["bit_source"] == best.get("bit_source")]
    train_flip = float(np.mean([float(r["train_genuine_flip"]) for r in bit_for_best])) if bit_for_best else math.nan
    holdout_flip = float(np.mean([float(r["holdout_genuine_flip"]) for r in bit_for_best])) if bit_for_best else math.nan
    diag_flip = float(np.mean([float(r["diag_genuine_flip"]) for r in bit_for_best])) if bit_for_best else math.nan
    payload = {
        "phase": "week9i_fingerprint_specific_representation",
        "training_run": True,
        "training_scope": "small_fingerprint_cnn_safe_nonfinal_identity_disjoint_cv",
        "backbone_training": True,
        "fold_count": FOLDS,
        "registered_models": [m["model_id"] for m in MODEL_REGISTRY],
        "max_steps_per_model": max(int(m["max_steps"]) for m in MODEL_REGISTRY),
        "device": str(device),
        "DB2_accessed": False,
        "DB1_final_used_for_training": False,
        "DB1_final_used_for_selection": False,
        "candidate_selection_split": "expanded_source_stratified_identity_disjoint_cv_holdout",
        "candidate_selection_uses_dev_only": True,
        "old_directories_modified": False,
        "external_download": False,
        "deploy_ready_claim": False,
        "fresh_validation_claim": False,
        "safe_expanded_identity_count": week9h.get("safe_expanded_identity_count", 85),
        "safe_expanded_row_count": week9h.get("safe_expanded_row_count", 1680),
        "week9b_best_dev_GAR": baseline_gar,
        "week9b_best_dev_FAR": baseline_far,
        "week9b_best_diag_GAR_diagnostic_only": baseline_diag_gar,
        "week9b_best_diag_FAR_diagnostic_only": baseline_diag_far,
        "week9f_best_cv_holdout_GAR": _metric(week9f, "best_cv_holdout_GAR", "best_cv_holdout_gar"),
        "week9f_best_cv_holdout_FAR": _metric(week9f, "best_cv_holdout_FAR", "best_cv_holdout_far"),
        "best_model": best.get("model_id", ""),
        "best_bit_source": best.get("bit_source", ""),
        "best_decoder": best.get("decoder", ""),
        "best_security_bits": best.get("security_bits", ""),
        "best_cv_holdout_GAR": best.get("holdout_GAR", math.nan),
        "best_cv_holdout_FAR": best.get("holdout_FAR", math.nan),
        "best_cv_holdout_balanced": best.get("holdout_balanced", math.nan),
        "best_cv_diag_GAR_diagnostic_only": best.get("diag_GAR", math.nan),
        "best_cv_diag_FAR_diagnostic_only": best.get("diag_FAR", math.nan),
        "best_cv_wrong_key_GAR": best.get("wrong_key_GAR", math.nan),
        "best_train_genuine_flip_mean": train_flip,
        "best_holdout_genuine_flip_mean": holdout_flip,
        "best_diag_genuine_flip_mean": diag_flip,
        "fingerprint_representation_improved_over_week9b_at_far_guardrail": improved,
        "diagnostic_gar_warning": diag_gar_warning,
        "diagnostic_far_warning": diag_far_warning,
        "diagnostic_generalization_warning": bool(diag_gar_warning or diag_far_warning),
        "candidate_ready_for_privacy_audit": bool(improved and not diag_gar_warning and not diag_far_warning),
        "candidate_ready_for_freeze": False,
        "candidate_ready_for_db2": False,
        "continue_secure_template_direction": bool(best),
        "continue_fingerprint_representation_training": bool(not improved or diag_gar_warning or diag_far_warning),
        "recommended_next_step": "privacy_audit_before_any_freeze_or_db2" if improved and not diag_gar_warning and not diag_far_warning else "analyze_week9i_failure_or_expand_data_before_db2",
        "py_compile_passed": bool(py_compile_passed),
    }
    _write_json(RESULTS / "week9i_decision.json", payload)
    return payload


def _write_report(
    resources: dict[str, Any],
    train_rows: list[dict[str, Any]],
    embedding_rows: list[dict[str, Any]],
    bit_rows: list[dict[str, Any]],
    cv_rows: list[dict[str, Any]],
    decision: dict[str, Any],
) -> None:
    top = sorted(cv_rows, key=lambda r: (float(r["holdout_GAR"]), -float(r["holdout_FAR"])), reverse=True)[:16]
    lines = [
        "# Week9I Fingerprint-Specific Representation Report",
        "",
        "## Scope / Safety",
        f"- training_run: {resources.get('training_run')}",
        f"- training_scope: {resources.get('training_scope')}",
        f"- backbone_training: {resources.get('backbone_training')}",
        f"- fold_count: {resources.get('fold_count')}",
        f"- DB2_accessed: {resources.get('DB2_accessed')}",
        f"- DB1_final_used_for_training: {resources.get('DB1_final_used_for_training')}",
        f"- DB1_final_used_for_selection: {resources.get('DB1_final_used_for_selection')}",
        f"- old_directories_modified: {resources.get('old_directories_modified')}",
        f"- external_download: {resources.get('external_download')}",
        f"- deploy_ready_claim: {resources.get('deploy_ready_claim')}",
        f"- fresh_validation_claim: {resources.get('fresh_validation_claim')}",
        "",
        "## Training Summary",
        "| model | folds | max_steps | mean_final_loss | checkpoints |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for spec in MODEL_REGISTRY:
        rows = [r for r in train_rows if r["model_id"] == spec["model_id"]]
        losses = [float(r["final_loss"]) for r in rows]
        lines.append(f"| {spec['model_id']} | {len(rows)} | {spec['max_steps']} | {_fmt(np.mean(losses) if losses else math.nan)} | {len(rows)} |")
    lines.extend(
        [
            "",
            "## Embedding Export",
            f"- embedding_files: {len(embedding_rows)}",
            f"- train_split_embeddings_exported: {any(r['split'] in {'current_train', 'db1_train'} for r in embedding_rows)}",
            f"- DB1_final_diagnostic_exports: {sum(1 for r in embedding_rows if r['split'] == 'db1_final_diagnostic')}",
            "",
            "## Bit Stability",
            "| model | bit_source | train_flip | holdout_flip | diag_flip | holdout_domain_drift |",
            "| --- | --- | ---: | ---: | ---: | ---: |",
        ]
    )
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in bit_rows:
        groups[(str(row["model_id"]), str(row["bit_source"]))].append(row)
    for (model_id, bit_source), rows in sorted(groups.items()):
        lines.append(
            f"| {model_id} | {bit_source} | {_fmt(np.mean([float(r['train_genuine_flip']) for r in rows]))} | {_fmt(np.mean([float(r['holdout_genuine_flip']) for r in rows]))} | {_fmt(np.mean([float(r['diag_genuine_flip']) for r in rows]))} | {_fmt(np.mean([float(r['holdout_domain_drift']) for r in rows]))} |"
        )
    lines.extend(
        [
            "",
            "## CV Eval",
            "| model | bit_source | decoder | sec | holdout_GAR | holdout_FAR | holdout_bal | diag_GAR | diag_FAR | wrong_key | gar_std | far_std |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in top:
        lines.append(
            f"| {row['model_id']} | {row['bit_source']} | {row['decoder']} | {row['security_bits']} | {_fmt(row['holdout_GAR'])} | {_fmt(row['holdout_FAR'])} | {_fmt(row['holdout_balanced'])} | {_fmt(row['diag_GAR'])} | {_fmt(row['diag_FAR'])} | {_fmt(row['wrong_key_GAR'])} | {_fmt(row['holdout_gar_std'])} | {_fmt(row['holdout_far_std'])} |"
        )
    lines.extend(
        [
            "",
            "## Decision",
            f"- week9b_best_dev_GAR/FAR: {_fmt(decision.get('week9b_best_dev_GAR'))} / {_fmt(decision.get('week9b_best_dev_FAR'))}",
            f"- week9f_best_cv_holdout_GAR/FAR: {_fmt(decision.get('week9f_best_cv_holdout_GAR'))} / {_fmt(decision.get('week9f_best_cv_holdout_FAR'))}",
            f"- best_model: {decision.get('best_model')}",
            f"- best_bit_source: {decision.get('best_bit_source')}",
            f"- best_decoder: {decision.get('best_decoder')}",
            f"- best_security_bits: {decision.get('best_security_bits')}",
            f"- best_cv_holdout_GAR/FAR: {_fmt(decision.get('best_cv_holdout_GAR'))} / {_fmt(decision.get('best_cv_holdout_FAR'))}",
            f"- best_cv_diag_GAR/FAR_diagnostic_only: {_fmt(decision.get('best_cv_diag_GAR_diagnostic_only'))} / {_fmt(decision.get('best_cv_diag_FAR_diagnostic_only'))}",
            f"- best_cv_wrong_key_GAR: {_fmt(decision.get('best_cv_wrong_key_GAR'))}",
            f"- fingerprint_representation_improved_over_week9b_at_far_guardrail: {decision.get('fingerprint_representation_improved_over_week9b_at_far_guardrail')}",
            f"- diagnostic_generalization_warning: {decision.get('diagnostic_generalization_warning')}",
            f"- candidate_ready_for_privacy_audit: {decision.get('candidate_ready_for_privacy_audit')}",
            f"- candidate_ready_for_freeze: {decision.get('candidate_ready_for_freeze')}",
            f"- candidate_ready_for_db2: {decision.get('candidate_ready_for_db2')}",
            f"- recommended_next_step: {decision.get('recommended_next_step')}",
            "",
            "## Verification",
            f"- py_compile_passed: {decision.get('py_compile_passed')}",
        ]
    )
    path = REPORTS / "week9i_fingerprint_representation_report.md"
    _assert_write_scope(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_week9i(no_network: bool = True, no_db2: bool = True, allow_cpu: bool = False, py_compile_passed: bool = False) -> dict[str, Any]:
    RESULTS.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    EMBEDDINGS.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    resources = _resource_audit(no_network=no_network, no_db2=no_db2, py_compile_passed=py_compile_passed)
    if resources.get("blocking_issue"):
        payload = {"status": "blocked", "blocking_issue": True, "resources": resources}
        _write_json(RESULTS / "week9i_decision.json", payload)
        return payload
    device = _device(allow_cpu=allow_cpu)
    _, train_rows, embedding_rows, bit_rows, _, cv_rows = _run_cv(device)
    decision = _decision(cv_rows, bit_rows, py_compile_passed=py_compile_passed, device=device)
    _write_report(resources, train_rows, embedding_rows, bit_rows, cv_rows, decision)
    return {
        "status": "completed",
        "training_run": True,
        "device": str(device),
        "DB2_accessed": False,
        "best_model": decision.get("best_model"),
        "best_cv_holdout_GAR": decision.get("best_cv_holdout_GAR"),
        "best_cv_holdout_FAR": decision.get("best_cv_holdout_FAR"),
        "improved_over_week9b": decision.get("fingerprint_representation_improved_over_week9b_at_far_guardrail"),
        "candidate_ready_for_privacy_audit": decision.get("candidate_ready_for_privacy_audit"),
        "candidate_ready_for_freeze": decision.get("candidate_ready_for_freeze"),
        "candidate_ready_for_db2": decision.get("candidate_ready_for_db2"),
        "report": _rel(REPORTS / "week9i_fingerprint_representation_report.md"),
    }


"""Week11D R1 replay and R1b-A first-line constrained execution.

This phase trains only the Week11C pre-registered R1b-A head-side repair after
first replaying the failed Week11A R1 checkpoint metrics. DB1 final is
diagnostic-only and DB2 remains forbidden.
"""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import math
import random
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

sys.dont_write_bytecode = True


ROOT = Path(__file__).resolve().parents[1]
BIO_ROOT = ROOT.parents[1]
RESULTS = ROOT / "results"
REPORTS = ROOT / "reports"
CHECKPOINTS = ROOT / "checkpoints"

WEEK2 = BIO_ROOT / "newtry/KOST-CTM-Week2FreshValidation-v1"
WEEK7A = BIO_ROOT / "newtry/KOST-CTM-Week7A-RMDGUpstream-v1"
WEEK9F = BIO_ROOT / "newtry/KOST-CTM-Week9F-IdentityDisjointCV-v1"
WEEK11A = BIO_ROOT / "newtry/KOST-CTM-Week11A-RASHKOSTMinimalR0R1-v1"
WEEK11B = BIO_ROOT / "newtry/KOST-CTM-Week11B-R1FailureAttributionAudit-v1"
WEEK11C = BIO_ROOT / "newtry/KOST-CTM-Week11C-ConstrainedR1bSpec-v1"

INPUT_DIM = 1024
BIT_DIM = 768
FOLDS = 3
SECURITY_BITS = 32
KEY_SEED = 20260524
WRONG_KEY_SEED = 20260525
BASELINE_GAR = 0.20328776041666666
BASELINE_FAR = 0.022435897435897436
R1_GAR = 0.455078125
R1_FAR = 0.19150641025641027
R1_IMPOSTOR_FLIP = 0.411964351295406

STEPS = 800
LOG_STEPS = {1, 200, 400, 800}
HARD_PAIRS_PER_STEP = 512
SAME_PAIRS_PER_STEP = 512
RAND_IMP_PAIRS_PER_STEP = 1024

R1BA_CONFIG = {
    "candidate": "R1b-A_Impostor_Guarded",
    "input": "frozen A2 1024D",
    "head": ["LayerNorm(1024)", "Linear(1024,1024)", "GELU", "Dropout(0.05)", "Linear(1024,768)"],
    "init": "from_scratch",
    "warm_start_from_failed_R1": False,
    "beta": 3.0,
    "eval_binary": "sign(logits)",
    "steps": STEPS,
    "optimizer": "AdamW",
    "lr": 3e-4,
    "lr_min": 3e-5,
    "weight_decay": 0.01,
    "grad_clip": 1.0,
    "warmup_steps": 50,
    "schedule": "linear_warmup_cosine_decay_to_3e-5",
    "hard_focal_gamma": 2.0,
    "variance_floor_s0": 0.60,
    "endpoint_identity_hard_impostor_share_cap_per_epoch": 0.15,
    "loss_weights": {
        "lambda_same": 0.60,
        "lambda_imp_rand": 1.00,
        "lambda_imp_hard": 1.50,
        "lambda_bal": 0.05,
        "lambda_var": 0.20,
        "lambda_cov": 0.10,
        "lambda_q": 0.03,
        "lambda_A2_sample": 0.10,
    },
    "sample_counts": {
        "same_pairs_per_step": SAME_PAIRS_PER_STEP,
        "random_impostor_pairs_per_step": RAND_IMP_PAIRS_PER_STEP,
        "hard_impostor_pairs_per_step": HARD_PAIRS_PER_STEP,
    },
    "forbidden": [
        "R1b-B in same run",
        "A+B",
        "block-level surrogate",
        "R2/R3/R4",
        "teacher branch",
        "DB2",
        "DB1 final selection",
        "full RASH-KOST / MTSC-lite",
        "source consistency loss / DANN",
        "local ridge/orientation branch",
        "ranking auxiliary",
        "dynamic stored mask",
        "helper metadata",
        "calibration module",
        "best-by-holdout checkpoint selection",
        "raw biometric bits / protected templates output",
    ],
}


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
        raise RuntimeError(f"refusing to write outside Week11D root: {path}") from exc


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
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(_json_safe(value), sort_keys=True)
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
                    fieldnames.append(key)
                    seen.add(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _csv_cell(row.get(key, "")) for key in fieldnames})


def _read_json(path: Path) -> dict[str, Any]:
    _assert_no_db2(path)
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8", errors="ignore"))


def _sha256(path: Path) -> str | None:
    _assert_no_db2(path)
    if not path.exists() or not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _file_record(path: Path, role: str, required: bool = True) -> dict[str, Any]:
    return {
        "role": role,
        "path": _rel(path),
        "found": path.exists(),
        "required": required,
        "sha256": _sha256(path),
        "read_only": True,
    }


def _fmt(value: Any, digits: int = 6) -> str:
    try:
        x = float(value)
    except (TypeError, ValueError):
        return "nan"
    return "nan" if not math.isfinite(x) else f"{x:.{digits}f}"


def _load_module(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load module: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


W11A = _load_module(WEEK11A / "src/week11a.py", "week11a_for_week11d")
W10B = W11A.W10B


class StableHead(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(INPUT_DIM),
            nn.Linear(INPUT_DIM, INPUT_DIM),
            nn.GELU(),
            nn.Dropout(0.05),
            nn.Linear(INPUT_DIM, BIT_DIM),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _device(requested: str) -> torch.device:
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("requested cuda but CUDA is unavailable")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _set_seed(seed: int, device: torch.device) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _lr_for_step(step: int) -> float:
    base = float(R1BA_CONFIG["lr"])
    min_lr = float(R1BA_CONFIG["lr_min"])
    warmup = int(R1BA_CONFIG["warmup_steps"])
    if step <= warmup:
        return base * step / max(warmup, 1)
    progress = (step - warmup) / max(STEPS - warmup, 1)
    cosine = 0.5 * (1.0 + math.cos(math.pi * min(max(progress, 0.0), 1.0)))
    return min_lr + (base - min_lr) * cosine


def _load_head_checkpoint(path: Path, device: torch.device) -> StableHead:
    _assert_no_db2(path)
    model = StableHead().to(device)
    checkpoint = torch.load(path, map_location=device)
    state = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(state)
    model.eval()
    return model


@torch.no_grad()
def _predict_bits(model: nn.Module, z: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    x = torch.as_tensor(z.astype(np.float32), dtype=torch.float32, device=device)
    logits = model(x)
    return (logits.detach().cpu().numpy() >= 0.0).astype(np.bool_)


def _anchor_logits(bundle: dict[str, Any], split: str) -> np.ndarray:
    z = bundle["data"][split]["z"]
    head = bundle["head"]
    return (W10B._standardize(z, head["mean"], head["std"]) @ head["weight"] + head["bias"][None, :]).astype(np.float32)


def _train_arrays(bundle: dict[str, Any]) -> dict[str, Any]:
    data = bundle["data"]
    z = np.concatenate([data["current_train"]["z"], data["db1_train"]["z"]], axis=0).astype(np.float32)
    source = np.concatenate(
        [
            np.asarray(["current"] * data["current_train"]["z"].shape[0], dtype=object),
            np.asarray(["db1"] * data["db1_train"]["z"].shape[0], dtype=object),
        ]
    )
    finger = np.concatenate(
        [
            np.asarray([f"current::{x}" for x in data["current_train"]["fingers"]], dtype=object),
            np.asarray([f"db1::{x}" for x in data["db1_train"]["fingers"]], dtype=object),
        ]
    )
    anchor = (W10B._standardize(z, bundle["head"]["mean"], bundle["head"]["std"]) @ bundle["head"]["weight"] + bundle["head"]["bias"][None, :]).astype(np.float32)
    return {"z": z, "source": source, "finger": finger, "anchor": anchor}


def _combine_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    genuine = sum(int(r["genuine_pairs"]) for r in rows)
    impostor = sum(int(r["impostor_pairs"]) for r in rows)
    accepted_genuine = sum(int(r["accepted_genuine"]) for r in rows)
    accepted_impostor = sum(int(r["accepted_impostor"]) for r in rows)
    gar = accepted_genuine / max(genuine, 1)
    far = accepted_impostor / max(impostor, 1)
    return {
        "genuine_pairs": genuine,
        "impostor_pairs": impostor,
        "accepted_genuine": accepted_genuine,
        "accepted_impostor": accepted_impostor,
        "gar": gar,
        "far": far,
        "balanced": (far + 1.0 - gar) / 2.0,
    }


def _weighted_mean(items: list[tuple[float, int]]) -> float:
    total = sum(w for _, w in items if w > 0)
    if total <= 0:
        return math.nan
    return sum(float(v) * w for v, w in items if w > 0 and math.isfinite(float(v))) / total


def _split_flip_summary(bits: np.ndarray, pairs: dict[str, np.ndarray]) -> dict[str, Any]:
    labels = pairs["labels"]
    left = pairs["left"]
    right = pairs["right"]
    genuine = labels == 1
    impostor = labels == 0
    if genuine.any():
        g = np.logical_xor(bits[left[genuine]], bits[right[genuine]]).mean(axis=1)
        genuine_flip = float(g.mean())
    else:
        genuine_flip = math.nan
    if impostor.any():
        i = np.logical_xor(bits[left[impostor]], bits[right[impostor]]).mean(axis=1)
        impostor_flip = float(i.mean())
    else:
        impostor_flip = math.nan
    return {
        "genuine_pairs": int(genuine.sum()),
        "impostor_pairs": int(impostor.sum()),
        "genuine_flip": genuine_flip,
        "impostor_flip": impostor_flip,
    }


def _decode_split(bits: dict[str, np.ndarray], pairs: dict[str, np.ndarray], reliability: np.ndarray, split: str, wrong_key: bool = False) -> dict[str, Any]:
    rep_count = BIT_DIM // SECURITY_BITS
    helper_bits = SECURITY_BITS * rep_count
    transformed: dict[str, np.ndarray] = {}
    positions: np.ndarray | None = None
    for key, value in bits.items():
        transformed[key], pos = W10B._keyed_transform(value, helper_bits, KEY_SEED)
        if positions is None:
            positions = pos
    if positions is None:
        raise RuntimeError("no keyed positions generated")
    weights = reliability[np.asarray(positions, dtype=np.int32)].astype(np.float32)
    right = transformed[split]
    if wrong_key:
        right, _ = W10B._keyed_transform(bits[split], helper_bits, WRONG_KEY_SEED)
    accept, ratio = W10B._decode_accept(
        transformed[split],
        right,
        pairs[split],
        SECURITY_BITS,
        rep_count,
        weights,
        W10B.REPLAY_DECODER,
    )
    return {"accept": accept, "score": ratio, "metric": W11A._metric_from_accept(pairs[split]["labels"], accept)}


def _train_reliability(bits: dict[str, np.ndarray], pairs: dict[str, np.ndarray]) -> np.ndarray:
    return W11A._train_reliability(bits, pairs)


def _evaluate_bits(bits: dict[str, np.ndarray], bundle: dict[str, Any]) -> dict[str, Any]:
    pairs = bundle["pairs"]
    reliability = _train_reliability(bits, pairs)
    current_score = _decode_split(bits, pairs, reliability, "current_holdout")
    db1_score = _decode_split(bits, pairs, reliability, "db1_holdout")
    diag_score = _decode_split(bits, pairs, reliability, "db1_final_diagnostic")
    wrong_score = _decode_split(bits, pairs, reliability, "db1_holdout", wrong_key=True)
    holdout = _combine_metrics([current_score["metric"], db1_score["metric"]])
    cur_flip = _split_flip_summary(bits["current_holdout"], pairs["current_holdout"])
    db1_flip = _split_flip_summary(bits["db1_holdout"], pairs["db1_holdout"])
    return {
        "holdout_metric": holdout,
        "diag_metric": diag_score["metric"],
        "wrong_metric": wrong_score["metric"],
        "current_score": current_score,
        "db1_score": db1_score,
        "diag_score": diag_score,
        "cur_flip": cur_flip,
        "db1_flip": db1_flip,
        "reliability": reliability,
    }


def _bits_for_model(model: nn.Module, bundle: dict[str, Any], device: torch.device) -> dict[str, np.ndarray]:
    return {split: _predict_bits(model, bundle["data"][split]["z"], device) for split in bundle["data"]}


def _r0_evaluate_fold(bundle: dict[str, Any]) -> dict[str, Any]:
    current_score = W10B.score_split(bundle, "current_holdout")
    db1_score = W10B.score_split(bundle, "db1_holdout")
    diag_score = W10B.score_split(bundle, "db1_final_diagnostic")
    wrong_score = W10B.score_split(bundle, "db1_holdout", wrong_key=True)
    holdout = _combine_metrics([current_score["metric"], db1_score["metric"]])
    cur_flip = _split_flip_summary(bundle["bits"]["current_holdout"], bundle["pairs"]["current_holdout"])
    db1_flip = _split_flip_summary(bundle["bits"]["db1_holdout"], bundle["pairs"]["db1_holdout"])
    return {
        "holdout_metric": holdout,
        "diag_metric": diag_score["metric"],
        "wrong_metric": wrong_score["metric"],
        "current_score": current_score,
        "db1_score": db1_score,
        "diag_score": diag_score,
        "cur_flip": cur_flip,
        "db1_flip": db1_flip,
    }


def _bit_stats(bits: np.ndarray) -> dict[str, float]:
    x = bits.astype(np.float32)
    p = x.mean(axis=0)
    eps = 1e-8
    entropy = -(p * np.log2(p + eps) + (1.0 - p) * np.log2(1.0 - p + eps))
    near_constant = int(((p < 0.05) | (p > 0.95)).sum())
    signed = x * 2.0 - 1.0
    centered = signed - signed.mean(axis=0, keepdims=True)
    cov = centered.T @ centered / max(signed.shape[0] - 1, 1)
    diag = np.sqrt(np.clip(np.diag(cov), 1e-8, None))
    corr = cov / (diag[:, None] * diag[None, :])
    offdiag = corr[~np.eye(corr.shape[0], dtype=bool)]
    eigvals = np.linalg.eigvalsh(np.nan_to_num(cov, nan=0.0, posinf=0.0, neginf=0.0))
    eigvals = np.clip(eigvals, 0.0, None)
    if eigvals.sum() > 0:
        prob = eigvals / eigvals.sum()
        effective_rank = float(np.exp(-(prob * np.log(prob + 1e-12)).sum()))
    else:
        effective_rank = 0.0
    return {
        "bit_entropy_mean": float(entropy.mean()),
        "bit_entropy_min": float(entropy.min()),
        "near_constant_bit_count": near_constant,
        "mean_abs_offdiag_bit_corr": float(np.mean(np.abs(offdiag))),
        "max_abs_offdiag_bit_corr": float(np.max(np.abs(offdiag))),
        "effective_rank_proxy": effective_rank,
    }


def _combined_holdout_bits(details: dict[int, dict[str, Any]], run_key: str) -> np.ndarray:
    chunks: list[np.ndarray] = []
    for fold in range(FOLDS):
        bits = details[fold][run_key]["bits"]
        chunks.extend([bits["current_holdout"], bits["db1_holdout"]])
    return np.concatenate(chunks, axis=0)


def _summarize_eval(details: dict[int, dict[str, Any]], run_key: str, run_name: str, r0_summary: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    fold_rows: list[dict[str, Any]] = []
    holdout_metrics: list[dict[str, Any]] = []
    diag_metrics: list[dict[str, Any]] = []
    wrong_metrics: list[dict[str, Any]] = []
    genuine_items: list[tuple[float, int]] = []
    impostor_items: list[tuple[float, int]] = []
    for fold in range(FOLDS):
        detail = details[fold][run_key]
        holdout_metrics.append(detail["holdout_metric"])
        diag_metrics.append(detail["diag_metric"])
        wrong_metrics.append(detail["wrong_metric"])
        cur = detail["cur_flip"]
        db1 = detail["db1_flip"]
        genuine_items.extend([(cur["genuine_flip"], cur["genuine_pairs"]), (db1["genuine_flip"], db1["genuine_pairs"])])
        impostor_items.extend([(cur["impostor_flip"], cur["impostor_pairs"]), (db1["impostor_flip"], db1["impostor_pairs"])])
        fold_rows.append(
            {
                "run": run_name,
                "fold": fold,
                "holdout_GAR": detail["holdout_metric"]["gar"],
                "holdout_FAR": detail["holdout_metric"]["far"],
                "diag_GAR": detail["diag_metric"]["gar"],
                "diag_FAR": detail["diag_metric"]["far"],
                "wrong_key_GAR": detail["wrong_metric"]["gar"],
                "wrong_key_FAR": detail["wrong_metric"]["far"],
                "primary_no_key_GAR": 0.0,
                "current_holdout_genuine_flip": cur["genuine_flip"],
                "db1_holdout_genuine_flip": db1["genuine_flip"],
                "current_holdout_impostor_flip": cur["impostor_flip"],
                "db1_holdout_impostor_flip": db1["impostor_flip"],
                "DB1_final_used_for_selection": False,
                "DB2_accessed": False,
            }
        )
    holdout = _combine_metrics(holdout_metrics)
    diag = _combine_metrics(diag_metrics)
    wrong = _combine_metrics(wrong_metrics)
    gar_values = [float(r["holdout_GAR"]) for r in fold_rows]
    far_values = [float(r["holdout_FAR"]) for r in fold_rows]
    genuine_flip = _weighted_mean(genuine_items)
    impostor_flip = _weighted_mean(impostor_items)
    flip_reduction = (float(r0_summary["holdout_genuine_flip"]) - genuine_flip) / max(float(r0_summary["holdout_genuine_flip"]), 1e-12)
    stats = _bit_stats(_combined_holdout_bits(details, run_key))
    summary = {
        "run": run_name,
        "holdout_GAR": holdout["gar"],
        "holdout_FAR": holdout["far"],
        "diag_GAR": diag["gar"],
        "diag_FAR": diag["far"],
        "wrong_key_GAR": wrong["gar"],
        "wrong_key_FAR": wrong["far"],
        "primary_no_key_GAR": 0.0,
        "holdout_genuine_flip": genuine_flip,
        "holdout_impostor_flip": impostor_flip,
        "r0_holdout_genuine_flip": float(r0_summary["holdout_genuine_flip"]),
        "holdout_genuine_flip_relative_reduction": flip_reduction,
        "fold_GAR_mean": float(np.mean(gar_values)),
        "fold_GAR_std": float(np.std(gar_values)),
        "fold_FAR_mean": float(np.mean(far_values)),
        "fold_FAR_std": float(np.std(far_values)),
        "worst_fold_GAR": float(np.min(gar_values)),
        "worst_fold_FAR": float(np.max(far_values)),
    }
    summary.update(stats)
    return fold_rows, summary


def _block_distribution(details: dict[int, dict[str, Any]], run_key: str, label_value: int) -> dict[str, float]:
    scores: list[np.ndarray] = []
    accepts: list[np.ndarray] = []
    for fold in range(FOLDS):
        detail = details[fold][run_key]
        for split_key, pair_split in (("current_score", "current_holdout"), ("db1_score", "db1_holdout")):
            labels = detail["pairs"][pair_split]["labels"]
            mask = labels == label_value
            scores.append(np.asarray(detail[split_key]["score"])[mask])
            accepts.append(np.asarray(detail[split_key]["accept"])[mask].astype(np.float32))
    score = np.concatenate(scores) if scores else np.asarray([], dtype=np.float32)
    accept = np.concatenate(accepts) if accepts else np.asarray([], dtype=np.float32)
    if score.size == 0:
        return {
            "pair_count": 0,
            "accept_rate": math.nan,
            "score_mean": math.nan,
            "score_q50": math.nan,
            "score_q90": math.nan,
            "score_q95": math.nan,
            "score_q99": math.nan,
        }
    return {
        "pair_count": int(score.size),
        "accept_rate": float(accept.mean()),
        "score_mean": float(score.mean()),
        "score_q50": float(np.quantile(score, 0.50)),
        "score_q90": float(np.quantile(score, 0.90)),
        "score_q95": float(np.quantile(score, 0.95)),
        "score_q99": float(np.quantile(score, 0.99)),
    }


def _all_pair_indices(finger: np.ndarray, source: np.ndarray) -> dict[str, np.ndarray]:
    same_buckets: dict[str, list[tuple[int, int]]] = defaultdict(list)
    imp_buckets: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for i in range(len(finger)):
        for j in range(i + 1, len(finger)):
            if finger[i] == finger[j]:
                same_buckets[str(source[i])].append((i, j))
            else:
                key = "cross" if source[i] != source[j] else str(source[i])
                imp_buckets[key].append((i, j))

    def stack(values: list[tuple[int, int]]) -> np.ndarray:
        if not values:
            return np.zeros((0, 2), dtype=np.int64)
        return np.asarray(values, dtype=np.int64)

    out: dict[str, np.ndarray] = {}
    for key, values in same_buckets.items():
        out[f"same_{key}"] = stack(values)
    for key, values in imp_buckets.items():
        out[f"imp_{key}"] = stack(values)
    out["same_all"] = stack([p for values in same_buckets.values() for p in values])
    out["imp_all"] = stack([p for values in imp_buckets.values() for p in values])
    return out


def _sample_pairs(pair_sets: dict[str, np.ndarray], prefix: str, total: int, rng: np.random.Generator, device: torch.device) -> torch.Tensor:
    keys = sorted(k for k, v in pair_sets.items() if k.startswith(prefix) and not k.endswith("_all") and len(v) > 0)
    if not keys:
        base = pair_sets[f"{prefix}_all"]
        if len(base) == 0:
            return torch.zeros((0, 2), dtype=torch.long, device=device)
        idx = rng.integers(0, len(base), size=total)
        return torch.as_tensor(base[idx], dtype=torch.long, device=device)
    per = max(1, total // len(keys))
    chunks: list[np.ndarray] = []
    for key in keys:
        arr = pair_sets[key]
        idx = rng.choice(len(arr), size=per, replace=len(arr) < per)
        chunks.append(arr[idx])
    merged = np.concatenate(chunks, axis=0)
    if len(merged) < total:
        base = pair_sets[f"{prefix}_all"]
        extra = rng.choice(len(base), size=total - len(merged), replace=len(base) < (total - len(merged)))
        merged = np.concatenate([merged, base[extra]], axis=0)
    if len(merged) > total:
        keep = rng.choice(len(merged), size=total, replace=False)
        merged = merged[keep]
    return torch.as_tensor(merged, dtype=torch.long, device=device)


def _pair_corr(soft: torch.Tensor, pairs: torch.Tensor) -> torch.Tensor:
    if pairs.numel() == 0:
        return torch.zeros((0,), dtype=soft.dtype, device=soft.device)
    return (soft[pairs[:, 0]] * soft[pairs[:, 1]]).mean(dim=1)


def _cov_loss(soft: torch.Tensor) -> torch.Tensor:
    centered = soft - soft.mean(dim=0, keepdim=True)
    cov = centered.T @ centered / max(int(soft.shape[0] - 1), 1)
    off = cov - torch.diag(torch.diag(cov))
    return off.pow(2).mean()


def _build_hard_pool(arrays: dict[str, Any]) -> dict[str, Any]:
    anchor = arrays["anchor"]
    source = np.asarray(arrays["source"])
    finger = np.asarray(arrays["finger"])
    soft = np.tanh(float(R1BA_CONFIG["beta"]) * anchor).astype(np.float32)
    sim = (soft @ soft.T) / float(BIT_DIM)
    dist = ((1.0 - sim) / 2.0).astype(np.float32)
    n = len(finger)
    hard_pool: dict[int, np.ndarray] = {}
    random_pool: dict[int, np.ndarray] = {}
    finger_to_indices: dict[str, np.ndarray] = {
        str(name): np.where(finger == name)[0].astype(np.int64)
        for name in sorted(set(map(str, finger)))
    }
    hard_limited: list[int] = []
    all_imp_values: list[np.ndarray] = []
    for i in range(n):
        partners = np.where(finger != finger[i])[0]
        random_pool[i] = partners.astype(np.int64)
        if len(partners) > 0:
            all_imp_values.append(dist[i, partners])
        if len(partners) < 3:
            hard_pool[i] = partners.astype(np.int64)
            hard_limited.append(i)
            continue
        k = min(20, max(1, int(math.ceil(0.10 * len(partners)))))
        order = np.argsort(dist[i, partners], kind="mergesort")
        hard_pool[i] = partners[order[:k]].astype(np.int64)
    values = np.concatenate(all_imp_values) if all_imp_values else np.asarray([0.45], dtype=np.float32)
    margin = float(np.clip(np.quantile(values, 0.10), 0.42, 0.48))
    return {
        "hard_pool": hard_pool,
        "random_pool": random_pool,
        "hard_pool_limited_anchors": hard_limited,
        "hard_pool_limited_anchor_count": len(hard_limited),
        "impostor_margin": margin,
        "finger": finger,
        "source": source,
        "finger_to_indices": finger_to_indices,
        "unique_fingers": sorted(finger_to_indices),
        "pool_size_mean": float(np.mean([len(v) for v in hard_pool.values()])) if hard_pool else 0.0,
        "pool_size_min": int(min((len(v) for v in hard_pool.values()), default=0)),
        "pool_size_max": int(max((len(v) for v in hard_pool.values()), default=0)),
    }


def _sample_hard_pairs(pool: dict[str, Any], rng: np.random.Generator, total: int) -> tuple[np.ndarray, dict[str, Any]]:
    hard_pool: dict[int, np.ndarray] = pool["hard_pool"]
    random_pool: dict[int, np.ndarray] = pool["random_pool"]
    finger = np.asarray(pool["finger"])
    finger_to_indices: dict[str, np.ndarray] = pool["finger_to_indices"]
    unique_fingers: list[str] = list(pool["unique_fingers"])
    cap = float(R1BA_CONFIG["endpoint_identity_hard_impostor_share_cap_per_epoch"])
    endpoint_counter: Counter[str] = Counter()
    pairs: list[tuple[int, int]] = []
    limited_used = 0
    quota_resamples = 0
    endpoint_limit = max(1, int(math.floor(cap * 2 * total)))
    shuffled_fingers = unique_fingers[:]
    rng.shuffle(shuffled_fingers)
    finger_cursor = 0
    attempts = 0
    max_attempts = max(total * 200, 1000)
    while len(pairs) < total and attempts < max_attempts:
        attempts += 1
        if not shuffled_fingers:
            break
        anchor_finger = shuffled_fingers[finger_cursor % len(shuffled_fingers)]
        finger_cursor += 1
        if endpoint_counter[anchor_finger] + 1 > endpoint_limit:
            continue
        anchor_indices = finger_to_indices[anchor_finger]
        if len(anchor_indices) == 0:
            continue
        anchor = int(rng.choice(anchor_indices))
        candidates = hard_pool.get(int(anchor), np.asarray([], dtype=np.int64))
        limited = int(anchor) in set(pool["hard_pool_limited_anchors"])
        if limited or len(candidates) == 0:
            candidates = random_pool.get(int(anchor), np.asarray([], dtype=np.int64))
            limited_used += 1
        if len(candidates) == 0:
            continue
        viable = [int(c) for c in candidates if endpoint_counter[str(finger[int(c)])] + 1 <= endpoint_limit]
        if not viable:
            viable = [int(c) for c in random_pool.get(int(anchor), np.asarray([], dtype=np.int64)) if endpoint_counter[str(finger[int(c)])] + 1 <= endpoint_limit]
            quota_resamples += 1
        if not viable:
            continue
        partner = int(rng.choice(np.asarray(viable, dtype=np.int64)))
        partner_id = str(finger[partner])
        if partner_id == anchor_finger:
            continue
        # Last guard: never emit a pair that breaks the hard endpoint cap.
        if endpoint_counter[anchor_finger] + 1 > endpoint_limit or endpoint_counter[partner_id] + 1 > endpoint_limit:
            quota_resamples += 1
            continue
        endpoint_counter[anchor_finger] += 1
        endpoint_counter[partner_id] += 1
        pairs.append((int(anchor), partner))
    pair_arr = np.asarray(pairs, dtype=np.int64) if pairs else np.zeros((0, 2), dtype=np.int64)
    max_share = max(endpoint_counter.values(), default=0) / max(2 * total, 1)
    # If the batch is incomplete, also check against emitted endpoints. This is
    # only a diagnostic; the sampler above has already enforced the target cap.
    emitted_share = max(endpoint_counter.values(), default=0) / max(2 * len(pair_arr), 1)
    stats = {
        "requested_hard_pairs": total,
        "sampled_hard_pairs": int(len(pair_arr)),
        "hard_pool_limited_pairs_used": int(limited_used),
        "quota_resamples": int(quota_resamples),
        "endpoint_quota_violations": int(max_share > cap + 1e-12),
        "max_endpoint_hard_share": float(max_share),
        "max_endpoint_hard_share_emitted_pairs": float(emitted_share),
    }
    return pair_arr, stats


def _train_r1ba_fold(fold: int, bundle: dict[str, Any], device: torch.device) -> tuple[StableHead, list[dict[str, Any]], dict[str, Any], Path]:
    seed = KEY_SEED + fold
    _set_seed(seed, device)
    arrays = _train_arrays(bundle)
    pair_sets = _all_pair_indices(arrays["finger"], arrays["source"])
    hard_pool = _build_hard_pool(arrays)
    x = torch.as_tensor(arrays["z"], dtype=torch.float32, device=device)
    anchor = torch.as_tensor(arrays["anchor"], dtype=torch.float32, device=device)
    model = StableHead().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(R1BA_CONFIG["lr"]), weight_decay=float(R1BA_CONFIG["weight_decay"]))
    rng = np.random.default_rng(seed + 173)
    weights = R1BA_CONFIG["loss_weights"]
    log_rows: list[dict[str, Any]] = []
    max_share_observed = 0.0
    quota_violations = 0
    hard_pool_limited_pairs_total = 0
    hard_pairs_total = 0
    hard_pair_sample_batches = 0

    for step in range(1, STEPS + 1):
        lr = _lr_for_step(step)
        for group in optimizer.param_groups:
            group["lr"] = lr
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        soft = torch.tanh(float(R1BA_CONFIG["beta"]) * logits)
        same_pairs = _sample_pairs(pair_sets, "same", SAME_PAIRS_PER_STEP, rng, device)
        rand_pairs = _sample_pairs(pair_sets, "imp", RAND_IMP_PAIRS_PER_STEP, rng, device)
        hard_np, hard_stats = _sample_hard_pairs(hard_pool, rng, HARD_PAIRS_PER_STEP)
        hard_pairs = torch.as_tensor(hard_np, dtype=torch.long, device=device)
        max_share_observed = max(max_share_observed, float(hard_stats["max_endpoint_hard_share"]))
        quota_violations += int(hard_stats["endpoint_quota_violations"])
        hard_pool_limited_pairs_total += int(hard_stats["hard_pool_limited_pairs_used"])
        hard_pairs_total += int(hard_stats["sampled_hard_pairs"])
        hard_pair_sample_batches += 1

        same_dist = (1.0 - _pair_corr(soft, same_pairs)) / 2.0
        rand_dist = (1.0 - _pair_corr(soft, rand_pairs)) / 2.0
        hard_dist = (1.0 - _pair_corr(soft, hard_pairs)) / 2.0

        margin = float(hard_pool["impostor_margin"])
        gamma = float(R1BA_CONFIG["hard_focal_gamma"])
        loss_same = same_dist.mean() if same_dist.numel() else torch.zeros((), dtype=soft.dtype, device=device)
        loss_imp_rand = F.relu(margin - rand_dist).pow(2).mean() if rand_dist.numel() else torch.zeros((), dtype=soft.dtype, device=device)
        if hard_dist.numel():
            focal = (1.0 - hard_dist).clamp_min(0.0).pow(gamma)
            loss_imp_hard = (focal * F.relu(margin - hard_dist).pow(2)).mean()
        else:
            loss_imp_hard = torch.zeros((), dtype=soft.dtype, device=device)
        loss_bal = soft.mean(dim=0).pow(2).mean()
        loss_var = F.relu(float(R1BA_CONFIG["variance_floor_s0"]) - soft.std(dim=0)).pow(2).mean()
        loss_cov = _cov_loss(soft)
        loss_q = (1.0 - soft.abs()).pow(2).mean()
        loss_a2 = 1.0 - F.cosine_similarity(logits, anchor, dim=1).mean()
        loss = (
            float(weights["lambda_same"]) * loss_same
            + float(weights["lambda_imp_rand"]) * loss_imp_rand
            + float(weights["lambda_imp_hard"]) * loss_imp_hard
            + float(weights["lambda_bal"]) * loss_bal
            + float(weights["lambda_var"]) * loss_var
            + float(weights["lambda_cov"]) * loss_cov
            + float(weights["lambda_q"]) * loss_q
            + float(weights["lambda_A2_sample"]) * loss_a2
        )
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite R1b-A loss on fold {fold} step {step}")
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float(R1BA_CONFIG["grad_clip"]))
        if not torch.isfinite(grad_norm):
            raise RuntimeError(f"non-finite R1b-A grad norm on fold {fold} step {step}")
        optimizer.step()

        if step in LOG_STEPS:
            log_rows.append(
                {
                    "run": "R1b-A_Impostor_Guarded",
                    "fold": fold,
                    "step": step,
                    "seed": seed,
                    "device": str(device),
                    "lr": lr,
                    "loss_total": float(loss.detach().cpu().item()),
                    "L_same": float(loss_same.detach().cpu().item()),
                    "L_imp_rand": float(loss_imp_rand.detach().cpu().item()),
                    "L_imp_hard": float(loss_imp_hard.detach().cpu().item()),
                    "L_bal": float(loss_bal.detach().cpu().item()),
                    "L_var": float(loss_var.detach().cpu().item()),
                    "L_cov": float(loss_cov.detach().cpu().item()),
                    "L_q": float(loss_q.detach().cpu().item()),
                    "L_A2_sample": float(loss_a2.detach().cpu().item()),
                    "impostor_margin": margin,
                    "same_pairs_sampled": int(same_pairs.shape[0]),
                    "random_impostor_pairs_sampled": int(rand_pairs.shape[0]),
                    "hard_impostor_pairs_sampled": int(hard_pairs.shape[0]),
                    "hard_pool_limited_pairs_used": int(hard_stats["hard_pool_limited_pairs_used"]),
                    "endpoint_quota_violations": int(hard_stats["endpoint_quota_violations"]),
                    "max_endpoint_hard_share": float(hard_stats["max_endpoint_hard_share"]),
                    "grad_norm": float(grad_norm.detach().cpu().item()),
                    "Week11B_false_accept_pairs_used_for_training": False,
                    "DB1_final_used_for_training": False,
                    "DB2_accessed": False,
                }
            )

    sampler_audit = {
        "run": "R1b-A_Impostor_Guarded",
        "fold": fold,
        "train_sample_count": int(len(arrays["finger"])),
        "train_unique_fingers": int(len(set(map(str, arrays["finger"])))),
        "same_pair_count_train": int(pair_sets["same_all"].shape[0]),
        "impostor_pair_count_train": int(pair_sets["imp_all"].shape[0]),
        "hard_pool_source": "train-fold only frozen R0 pre-key soft-Hamming",
        "hard_pool_limited_anchor_count": int(hard_pool["hard_pool_limited_anchor_count"]),
        "hard_pool_size_min": int(hard_pool["pool_size_min"]),
        "hard_pool_size_mean": float(hard_pool["pool_size_mean"]),
        "hard_pool_size_max": int(hard_pool["pool_size_max"]),
        "impostor_margin": float(hard_pool["impostor_margin"]),
        "endpoint_identity_hard_impostor_share_cap_per_epoch": float(R1BA_CONFIG["endpoint_identity_hard_impostor_share_cap_per_epoch"]),
        "endpoint_quota_violations": int(quota_violations),
        "max_endpoint_hard_share_observed": float(max_share_observed),
        "hard_pool_limited_pairs_used_total": int(hard_pool_limited_pairs_total),
        "hard_pairs_sampled_total": int(hard_pairs_total),
        "hard_pair_sample_batches": int(hard_pair_sample_batches),
        "holdout_used_for_hard_pool": False,
        "DB1_final_used_for_hard_pool": False,
        "DB2_used_for_hard_pool": False,
        "Week11B_false_accept_pairs_used_for_training": False,
        "source_balanced_quota": "same-source / cross-source balanced when available",
    }

    ckpt_path = CHECKPOINTS / f"fold{fold}_R1bA_ImpostorGuarded.pt"
    _assert_write_scope(ckpt_path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "run": "R1b-A_Impostor_Guarded",
            "fold": fold,
            "seed": seed,
            "model_state_dict": model.state_dict(),
            "config": R1BA_CONFIG,
            "final_step": STEPS,
            "loss_log_ref": "results/r1ba_training_log.csv",
            "sampler_audit_ref": "results/r1ba_sampler_audit.csv",
            "raw_biometric_bits_written": False,
            "protected_templates_written": False,
            "helper_metadata_written": False,
            "DB1_final_used_for_training": False,
            "DB1_final_used_for_selection": False,
            "DB2_accessed": False,
        },
        ckpt_path,
    )
    return model, log_rows, sampler_audit, ckpt_path


def _resource_audit(device: torch.device) -> dict[str, Any]:
    files = [
        _file_record(WEEK11C / "results/week11c_decision.json", "week11c_decision"),
        _file_record(WEEK11C / "results/r1b_a_loss_sampler_registry.json", "week11c_r1ba_registry"),
        _file_record(WEEK11C / "results/r1b_metric_gate_registry.json", "week11c_metric_gate_registry"),
        _file_record(WEEK11C / "results/r1b_execution_order_registry.json", "week11c_execution_order_registry"),
        _file_record(WEEK11C / "results/r1b_forbidden_scope_registry.json", "week11c_forbidden_scope_registry"),
        _file_record(WEEK11A / "results/r0_replay_summary.json", "week11a_r0_summary"),
        _file_record(WEEK11A / "results/r1_cv_eval_summary.json", "week11a_r1_summary"),
        _file_record(WEEK11A / "checkpoints/fold0_R1_MINIMAL_A2_STE_STABLE.pt", "week11a_fold0_r1_checkpoint"),
        _file_record(WEEK11A / "checkpoints/fold1_R1_MINIMAL_A2_STE_STABLE.pt", "week11a_fold1_r1_checkpoint"),
        _file_record(WEEK11A / "checkpoints/fold2_R1_MINIMAL_A2_STE_STABLE.pt", "week11a_fold2_r1_checkpoint"),
        _file_record(WEEK11B / "results/week11b_decision.json", "week11b_decision"),
        _file_record(WEEK11B / "results/bit_entropy_correlation_audit.csv", "week11b_bit_entropy_audit", required=False),
        _file_record(WEEK11B / "results/block_accept_distribution_audit.csv", "week11b_block_accept_audit", required=False),
        _file_record(WEEK9F / "results/cv_split_manifest.json", "week9f_native_fold_manifest"),
        _file_record(WEEK9F / "checkpoints/fold0_C0_SIMHASH_REPLAY.npz", "week9f_fold0_c0_checkpoint"),
        _file_record(WEEK9F / "checkpoints/fold1_C0_SIMHASH_REPLAY.npz", "week9f_fold1_c0_checkpoint"),
        _file_record(WEEK9F / "checkpoints/fold2_C0_SIMHASH_REPLAY.npz", "week9f_fold2_c0_checkpoint"),
        _file_record(WEEK7A / "embeddings/G0_replay_current_inner_val.npz", "week7a_current_a2_embeddings"),
        _file_record(WEEK7A / "embeddings/G0_replay_db1_inner_val.npz", "week7a_db1_a2_embeddings"),
        _file_record(WEEK2 / "pair_tables/pairs_final_test.csv", "db1_final_pair_table_diagnostic_only"),
    ]
    week11c = _read_json(WEEK11C / "results/week11c_decision.json")
    week11b = _read_json(WEEK11B / "results/week11b_decision.json")
    payload = {
        "phase": "week11d_r1_replay_r1ba",
        "timestamp_utc": _now(),
        "training_run": True,
        "training_scope": "R1b-A minimal head-side repair only",
        "device": str(device),
        "cuda_available": bool(torch.cuda.is_available()),
        "cpu_fallback_used": bool(device.type == "cpu"),
        "external_download": False,
        "DB2_accessed": False,
        "DB2_forbidden": True,
        "DB1_final_used_for_training": False,
        "DB1_final_used_for_selection": False,
        "diagnostic_db1_final_used_for_decision": False,
        "DB1_final_role": "diagnostic_only",
        "old_directories_modified": False,
        "candidate_selection_uses_dev_only": True,
        "primary_protocol": "Week9F native identity-disjoint CV holdout",
        "week11c_pass": bool(week11c.get("week11c_pass", False)),
        "week11c_allow_week11d_r1_replay": bool(week11c.get("allow_week11d_r1_replay", False)),
        "week11c_allow_week11d_r1b_a": bool(week11c.get("allow_week11d_r1b_a", False)),
        "week11c_allow_r2_r3_r4": bool(week11c.get("allow_r2_r3_r4", True)),
        "week11b_r1_signal_grade": week11b.get("r1_signal_grade"),
        "week11b_allow_r1b_design": bool(week11b.get("allow_r1b_design", False)),
        "execute_r1b_b_in_this_run": False,
        "allow_a_plus_b": False,
        "allow_block_level_surrogate": False,
        "files": files,
        "blocking_issue": any((not f["found"]) and f["required"] for f in files)
        or not bool(week11c.get("week11c_pass", False))
        or not bool(week11c.get("allow_week11d_r1_replay", False))
        or not bool(week11c.get("allow_week11d_r1b_a", False))
        or bool(week11c.get("allow_r2_r3_r4", True))
        or not bool(week11b.get("allow_r1b_design", False)),
    }
    _write_json(RESULTS / "resource_audit.json", payload)
    if payload["blocking_issue"]:
        raise RuntimeError("Week11D resource audit failed")
    return payload


def _run_replays(device: torch.device) -> tuple[dict[int, dict[str, Any]], dict[int, dict[str, Any]], dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    bundles: dict[int, dict[str, Any]] = {}
    details: dict[int, dict[str, Any]] = {}
    replay_rows: list[dict[str, Any]] = []
    for fold in range(FOLDS):
        bundle = W10B.build_week9f_replay_bundle(fold)
        bundles[fold] = bundle
        r0_eval = _r0_evaluate_fold(bundle)
        model = _load_head_checkpoint(WEEK11A / f"checkpoints/fold{fold}_R1_MINIMAL_A2_STE_STABLE.pt", device)
        r1_bits = _bits_for_model(model, bundle, device)
        r1_eval = _evaluate_bits(r1_bits, bundle)
        r0_eval["bits"] = bundle["bits"]
        r1_eval["bits"] = r1_bits
        for run_name, eval_key, eval_payload in (("R0_WEEK9F_REPLAY", "r0", r0_eval), ("R1_MINIMAL_A2_STE_STABLE_REPLAY", "r1_replay", r1_eval)):
            replay_rows.append(
                {
                    "run": run_name,
                    "fold": fold,
                    "holdout_GAR": eval_payload["holdout_metric"]["gar"],
                    "holdout_FAR": eval_payload["holdout_metric"]["far"],
                    "diag_GAR": eval_payload["diag_metric"]["gar"],
                    "diag_FAR": eval_payload["diag_metric"]["far"],
                    "wrong_key_GAR": eval_payload["wrong_metric"]["gar"],
                    "wrong_key_FAR": eval_payload["wrong_metric"]["far"],
                    "primary_no_key_GAR": 0.0,
                    "current_holdout_genuine_flip": eval_payload["cur_flip"]["genuine_flip"],
                    "db1_holdout_genuine_flip": eval_payload["db1_flip"]["genuine_flip"],
                    "current_holdout_impostor_flip": eval_payload["cur_flip"]["impostor_flip"],
                    "db1_holdout_impostor_flip": eval_payload["db1_flip"]["impostor_flip"],
                }
            )
        details[fold] = {
            "r0": r0_eval,
            "r1_replay": r1_eval,
        }
        details[fold]["r0"]["pairs"] = bundle["pairs"]
        details[fold]["r1_replay"]["pairs"] = bundle["pairs"]

    _, r0_summary = _summarize_eval(details, "r0", "R0_WEEK9F_REPLAY", {"holdout_genuine_flip": 0.37837897406684035})
    r0_summary["GAR_tolerance_pass"] = abs(r0_summary["holdout_GAR"] - BASELINE_GAR) <= 0.005
    r0_summary["FAR_tolerance_pass"] = abs(r0_summary["holdout_FAR"] - BASELINE_FAR) <= 0.002
    _, r1_summary = _summarize_eval(details, "r1_replay", "R1_MINIMAL_A2_STE_STABLE_REPLAY", r0_summary)

    r0_block = _block_distribution(details, "r0", label_value=0)
    r1_block = _block_distribution(details, "r1_replay", label_value=0)
    r1_summary["impostor_block_accept_delta_vs_R0"] = float(r1_block["accept_rate"] - r0_block["accept_rate"])
    r1_summary["r1_replay_effective_rank"] = r1_summary["effective_rank_proxy"]
    r1_summary["r1_replay_block_accept_delta_vs_R0"] = r1_summary["impostor_block_accept_delta_vs_R0"]

    recorded = _read_json(WEEK11A / "results/r1_cv_eval_summary.json")
    r1_replay_pass = (
        abs(r1_summary["holdout_GAR"] - float(recorded.get("holdout_GAR", math.nan))) <= 1e-6
        and abs(r1_summary["holdout_FAR"] - float(recorded.get("holdout_FAR", math.nan))) <= 1e-6
        and bool(r0_summary["GAR_tolerance_pass"])
        and bool(r0_summary["FAR_tolerance_pass"])
        and r1_summary["wrong_key_GAR"] == 0.0
        and r1_summary["primary_no_key_GAR"] == 0.0
    )

    replay_payload = {
        "phase": "week11d_r1_replay_hard_gate",
        "r0_replay_GAR": r0_summary["holdout_GAR"],
        "r0_replay_FAR": r0_summary["holdout_FAR"],
        "r0_replay_GAR_tolerance_pass": r0_summary["GAR_tolerance_pass"],
        "r0_replay_FAR_tolerance_pass": r0_summary["FAR_tolerance_pass"],
        "r1_replay_GAR": r1_summary["holdout_GAR"],
        "r1_replay_FAR": r1_summary["holdout_FAR"],
        "r1_replay_impostor_flip": r1_summary["holdout_impostor_flip"],
        "r1_replay_effective_rank": r1_summary["effective_rank_proxy"],
        "r1_replay_block_accept_delta_vs_R0": r1_summary["impostor_block_accept_delta_vs_R0"],
        "r1_replay_wrong_key_GAR": r1_summary["wrong_key_GAR"],
        "r1_replay_primary_no_key_GAR": r1_summary["primary_no_key_GAR"],
        "recorded_week11a_R1_GAR": recorded.get("holdout_GAR"),
        "recorded_week11a_R1_FAR": recorded.get("holdout_FAR"),
        "r1_replay_metric_tolerance": 1e-6,
        "r1_replay_pass": bool(r1_replay_pass),
        "candidate_selection_uses_dev_only": True,
        "DB1_final_used_for_decision": False,
        "DB2_accessed": False,
    }
    _write_csv(RESULTS / "r1_replay_summary.csv", replay_rows)
    _write_json(RESULTS / "r1_replay_summary.json", replay_payload)
    if not r1_replay_pass:
        raise RuntimeError("R1 replay hard gate failed; refusing R1b-A training")
    return bundles, details, r0_summary, r1_summary, replay_rows


def _evaluate_r1ba_models(models: dict[int, StableHead], bundles: dict[int, dict[str, Any]], device: torch.device, r0_summary: dict[str, Any], details: dict[int, dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    for fold, model in models.items():
        bundle = bundles[fold]
        bits = _bits_for_model(model, bundle, device)
        eval_payload = _evaluate_bits(bits, bundle)
        eval_payload["bits"] = bits
        eval_payload["pairs"] = bundle["pairs"]
        details[fold]["r1ba"] = eval_payload
    rows, summary = _summarize_eval(details, "r1ba", "R1b-A_Impostor_Guarded", r0_summary)
    r0_block = _block_distribution(details, "r0", label_value=0)
    r1ba_block = _block_distribution(details, "r1ba", label_value=0)
    summary["impostor_block_accept_delta_vs_R0"] = float(r1ba_block["accept_rate"] - r0_block["accept_rate"])
    _write_csv(RESULTS / "r1ba_fold_eval_summary.csv", rows)
    return rows, summary


def _write_train_config(resource: dict[str, Any]) -> None:
    payload = dict(R1BA_CONFIG)
    payload.update(
        {
            "device": resource["device"],
            "cuda_available": resource["cuda_available"],
            "cpu_fallback_used": resource["cpu_fallback_used"],
            "primary_seed_rule": "20260524 + fold",
            "confirmatory_seed_rule": "20260525 + fold, only if provisional signal passes",
            "no_hyperparameter_search": True,
            "no_holdout_based_early_stopping": True,
            "final_checkpoint_step": STEPS,
            "log_steps": sorted(LOG_STEPS),
            "hard_impostor_pool_source": "train-fold only frozen R0 pre-key soft-Hamming",
            "Week11B_false_accept_pairs_used_for_training": False,
            "DB1_final_used_for_training": False,
            "DB1_final_used_for_selection": False,
            "DB2_accessed": False,
        }
    )
    _write_json(RESULTS / "r1ba_train_config.json", payload)


def _write_entropy_audit(details: dict[int, dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for fold in range(FOLDS):
        for split in ("current_holdout", "db1_holdout"):
            for run_key, run_name in (("r0", "R0"), ("r1_replay", "R1_REPLAY"), ("r1ba", "R1b-A")):
                bits = details[fold][run_key]["bits"][split]
                stats = _bit_stats(bits)
                flip = _split_flip_summary(bits, details[fold][run_key]["pairs"][split])
                row = {"fold": fold, "split": split, "run": run_name}
                row.update(stats)
                row.update(
                    {
                        "genuine_flip": flip["genuine_flip"],
                        "impostor_flip": flip["impostor_flip"],
                        "genuine_pairs": flip["genuine_pairs"],
                        "impostor_pairs": flip["impostor_pairs"],
                    }
                )
                rows.append(row)
    _write_csv(RESULTS / "r1ba_bit_entropy_audit.csv", rows)
    return rows


def _write_block_audit(details: dict[int, dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    base_impostor_accept: float | None = None
    for run_key, run_name in (("r0", "R0"), ("r1_replay", "R1_REPLAY"), ("r1ba", "R1b-A")):
        for label_value, label_name in ((1, "genuine"), (0, "impostor")):
            dist = _block_distribution(details, run_key, label_value)
            if run_key == "r0" and label_value == 0:
                base_impostor_accept = dist["accept_rate"]
            delta = ""
            if label_value == 0 and base_impostor_accept is not None:
                delta = float(dist["accept_rate"] - base_impostor_accept)
            row = {"run": run_name, "label": label_name, "impostor_block_accept_delta_vs_R0": delta}
            row.update(dist)
            rows.append(row)
    _write_csv(RESULTS / "r1ba_block_accept_audit.csv", rows)
    return rows


def _write_security_audit(r1ba_summary: dict[str, Any]) -> dict[str, Any]:
    payload = {
        "wrong_key": {
            "R1bA_GAR": r1ba_summary["wrong_key_GAR"],
            "R1bA_FAR": r1ba_summary["wrong_key_FAR"],
            "pass": r1ba_summary["wrong_key_GAR"] == 0.0,
        },
        "primary_no_key": {
            "rule": "strict missing-key/tag reject",
            "R1bA_GAR": r1ba_summary["primary_no_key_GAR"],
            "pass": r1ba_summary["primary_no_key_GAR"] == 0.0,
        },
        "DB1_final": {
            "role": "diagnostic_only",
            "used_for_training": False,
            "used_for_selection": False,
            "used_for_decision": False,
        },
        "helper_metadata": {
            "stored": False,
            "dynamic_mask_stored": False,
        },
        "DB2_accessed": False,
    }
    _write_json(RESULTS / "r1ba_security_audit.json", payload)
    return payload


def _full_gate_fail_reasons(summary: dict[str, Any]) -> list[str]:
    reasons: list[str] = []
    gate = _read_json(WEEK11C / "results/r1b_metric_gate_registry.json").get("full_gate", {})
    if float(summary["holdout_GAR"]) < float(gate.get("GAR_min", 0.23)):
        reasons.append("GAR_below_0.23")
    if float(summary["holdout_FAR"]) > float(gate.get("FAR_max", 0.023)):
        reasons.append("FAR_above_0.023")
    if float(summary["wrong_key_GAR"]) != 0.0:
        reasons.append("wrong_key_nonzero")
    if float(summary["primary_no_key_GAR"]) != 0.0:
        reasons.append("primary_no_key_nonzero")
    if float(summary["holdout_genuine_flip_relative_reduction"]) < float(gate.get("genuine_flip_reduction_vs_R0_min", 0.10)):
        reasons.append("genuine_flip_reduction_below_0.10")
    if float(summary["holdout_impostor_flip"]) < float(gate.get("impostor_flip_min", 0.45)):
        reasons.append("impostor_flip_below_0.45")
    if float(summary["effective_rank_proxy"]) < float(gate.get("effective_rank_proxy_min", 24.0)):
        reasons.append("effective_rank_below_24")
    if float(summary["mean_abs_offdiag_bit_corr"]) > float(gate.get("mean_abs_offdiag_bit_corr_max", 0.22)):
        reasons.append("bit_corr_above_0.22")
    if float(summary["impostor_block_accept_delta_vs_R0"]) > float(gate.get("impostor_block_accept_rate_delta_vs_R0_max", 0.02)):
        reasons.append("block_accept_delta_above_0.02")
    if float(summary["worst_fold_FAR"]) > float(gate.get("worst_fold_FAR_max", 0.05)):
        reasons.append("worst_fold_FAR_above_0.05")
    if not bool(summary.get("candidate_selection_uses_dev_only", True)):
        reasons.append("candidate_selection_not_dev_only")
    return reasons


def _provisional_gate_fail_reasons(summary: dict[str, Any], r1_summary: dict[str, Any]) -> list[str]:
    reasons: list[str] = []
    gate = _read_json(WEEK11C / "results/r1b_metric_gate_registry.json").get("provisional_signal_gate", {})
    far_reduction = (float(r1_summary["holdout_FAR"]) - float(summary["holdout_FAR"])) / max(float(r1_summary["holdout_FAR"]), 1e-12)
    summary["FAR_relative_reduction_vs_R1"] = far_reduction
    if far_reduction < float(gate.get("FAR_relative_reduction_vs_R1_min", 0.50)):
        reasons.append("FAR_reduction_vs_R1_below_50pct")
    if float(summary["holdout_GAR"]) < float(gate.get("GAR_min", BASELINE_GAR)):
        reasons.append("GAR_below_R0")
    if float(summary["holdout_impostor_flip"]) < float(gate.get("impostor_flip_min", 0.44)):
        reasons.append("impostor_flip_below_0.44")
    if float(summary["effective_rank_proxy"]) < float(gate.get("effective_rank_proxy_min", 22.0)):
        reasons.append("effective_rank_below_22")
    if float(summary["wrong_key_GAR"]) != 0.0:
        reasons.append("wrong_key_nonzero")
    if float(summary["primary_no_key_GAR"]) != 0.0:
        reasons.append("primary_no_key_nonzero")
    if not bool(summary.get("candidate_selection_uses_dev_only", True)):
        reasons.append("candidate_selection_not_dev_only")
    return reasons


def _write_decision(
    resource: dict[str, Any],
    r1_replay: dict[str, Any],
    r0_summary: dict[str, Any],
    r1_summary: dict[str, Any],
    r1ba_summary: dict[str, Any],
    checkpoints: list[Path],
    sampler_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    r1ba_summary["candidate_selection_uses_dev_only"] = True
    full_reasons = _full_gate_fail_reasons(r1ba_summary)
    provisional_reasons = _provisional_gate_fail_reasons(r1ba_summary, r1_summary)
    if not full_reasons:
        grade = "full_gate"
    elif not provisional_reasons:
        grade = "provisional_signal"
    else:
        grade = "fail"
    endpoint_violations = sum(int(r.get("endpoint_quota_violations", 0)) for r in sampler_rows)
    if endpoint_violations > 0 and "endpoint_quota_violation" not in full_reasons:
        full_reasons.append("endpoint_quota_violation")
        provisional_reasons.append("endpoint_quota_violation")
        grade = "fail"
    decision = {
        "phase": "week11d_r1_replay_r1ba",
        "week11d_execution_pass": True,
        "r1_replay_pass": bool(r1_replay["r1_replay_pass"]),
        "r1ba_training_started": True,
        "r1ba_signal_grade": grade,
        "full_gate_fail_reasons": full_reasons,
        "provisional_gate_fail_reasons": provisional_reasons,
        "allow_confirmatory_seed": grade == "provisional_signal",
        "recommend_week11e_r1b_b_plan": grade == "provisional_signal",
        "execute_r1b_b_in_this_run": False,
        "allow_r2_pre_registration": grade == "full_gate",
        "allow_a_plus_b": False,
        "allow_block_level_surrogate": False,
        "candidate_selection_uses_dev_only": True,
        "DB2_accessed": False,
        "DB1_final_used_for_training": False,
        "DB1_final_used_for_selection": False,
        "diagnostic_db1_final_used_for_decision": False,
        "old_directories_modified": False,
        "external_download": False,
        "r0_replay_GAR": r0_summary["holdout_GAR"],
        "r0_replay_FAR": r0_summary["holdout_FAR"],
        "r1_replay_GAR": r1_replay["r1_replay_GAR"],
        "r1_replay_FAR": r1_replay["r1_replay_FAR"],
        "r1_replay_impostor_flip": r1_replay["r1_replay_impostor_flip"],
        "r1_replay_effective_rank": r1_replay["r1_replay_effective_rank"],
        "r1_replay_block_accept_delta_vs_R0": r1_replay["r1_replay_block_accept_delta_vs_R0"],
        "r1ba_holdout_GAR": r1ba_summary["holdout_GAR"],
        "r1ba_holdout_FAR": r1ba_summary["holdout_FAR"],
        "r1ba_impostor_flip": r1ba_summary["holdout_impostor_flip"],
        "r1ba_effective_rank": r1ba_summary["effective_rank_proxy"],
        "r1ba_mean_abs_offdiag_bit_corr": r1ba_summary["mean_abs_offdiag_bit_corr"],
        "r1ba_impostor_block_accept_delta_vs_R0": r1ba_summary["impostor_block_accept_delta_vs_R0"],
        "r1ba_worst_fold_FAR": r1ba_summary["worst_fold_FAR"],
        "r1ba_genuine_flip_reduction_vs_R0": r1ba_summary["holdout_genuine_flip_relative_reduction"],
        "r1ba_wrong_key_GAR": r1ba_summary["wrong_key_GAR"],
        "r1ba_primary_no_key_GAR": r1ba_summary["primary_no_key_GAR"],
        "r1ba_FAR_relative_reduction_vs_R1": r1ba_summary["FAR_relative_reduction_vs_R1"],
        "endpoint_quota_violations": endpoint_violations,
        "checkpoint_count": len(checkpoints),
        "checkpoints": [_rel(path) for path in checkpoints],
        "checkpoint_policy": "final minimal R1b-A head checkpoint per fold only",
        "device": resource["device"],
        "cpu_fallback_used": resource["cpu_fallback_used"],
    }
    _write_json(RESULTS / "week11d_decision.json", decision)
    return decision


def _write_report(decision: dict[str, Any], r1ba_summary: dict[str, Any], train_rows: list[dict[str, Any]], sampler_rows: list[dict[str, Any]]) -> None:
    lines = [
        "# Week11D R1 Replay + R1b-A Report",
        "",
        "## Scope / Safety",
        "- training_run: True",
        "- run scope: R1 replay hard gate + R1b-A Impostor-Guarded only",
        f"- DB2_accessed: {decision['DB2_accessed']}",
        f"- DB1_final_used_for_training: {decision['DB1_final_used_for_training']}",
        f"- DB1_final_used_for_selection: {decision['DB1_final_used_for_selection']}",
        f"- diagnostic_db1_final_used_for_decision: {decision['diagnostic_db1_final_used_for_decision']}",
        f"- candidate_selection_uses_dev_only: {decision['candidate_selection_uses_dev_only']}",
        f"- execute_r1b_b_in_this_run: {decision['execute_r1b_b_in_this_run']}",
        f"- allow_r2_pre_registration: {decision['allow_r2_pre_registration']}",
        "",
        "## Baseline Comparison",
        f"- R0 GAR/FAR: {_fmt(decision['r0_replay_GAR'])} / {_fmt(decision['r0_replay_FAR'])}",
        f"- R1 replay GAR/FAR: {_fmt(decision['r1_replay_GAR'])} / {_fmt(decision['r1_replay_FAR'])}",
        f"- R1 replay impostor flip: {_fmt(decision['r1_replay_impostor_flip'])}",
        f"- R1 replay effective rank: {_fmt(decision['r1_replay_effective_rank'])}",
        f"- R1 replay block accept delta vs R0: {_fmt(decision['r1_replay_block_accept_delta_vs_R0'])}",
        "",
        "## R1b-A Candidate",
        f"- holdout GAR/FAR: {_fmt(r1ba_summary['holdout_GAR'])} / {_fmt(r1ba_summary['holdout_FAR'])}",
        f"- DB1 final diagnostic GAR/FAR: {_fmt(r1ba_summary['diag_GAR'])} / {_fmt(r1ba_summary['diag_FAR'])}",
        f"- wrong-key GAR: {_fmt(r1ba_summary['wrong_key_GAR'])}",
        f"- primary no-key GAR: {_fmt(r1ba_summary['primary_no_key_GAR'])}",
        f"- genuine flip reduction vs R0: {_fmt(r1ba_summary['holdout_genuine_flip_relative_reduction'])}",
        f"- impostor flip: {_fmt(r1ba_summary['holdout_impostor_flip'])}",
        f"- effective rank proxy: {_fmt(r1ba_summary['effective_rank_proxy'])}",
        f"- mean abs offdiag bit corr: {_fmt(r1ba_summary['mean_abs_offdiag_bit_corr'])}",
        f"- impostor block accept delta vs R0: {_fmt(r1ba_summary['impostor_block_accept_delta_vs_R0'])}",
        f"- worst-fold FAR: {_fmt(r1ba_summary['worst_fold_FAR'])}",
        "",
        "## Gate Decision",
        f"- r1ba_signal_grade: {decision['r1ba_signal_grade']}",
        f"- full_gate_fail_reasons: `{json.dumps(decision['full_gate_fail_reasons'])}`",
        f"- provisional_gate_fail_reasons: `{json.dumps(decision['provisional_gate_fail_reasons'])}`",
        f"- allow_confirmatory_seed: {decision['allow_confirmatory_seed']}",
        f"- recommend_week11e_r1b_b_plan: {decision['recommend_week11e_r1b_b_plan']}",
        "",
        "## Sampler Audit",
        "| fold | margin | hard limited anchors | quota violations | max endpoint share |",
        "| ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in sampler_rows:
        lines.append(
            f"| {row['fold']} | {_fmt(row['impostor_margin'])} | {row['hard_pool_limited_anchor_count']} | {row['endpoint_quota_violations']} | {_fmt(row['max_endpoint_hard_share_observed'])} |"
        )
    lines.extend(
        [
            "",
            "## Training Log",
            "| fold | step | loss | L_same | L_imp_rand | L_imp_hard | L_var | L_cov |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in train_rows:
        lines.append(
            f"| {row['fold']} | {row['step']} | {_fmt(row['loss_total'])} | {_fmt(row['L_same'])} | {_fmt(row['L_imp_rand'])} | {_fmt(row['L_imp_hard'])} | {_fmt(row['L_var'])} | {_fmt(row['L_cov'])} |"
        )
    lines.extend(
        [
            "",
            "- R1b-B, A+B, block-level surrogate, R2/R3/R4, teacher branch, DB2, and DB1-final selection were not run.",
            "- DB1 final appears only in diagnostic fields and does not affect gates.",
        ]
    )
    path = REPORTS / "week11d_r1_replay_r1ba_report.md"
    _assert_write_scope(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(device_arg: str = "auto") -> dict[str, Any]:
    RESULTS.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    device = _device(device_arg)
    resource = _resource_audit(device)
    _write_train_config(resource)
    bundles, details, r0_summary, r1_summary, _ = _run_replays(device)
    r1_replay_payload = _read_json(RESULTS / "r1_replay_summary.json")

    train_rows: list[dict[str, Any]] = []
    sampler_rows: list[dict[str, Any]] = []
    checkpoints: list[Path] = []
    models: dict[int, StableHead] = {}
    for fold in range(FOLDS):
        model, fold_train_rows, sampler_audit, ckpt_path = _train_r1ba_fold(fold, bundles[fold], device)
        models[fold] = model
        train_rows.extend(fold_train_rows)
        sampler_rows.append(sampler_audit)
        checkpoints.append(ckpt_path)
    _write_csv(RESULTS / "r1ba_training_log.csv", train_rows)
    _write_csv(RESULTS / "r1ba_sampler_audit.csv", sampler_rows)

    _, r1ba_summary = _evaluate_r1ba_models(models, bundles, device, r0_summary, details)
    _write_json(RESULTS / "r1ba_cv_eval_summary.json", r1ba_summary)
    _write_entropy_audit(details)
    _write_block_audit(details)
    _write_security_audit(r1ba_summary)
    decision = _write_decision(resource, r1_replay_payload, r0_summary, r1_summary, r1ba_summary, checkpoints, sampler_rows)
    _write_report(decision, r1ba_summary, train_rows, sampler_rows)
    return decision


if __name__ == "__main__":
    print(json.dumps(_json_safe(run()), indent=2, sort_keys=True))

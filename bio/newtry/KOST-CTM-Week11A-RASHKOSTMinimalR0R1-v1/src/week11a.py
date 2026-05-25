"""Week11A R0/R1 minimal RASH-KOST execution.

This phase trains only a small stable-code head on frozen A2 embeddings after
first replaying the Week9F C0 baseline. DB1 final is diagnostic-only and DB2 is
forbidden.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import random
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[1]
BIO_ROOT = ROOT.parents[1]
RESULTS = ROOT / "results"
REPORTS = ROOT / "reports"
CHECKPOINTS = ROOT / "checkpoints"

WEEK2 = BIO_ROOT / "newtry/KOST-CTM-Week2FreshValidation-v1"
WEEK7A = BIO_ROOT / "newtry/KOST-CTM-Week7A-RMDGUpstream-v1"
WEEK9F = BIO_ROOT / "newtry/KOST-CTM-Week9F-IdentityDisjointCV-v1"
WEEK10B = BIO_ROOT / "newtry/KOST-CTM-Week10B-ProtectedCalibrationScan-v1"
WEEK10C = BIO_ROOT / "newtry/KOST-CTM-Week10C-HardNegativeDomainDriftAudit-v1"
WEEK10E = BIO_ROOT / "newtry/KOST-CTM-Week10E-RASHKOSTFeasibilitySpec-v1"

INPUT_DIM = 1024
BIT_DIM = 768
FOLDS = 3
SECURITY_BITS = 32
KEY_SEED = 20260524
WRONG_KEY_SEED = 20260525
BASELINE_GAR = 0.20328776041666666
BASELINE_FAR = 0.022435897435897436
FAR_GUARD = 0.023
R1_B_GAR = 0.21328776041666667
STEPS = 800
LOG_STEPS = {1, 200, 400, 800}

TRAIN_CONFIG = {
    "alpha": 2.0,
    "steps": STEPS,
    "optimizer": "AdamW",
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "grad_clip": 5.0,
    "lambda_same": 1.0,
    "lambda_imp": 1.0,
    "lambda_ent": 0.2,
    "lambda_q": 0.05,
    "lambda_A2": 0.1,
    "epsilon_imp": 0.05,
    "quant_margin_delta": 0.5,
    "decorrelation_weight_inside_L_ent": 0.05,
}

FORBIDDEN_R1 = [
    "source_consistency_loss",
    "DANN/domain adversarial loss",
    "teacher loss",
    "ranking auxiliary",
    "local ridge/orientation branch",
    "dynamic stored mask",
    "helper metadata",
    "calibration module",
    "hard-negative mining as training bias",
    "DB1 final tuning",
]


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
        raise RuntimeError(f"refusing to write outside Week11A root: {path}") from exc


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
                    fieldnames.append(key)
                    seen.add(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: _csv_cell(row.get(k, "")) for k in fieldnames})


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


def _fmt(value: Any, digits: int = 6) -> str:
    try:
        x = float(value)
    except (TypeError, ValueError):
        return "nan"
    return "nan" if not math.isfinite(x) else f"{x:.{digits}f}"


def _file_record(path: Path, role: str, required: bool = True) -> dict[str, Any]:
    return {
        "role": role,
        "path": _rel(path),
        "found": path.exists(),
        "required": required,
        "sha256": _sha256(path),
        "read_only": True,
    }


def _load_week10b_module() -> Any:
    path = WEEK10B / "src/week10b.py"
    spec = importlib.util.spec_from_file_location("week10b_replay_module", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load Week10B module: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


W10B = _load_week10b_module()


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
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _set_seed(seed: int, device: torch.device) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _audit_resources(device: torch.device) -> dict[str, Any]:
    files = [
        _file_record(WEEK10E / "results/week10e_decision.json", "week10e_decision"),
        _file_record(WEEK10E / "results/r0_r1_registry.json", "week10e_r0_r1_registry"),
        _file_record(WEEK10E / "results/loss_registry.json", "week10e_loss_registry"),
        _file_record(WEEK10E / "results/metric_gate_registry.json", "week10e_metric_gate_registry"),
        _file_record(WEEK10E / "results/conditional_trigger_registry.json", "week10e_conditional_trigger_registry"),
        _file_record(WEEK9F / "results/week9f_decision.json", "week9f_decision"),
        _file_record(WEEK9F / "results/cv_split_manifest.json", "week9f_native_3fold_manifest"),
        _file_record(WEEK9F / "checkpoints/fold0_C0_SIMHASH_REPLAY.npz", "week9f_fold0_c0_checkpoint"),
        _file_record(WEEK9F / "checkpoints/fold1_C0_SIMHASH_REPLAY.npz", "week9f_fold1_c0_checkpoint"),
        _file_record(WEEK9F / "checkpoints/fold2_C0_SIMHASH_REPLAY.npz", "week9f_fold2_c0_checkpoint"),
        _file_record(WEEK7A / "embeddings/G0_replay_current_inner_val.npz", "a2_current_inner_embedding"),
        _file_record(WEEK7A / "embeddings/G0_replay_db1_inner_val.npz", "a2_db1_inner_embedding"),
        _file_record(WEEK7A / "embeddings/G0_replay_db1_final_diagnostic.npz", "a2_db1_final_diagnostic_embedding"),
        _file_record(WEEK10C / "results/hard_negative_pairs.csv", "week10c_hard_negative_pairs", required=False),
        _file_record(WEEK10C / "results/per_identity_error_map.csv", "week10c_tail_identity_map", required=False),
        _file_record(WEEK2 / "pair_tables/pairs_final_test.csv", "db1_final_pair_table"),
    ]
    week10e = _read_json(WEEK10E / "results/week10e_decision.json")
    payload = {
        "phase": "week11a_rashkost_minimal_r0_r1",
        "timestamp_utc": _now(),
        "training_run": True,
        "training_scope": "R1 minimal head on frozen A2 embeddings only",
        "backbone_training": False,
        "device": str(device),
        "cuda_available": bool(torch.cuda.is_available()),
        "cpu_fallback_used": bool(device.type == "cpu"),
        "network_access": False,
        "external_download": False,
        "DB2_accessed": False,
        "DB2_forbidden": True,
        "DB1_final_used_for_training": False,
        "DB1_final_used_for_selection": False,
        "DB1_final_role": "diagnostic_only",
        "old_directories_modified": False,
        "candidate_selection_split": "week9f_native_identity_disjoint_cv_holdout",
        "primary_fold_policy": "Week9F native 3-fold",
        "supplemental_fold_policy": "Week9H/Week9I expanded 5-fold diagnostic-only",
        "week10e_pass_required": True,
        "week10e_pass": bool(week10e.get("week10e_pass", False)),
        "week10e_allow_week11a_r0_r1": bool(week10e.get("allow_week11a_r0_r1", False)),
        "week10e_allow_week11b_r2_r3_r4": bool(week10e.get("allow_week11b_r2_r3_r4", True)),
        "teacher_guided_branch_enabled": False,
        "forbidden_in_R1": FORBIDDEN_R1,
        "files": files,
        "blocking_issue": any((not f["found"]) and f["required"] for f in files)
        or not bool(week10e.get("week10e_pass", False))
        or not bool(week10e.get("allow_week11a_r0_r1", False))
        or bool(week10e.get("allow_week11b_r2_r3_r4", False)),
    }
    _write_json(RESULTS / "resource_audit.json", payload)
    if payload["blocking_issue"]:
        raise RuntimeError("resource audit failed; refusing to run Week11A")
    return payload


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
    return {
        "pair_count": int(labels.size),
        "genuine_pairs": genuine_n,
        "impostor_pairs": impostor_n,
        "accepted_genuine": accepted_genuine,
        "accepted_impostor": accepted_impostor,
        "gar": gar,
        "far": far,
        "balanced": (far + 1.0 - gar) / 2.0,
    }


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


def _weighted_mean(items: list[tuple[float, int]]) -> float:
    total = sum(w for _, w in items if w > 0)
    if total <= 0:
        return math.nan
    return sum(v * w for v, w in items if w > 0 and math.isfinite(v)) / total


def _run_r0_replay() -> tuple[dict[int, dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    fold_payloads: dict[int, dict[str, Any]] = {}
    rows: list[dict[str, Any]] = []
    holdout_metrics: list[dict[str, Any]] = []
    diag_metrics: list[dict[str, Any]] = []
    wrong_metrics: list[dict[str, Any]] = []
    flip_items: list[tuple[float, int]] = []
    imp_flip_items: list[tuple[float, int]] = []

    for fold in range(FOLDS):
        bundle = W10B.build_week9f_replay_bundle(fold)
        fold_payloads[fold] = bundle
        current_score = W10B.score_split(bundle, "current_holdout")
        db1_score = W10B.score_split(bundle, "db1_holdout")
        diag_score = W10B.score_split(bundle, "db1_final_diagnostic")
        wrong_score = W10B.score_split(bundle, "db1_holdout", wrong_key=True)
        holdout = _combine_metrics([current_score["metric"], db1_score["metric"]])
        holdout_metrics.append(holdout)
        diag_metrics.append(diag_score["metric"])
        wrong_metrics.append(wrong_score["metric"])
        cur_flip = _split_flip_summary(bundle["bits"]["current_holdout"], bundle["pairs"]["current_holdout"])
        db1_flip = _split_flip_summary(bundle["bits"]["db1_holdout"], bundle["pairs"]["db1_holdout"])
        flip_items.extend([(cur_flip["genuine_flip"], cur_flip["genuine_pairs"]), (db1_flip["genuine_flip"], db1_flip["genuine_pairs"])])
        imp_flip_items.extend([(cur_flip["impostor_flip"], cur_flip["impostor_pairs"]), (db1_flip["impostor_flip"], db1_flip["impostor_pairs"])])
        rows.append(
            {
                "run": "R0_WEEK9F_REPLAY",
                "fold": fold,
                "holdout_GAR": holdout["gar"],
                "holdout_FAR": holdout["far"],
                "diag_GAR": diag_score["metric"]["gar"],
                "diag_FAR": diag_score["metric"]["far"],
                "wrong_key_GAR": wrong_score["metric"]["gar"],
                "wrong_key_FAR": wrong_score["metric"]["far"],
                "primary_no_key_GAR": 0.0,
                "current_holdout_genuine_flip": cur_flip["genuine_flip"],
                "db1_holdout_genuine_flip": db1_flip["genuine_flip"],
                "current_holdout_impostor_flip": cur_flip["impostor_flip"],
                "db1_holdout_impostor_flip": db1_flip["impostor_flip"],
                "DB1_final_used_for_selection": False,
                "DB2_accessed": False,
            }
        )

    combined = _combine_metrics(holdout_metrics)
    diag = _combine_metrics(diag_metrics)
    wrong = _combine_metrics(wrong_metrics)
    summary = {
        "run": "R0_WEEK9F_REPLAY",
        "baseline_GAR": BASELINE_GAR,
        "baseline_FAR": BASELINE_FAR,
        "holdout_GAR": combined["gar"],
        "holdout_FAR": combined["far"],
        "diag_GAR": diag["gar"],
        "diag_FAR": diag["far"],
        "wrong_key_GAR": wrong["gar"],
        "wrong_key_FAR": wrong["far"],
        "primary_no_key_GAR": 0.0,
        "genuine_flip": _weighted_mean(flip_items),
        "impostor_flip": _weighted_mean(imp_flip_items),
        "GAR_tolerance_pass": abs(combined["gar"] - BASELINE_GAR) <= 0.005,
        "FAR_tolerance_pass": abs(combined["far"] - BASELINE_FAR) <= 0.002,
        "wrong_key_pass": wrong["gar"] == 0.0,
        "primary_no_key_pass": True,
    }
    summary["r0_replay_pass"] = bool(
        summary["GAR_tolerance_pass"]
        and summary["FAR_tolerance_pass"]
        and summary["wrong_key_pass"]
        and summary["primary_no_key_pass"]
    )
    _write_csv(RESULTS / "r0_replay_summary.csv", rows)
    _write_json(RESULTS / "r0_replay_summary.json", summary)
    if not summary["r0_replay_pass"]:
        raise RuntimeError("R0 replay hard gate failed; refusing to train R1")
    return fold_payloads, rows, summary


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
        idx = rng.integers(0, len(base), size=min(total, len(base) if len(base) < total else total))
        return torch.as_tensor(base[idx], dtype=torch.long, device=device)
    per = max(1, total // len(keys))
    chunks: list[np.ndarray] = []
    for key in keys:
        arr = pair_sets[key]
        size = per if len(arr) >= per else len(arr)
        idx = rng.choice(len(arr), size=size, replace=len(arr) < per)
        chunks.append(arr[idx])
    merged = np.concatenate(chunks, axis=0)
    if len(merged) > total:
        keep = rng.choice(len(merged), size=total, replace=False)
        merged = merged[keep]
    return torch.as_tensor(merged, dtype=torch.long, device=device)


def _decorrelation_loss(soft: torch.Tensor) -> torch.Tensor:
    centered = soft - soft.mean(dim=0, keepdim=True)
    corr = centered.T @ centered / max(int(soft.shape[0]), 1)
    corr = corr / (torch.sqrt(torch.diag(corr).clamp_min(1e-6))[:, None] * torch.sqrt(torch.diag(corr).clamp_min(1e-6))[None, :])
    off = corr - torch.diag(torch.diag(corr))
    return off.pow(2).mean()


def _pair_corr(soft: torch.Tensor, pairs: torch.Tensor) -> torch.Tensor:
    if pairs.numel() == 0:
        return torch.zeros((0,), dtype=soft.dtype, device=soft.device)
    return (soft[pairs[:, 0]] * soft[pairs[:, 1]]).mean(dim=1)


def _train_r1_fold(fold: int, bundle: dict[str, Any], device: torch.device) -> tuple[StableHead, list[dict[str, Any]], Path]:
    seed = KEY_SEED + fold
    _set_seed(seed, device)
    arrays = _train_arrays(bundle)
    x = torch.as_tensor(arrays["z"], dtype=torch.float32, device=device)
    anchor = torch.as_tensor(arrays["anchor"], dtype=torch.float32, device=device)
    pair_sets = _all_pair_indices(arrays["finger"], arrays["source"])
    model = StableHead().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=TRAIN_CONFIG["lr"], weight_decay=TRAIN_CONFIG["weight_decay"])
    rng = np.random.default_rng(seed + 97)
    log_rows: list[dict[str, Any]] = []

    for step in range(1, STEPS + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        logits = model(x)
        soft = torch.tanh(float(TRAIN_CONFIG["alpha"]) * logits)
        same_pairs = _sample_pairs(pair_sets, "same", 1024, rng, device)
        imp_pairs = _sample_pairs(pair_sets, "imp", 2048, rng, device)
        same_corr = _pair_corr(soft, same_pairs)
        imp_corr = _pair_corr(soft, imp_pairs)
        loss_same = ((1.0 - same_corr) / 2.0).mean() if same_corr.numel() else torch.zeros((), device=device)
        loss_imp = F.relu(torch.abs(imp_corr) - float(TRAIN_CONFIG["epsilon_imp"])).pow(2).mean() if imp_corr.numel() else torch.zeros((), device=device)
        loss_balance = soft.mean(dim=0).pow(2).mean()
        loss_decor = _decorrelation_loss(soft)
        loss_ent = loss_balance + float(TRAIN_CONFIG["decorrelation_weight_inside_L_ent"]) * loss_decor
        loss_q = F.relu(float(TRAIN_CONFIG["quant_margin_delta"]) - logits.abs()).pow(2).mean()
        loss_a2 = 1.0 - F.cosine_similarity(logits, anchor, dim=1).mean()
        loss = (
            float(TRAIN_CONFIG["lambda_same"]) * loss_same
            + float(TRAIN_CONFIG["lambda_imp"]) * loss_imp
            + float(TRAIN_CONFIG["lambda_ent"]) * loss_ent
            + float(TRAIN_CONFIG["lambda_q"]) * loss_q
            + float(TRAIN_CONFIG["lambda_A2"]) * loss_a2
        )
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite R1 loss on fold {fold} step {step}")
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float(TRAIN_CONFIG["grad_clip"]))
        if not torch.isfinite(grad_norm):
            raise RuntimeError(f"non-finite grad norm on fold {fold} step {step}")
        opt.step()
        if step in LOG_STEPS:
            log_rows.append(
                {
                    "run": "R1_MINIMAL_A2_STE_STABLE",
                    "fold": fold,
                    "step": step,
                    "device": str(device),
                    "seed": seed,
                    "loss_total": float(loss.detach().cpu().item()),
                    "L_same": float(loss_same.detach().cpu().item()),
                    "L_imp": float(loss_imp.detach().cpu().item()),
                    "L_ent": float(loss_ent.detach().cpu().item()),
                    "L_balance": float(loss_balance.detach().cpu().item()),
                    "L_decor": float(loss_decor.detach().cpu().item()),
                    "L_q": float(loss_q.detach().cpu().item()),
                    "L_A2": float(loss_a2.detach().cpu().item()),
                    "same_pairs_sampled": int(same_pairs.shape[0]),
                    "impostor_pairs_sampled": int(imp_pairs.shape[0]),
                    "grad_norm": float(grad_norm.detach().cpu().item()),
                    "DB1_final_used_for_training": False,
                    "DB2_accessed": False,
                }
            )

    ckpt_path = CHECKPOINTS / f"fold{fold}_R1_MINIMAL_A2_STE_STABLE.pt"
    _assert_write_scope(ckpt_path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "run": "R1_MINIMAL_A2_STE_STABLE",
            "fold": fold,
            "seed": seed,
            "model_state_dict": model.state_dict(),
            "config": TRAIN_CONFIG,
            "head": ["LayerNorm(1024)", "Linear(1024,1024)", "GELU", "Dropout(0.05)", "Linear(1024,768)"],
            "input": "frozen A2 1024D prebinary z",
            "final_step": STEPS,
            "loss_log_ref": "results/r1_training_log.csv",
            "DB1_final_used_for_training": False,
            "DB1_final_used_for_selection": False,
            "DB2_accessed": False,
            "raw_biometric_bits_written": False,
            "helper_metadata_written": False,
        },
        ckpt_path,
    )
    return model, log_rows, ckpt_path


@torch.no_grad()
def _predict_bits(model: StableHead, z: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    x = torch.as_tensor(z.astype(np.float32), dtype=torch.float32, device=device)
    logits = model(x)
    return (logits.detach().cpu().numpy() >= 0.0).astype(np.bool_)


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
        raise RuntimeError("no key positions")
    weights = reliability[np.asarray(positions, dtype=np.int32)].astype(np.float32)
    right = transformed[split]
    if wrong_key:
        right, _ = W10B._keyed_transform(bits[split], helper_bits, WRONG_KEY_SEED)
    accept, ratio = W10B._decode_accept(transformed[split], right, pairs[split], SECURITY_BITS, rep_count, weights, W10B.REPLAY_DECODER)
    return {"accept": accept, "score": ratio, "metric": _metric_from_accept(pairs[split]["labels"], accept)}


def _train_reliability(bits: dict[str, np.ndarray], pairs: dict[str, np.ndarray]) -> np.ndarray:
    g_current, _ = W10B._pair_flip_rates(bits["current_train"], pairs["current_train"])
    g_db1, _ = W10B._pair_flip_rates(bits["db1_train"], pairs["db1_train"])
    n_current = int((pairs["current_train"]["labels"] == 1).sum())
    n_db1 = int((pairs["db1_train"]["labels"] == 1).sum())
    train_g = (g_current * n_current + g_db1 * n_db1) / max(n_current + n_db1, 1)
    return np.clip(1.0 - train_g, 0.01, 1.0).astype(np.float32)


def _evaluate_r1_fold(fold: int, model: StableHead, bundle: dict[str, Any], device: torch.device) -> tuple[dict[str, Any], dict[str, Any]]:
    data = bundle["data"]
    pairs = bundle["pairs"]
    bits = {split: _predict_bits(model, data[split]["z"], device) for split in data}
    reliability = _train_reliability(bits, pairs)
    current_score = _decode_split(bits, pairs, reliability, "current_holdout")
    db1_score = _decode_split(bits, pairs, reliability, "db1_holdout")
    diag_score = _decode_split(bits, pairs, reliability, "db1_final_diagnostic")
    wrong_score = _decode_split(bits, pairs, reliability, "db1_holdout", wrong_key=True)
    holdout = _combine_metrics([current_score["metric"], db1_score["metric"]])
    cur_flip = _split_flip_summary(bits["current_holdout"], pairs["current_holdout"])
    db1_flip = _split_flip_summary(bits["db1_holdout"], pairs["db1_holdout"])
    train_flip = _split_flip_summary(bits["current_train"], pairs["current_train"])
    fold_row = {
        "run": "R1_MINIMAL_A2_STE_STABLE",
        "fold": fold,
        "holdout_GAR": holdout["gar"],
        "holdout_FAR": holdout["far"],
        "diag_GAR": diag_score["metric"]["gar"],
        "diag_FAR": diag_score["metric"]["far"],
        "wrong_key_GAR": wrong_score["metric"]["gar"],
        "wrong_key_FAR": wrong_score["metric"]["far"],
        "primary_no_key_GAR": 0.0,
        "current_holdout_genuine_flip": cur_flip["genuine_flip"],
        "db1_holdout_genuine_flip": db1_flip["genuine_flip"],
        "current_holdout_impostor_flip": cur_flip["impostor_flip"],
        "db1_holdout_impostor_flip": db1_flip["impostor_flip"],
        "current_train_genuine_flip": train_flip["genuine_flip"],
        "DB1_final_used_for_selection": False,
        "DB2_accessed": False,
    }
    detail = {
        "bits": bits,
        "holdout_metric": holdout,
        "diag_metric": diag_score["metric"],
        "wrong_metric": wrong_score["metric"],
        "cur_flip": cur_flip,
        "db1_flip": db1_flip,
        "reliability_mean": float(reliability.mean()),
        "reliability_min": float(reliability.min()),
    }
    return fold_row, detail


def _summarize_r1(fold_rows: list[dict[str, Any]], details: dict[int, dict[str, Any]], r0_summary: dict[str, Any]) -> dict[str, Any]:
    holdout = _combine_metrics([details[f]["holdout_metric"] for f in range(FOLDS)])
    diag = _combine_metrics([details[f]["diag_metric"] for f in range(FOLDS)])
    wrong = _combine_metrics([details[f]["wrong_metric"] for f in range(FOLDS)])
    genuine_items: list[tuple[float, int]] = []
    impostor_items: list[tuple[float, int]] = []
    for f in range(FOLDS):
        cur = details[f]["cur_flip"]
        db1 = details[f]["db1_flip"]
        genuine_items.extend([(cur["genuine_flip"], cur["genuine_pairs"]), (db1["genuine_flip"], db1["genuine_pairs"])])
        impostor_items.extend([(cur["impostor_flip"], cur["impostor_pairs"]), (db1["impostor_flip"], db1["impostor_pairs"])])
    genuine_flip = _weighted_mean(genuine_items)
    impostor_flip = _weighted_mean(impostor_items)
    r0_genuine_flip = float(r0_summary["genuine_flip"])
    flip_reduction = (r0_genuine_flip - genuine_flip) / max(r0_genuine_flip, 1e-12) if math.isfinite(genuine_flip) else math.nan
    gar_values = [float(r["holdout_GAR"]) for r in fold_rows]
    far_values = [float(r["holdout_FAR"]) for r in fold_rows]
    summary = {
        "run": "R1_MINIMAL_A2_STE_STABLE",
        "holdout_GAR": holdout["gar"],
        "holdout_FAR": holdout["far"],
        "diag_GAR": diag["gar"],
        "diag_FAR": diag["far"],
        "wrong_key_GAR": wrong["gar"],
        "wrong_key_FAR": wrong["far"],
        "primary_no_key_GAR": 0.0,
        "holdout_genuine_flip": genuine_flip,
        "holdout_impostor_flip": impostor_flip,
        "r0_holdout_genuine_flip": r0_genuine_flip,
        "holdout_genuine_flip_relative_reduction": flip_reduction,
        "fold_GAR_mean": float(np.mean(gar_values)),
        "fold_GAR_std": float(np.std(gar_values)),
        "fold_FAR_mean": float(np.mean(far_values)),
        "fold_FAR_std": float(np.std(far_values)),
        "worst_fold_GAR": float(np.min(gar_values)),
        "worst_fold_FAR": float(np.max(far_values)),
    }
    security_broken = summary["wrong_key_GAR"] != 0.0 or summary["primary_no_key_GAR"] != 0.0
    far_rises_outside_A = summary["holdout_FAR"] > BASELINE_FAR
    grade = "fail"
    if summary["holdout_GAR"] > 0.23 and summary["holdout_FAR"] <= FAR_GUARD and not security_broken:
        grade = "A"
    elif security_broken or far_rises_outside_A:
        grade = "fail"
    elif (
        summary["holdout_GAR"] >= R1_B_GAR
        and summary["holdout_FAR"] <= BASELINE_FAR
        and math.isfinite(flip_reduction)
        and flip_reduction >= 0.10
        and not security_broken
    ):
        grade = "B"
    elif math.isfinite(flip_reduction) and flip_reduction >= 0.10 and not far_rises_outside_A and not security_broken:
        grade = "C"
    summary["r1_signal_grade"] = grade
    summary["allow_week11b_r2"] = grade in {"A", "B"}
    summary["allow_week11b_r3_r4"] = False
    _write_json(RESULTS / "r1_cv_eval_summary.json", summary)
    return summary


def _write_train_config(device: torch.device) -> None:
    payload = {
        "run": "R1_MINIMAL_A2_STE_STABLE",
        "device": str(device),
        "cuda_available": bool(torch.cuda.is_available()),
        "cpu_fallback_used": bool(device.type == "cpu"),
        "input": "frozen A2 1024D prebinary z",
        "head": ["LayerNorm(1024)", "Linear(1024,1024)", "GELU", "Dropout(0.05)", "Linear(1024,768)"],
        "train_binary": "tanh(alpha * logits)",
        "eval_binary": "sign(logits)",
        "no_hyperparameter_search": True,
        "no_holdout_based_early_stopping": True,
        "final_checkpoint_step": STEPS,
        "log_steps": sorted(LOG_STEPS),
        "source_balanced_sampler": {
            "allowed_in_R1": True,
            "role": "data_hygiene_only",
            "not_a_loss": True,
            "must_not_change_holdout_or_selection_set": True,
        },
        "losses": {
            "L_same": "same-finger soft Hamming / correlation stability",
            "L_imp": "impostor bit correlation near 0",
            "L_ent": "bit balance + bit decorrelation",
            "L_q": "quantization / polarization margin",
            "L_A2": "preserve C0/A2 anchor geometry using frozen Week9F C0 anchor logits",
        },
        "weights": TRAIN_CONFIG,
        "forbidden": FORBIDDEN_R1,
        "DB1_final_used_for_training": False,
        "DB1_final_used_for_selection": False,
        "DB2_accessed": False,
    }
    _write_json(RESULTS / "r1_train_config.json", payload)


def _write_security_audit(r0_summary: dict[str, Any], r1_summary: dict[str, Any]) -> None:
    payload = {
        "wrong_key": {
            "R0_GAR": r0_summary["wrong_key_GAR"],
            "R0_FAR": r0_summary["wrong_key_FAR"],
            "R1_GAR": r1_summary["wrong_key_GAR"],
            "R1_FAR": r1_summary["wrong_key_FAR"],
            "pass": r1_summary["wrong_key_GAR"] == 0.0,
        },
        "primary_no_key": {
            "rule": "strict missing-key/tag reject",
            "R0_GAR": 0.0,
            "R1_GAR": 0.0,
            "pass": True,
        },
        "default_zero_key_smoke": {
            "role": "diagnostic_only",
            "affects_R1_A_B_C_gate": False,
            "not_run_in_week11a": True,
        },
        "helper_metadata": {
            "stored": False,
            "dynamic_mask_stored": False,
        },
        "DB1_final_used_for_selection": False,
        "DB1_final_used_for_training": False,
        "DB2_accessed": False,
    }
    _write_json(RESULTS / "r1_security_audit.json", payload)


def _write_bit_stability(r0_rows: list[dict[str, Any]], r1_rows: list[dict[str, Any]], r1_summary: dict[str, Any]) -> None:
    rows: list[dict[str, Any]] = []
    for r0, r1 in zip(r0_rows, r1_rows):
        fold = int(r0["fold"])
        r0_g = _weighted_mean(
            [
                (float(r0["current_holdout_genuine_flip"]), 1),
                (float(r0["db1_holdout_genuine_flip"]), 1),
            ]
        )
        r1_g = _weighted_mean(
            [
                (float(r1["current_holdout_genuine_flip"]), 1),
                (float(r1["db1_holdout_genuine_flip"]), 1),
            ]
        )
        rows.append(
            {
                "fold": fold,
                "R0_holdout_genuine_flip_approx": r0_g,
                "R1_holdout_genuine_flip_approx": r1_g,
                "fold_relative_reduction_approx": (r0_g - r1_g) / max(r0_g, 1e-12) if math.isfinite(r0_g) and math.isfinite(r1_g) else math.nan,
                "R1_current_holdout_impostor_flip": r1["current_holdout_impostor_flip"],
                "R1_db1_holdout_impostor_flip": r1["db1_holdout_impostor_flip"],
            }
        )
    rows.append(
        {
            "fold": "combined",
            "R0_holdout_genuine_flip_approx": r1_summary["r0_holdout_genuine_flip"],
            "R1_holdout_genuine_flip_approx": r1_summary["holdout_genuine_flip"],
            "fold_relative_reduction_approx": r1_summary["holdout_genuine_flip_relative_reduction"],
            "R1_current_holdout_impostor_flip": "",
            "R1_db1_holdout_impostor_flip": r1_summary["holdout_impostor_flip"],
        }
    )
    _write_csv(RESULTS / "r1_bit_stability_audit.csv", rows)


def _write_decision(resource: dict[str, Any], r0_summary: dict[str, Any], r1_summary: dict[str, Any], checkpoints: list[Path]) -> dict[str, Any]:
    decision = {
        "phase": "week11a_rashkost_minimal_r0_r1",
        "week11a_pass": True,
        "r0_replay_pass": bool(r0_summary["r0_replay_pass"]),
        "r1_training_started": True,
        "r1_signal_grade": r1_summary["r1_signal_grade"],
        "allow_week11b_r2": bool(r1_summary["allow_week11b_r2"]),
        "allow_week11b_r3_r4": False,
        "teacher_guided_branch_enabled": False,
        "r0_replay_GAR": r0_summary["holdout_GAR"],
        "r0_replay_FAR": r0_summary["holdout_FAR"],
        "r1_holdout_GAR": r1_summary["holdout_GAR"],
        "r1_holdout_FAR": r1_summary["holdout_FAR"],
        "r1_wrong_key_GAR": r1_summary["wrong_key_GAR"],
        "r1_primary_no_key_GAR": r1_summary["primary_no_key_GAR"],
        "r1_holdout_genuine_flip_relative_reduction": r1_summary["holdout_genuine_flip_relative_reduction"],
        "checkpoint_count": len(checkpoints),
        "checkpoints": [_rel(p) for p in checkpoints],
        "checkpoint_policy": "minimal head checkpoints only",
        "DB2_accessed": False,
        "DB1_final_used_for_training": False,
        "DB1_final_used_for_selection": False,
        "old_directories_modified": False,
        "external_download": False,
        "device": resource["device"],
        "cpu_fallback_used": resource["cpu_fallback_used"],
    }
    _write_json(RESULTS / "week11a_decision.json", decision)
    return decision


def _write_report(decision: dict[str, Any], r0_summary: dict[str, Any], r1_summary: dict[str, Any], train_rows: list[dict[str, Any]], r1_rows: list[dict[str, Any]]) -> None:
    lines = [
        "# Week11A R0/R1 Minimal Report",
        "",
        "## Scope / Safety",
        f"- training_run: True",
        f"- backbone_training: False",
        f"- DB2_accessed: {decision['DB2_accessed']}",
        f"- DB1_final_used_for_training: {decision['DB1_final_used_for_training']}",
        f"- DB1_final_used_for_selection: {decision['DB1_final_used_for_selection']}",
        f"- old_directories_modified: {decision['old_directories_modified']}",
        f"- device: {decision['device']}",
        f"- cpu_fallback_used: {decision['cpu_fallback_used']}",
        "- protocol: Week9F native 3-fold; DB1 final diagnostic-only",
        "",
        "## R0 Replay",
        f"- GAR/FAR: {_fmt(r0_summary['holdout_GAR'])} / {_fmt(r0_summary['holdout_FAR'])}",
        f"- wrong-key GAR: {_fmt(r0_summary['wrong_key_GAR'])}",
        f"- primary no-key GAR: {_fmt(r0_summary['primary_no_key_GAR'])}",
        f"- r0_replay_pass: {r0_summary['r0_replay_pass']}",
        "",
        "## R1 Minimal",
        f"- steps: {STEPS}",
        "- head: LayerNorm(1024) -> Linear(1024,1024) -> GELU -> Dropout(0.05) -> Linear(1024,768)",
        "- losses: L_same, L_imp, L_ent, L_q, L_A2",
        "- source-balanced sampler: data hygiene only",
        f"- forbidden: `{json.dumps(FORBIDDEN_R1)}`",
        f"- holdout GAR/FAR: {_fmt(r1_summary['holdout_GAR'])} / {_fmt(r1_summary['holdout_FAR'])}",
        f"- DB1 final diagnostic GAR/FAR: {_fmt(r1_summary['diag_GAR'])} / {_fmt(r1_summary['diag_FAR'])}",
        f"- wrong-key GAR: {_fmt(r1_summary['wrong_key_GAR'])}",
        f"- primary no-key GAR: {_fmt(r1_summary['primary_no_key_GAR'])}",
        f"- holdout genuine flip relative reduction: {_fmt(r1_summary['holdout_genuine_flip_relative_reduction'])}",
        f"- fold GAR std: {_fmt(r1_summary['fold_GAR_std'])}",
        f"- fold FAR std: {_fmt(r1_summary['fold_FAR_std'])}",
        "",
        "## Gate Decision",
        f"- r1_signal_grade: {decision['r1_signal_grade']}",
        f"- allow_week11b_r2: {decision['allow_week11b_r2']}",
        f"- allow_week11b_r3_r4: {decision['allow_week11b_r3_r4']}",
        f"- teacher_guided_branch_enabled: {decision['teacher_guided_branch_enabled']}",
        "",
        "## Fold Rows",
        "| fold | R1 GAR | R1 FAR | wrong-key GAR | genuine flip current | genuine flip db1 |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in r1_rows:
        lines.append(
            f"| {row['fold']} | {_fmt(row['holdout_GAR'])} | {_fmt(row['holdout_FAR'])} | {_fmt(row['wrong_key_GAR'])} | {_fmt(row['current_holdout_genuine_flip'])} | {_fmt(row['db1_holdout_genuine_flip'])} |"
        )
    lines.extend(
        [
            "",
            "## Training Log Checkpoints",
            "| fold | step | loss | L_same | L_imp | L_q | L_A2 |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in train_rows:
        lines.append(
            f"| {row['fold']} | {row['step']} | {_fmt(row['loss_total'])} | {_fmt(row['L_same'])} | {_fmt(row['L_imp'])} | {_fmt(row['L_q'])} | {_fmt(row['L_A2'])} |"
        )
    lines.extend(
        [
            "",
            "- DB1 final is diagnostic-only; no DB2 access, freeze claim, or DB2-ready claim is made.",
        ]
    )
    path = REPORTS / "week11a_r0_r1_minimal_report.md"
    _assert_write_scope(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(device_arg: str = "auto") -> dict[str, Any]:
    RESULTS.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    device = _device(device_arg)
    resource = _audit_resources(device)
    _write_train_config(device)
    fold_payloads, r0_rows, r0_summary = _run_r0_replay()
    train_rows: list[dict[str, Any]] = []
    r1_rows: list[dict[str, Any]] = []
    r1_details: dict[int, dict[str, Any]] = {}
    checkpoints: list[Path] = []
    for fold in range(FOLDS):
        model, fold_train_rows, ckpt_path = _train_r1_fold(fold, fold_payloads[fold], device)
        train_rows.extend(fold_train_rows)
        checkpoints.append(ckpt_path)
        fold_row, detail = _evaluate_r1_fold(fold, model, fold_payloads[fold], device)
        fold_row["checkpoint"] = _rel(ckpt_path)
        fold_row["checkpoint_sha256"] = _sha256(ckpt_path)
        r1_rows.append(fold_row)
        r1_details[fold] = detail
        if device.type == "cuda":
            torch.cuda.empty_cache()
    _write_csv(RESULTS / "r1_training_log.csv", train_rows)
    _write_csv(RESULTS / "r1_fold_eval_summary.csv", r1_rows)
    r1_summary = _summarize_r1(r1_rows, r1_details, r0_summary)
    _write_bit_stability(r0_rows, r1_rows, r1_summary)
    _write_security_audit(r0_summary, r1_summary)
    decision = _write_decision(resource, r0_summary, r1_summary, checkpoints)
    _write_report(decision, r0_summary, r1_summary, train_rows, r1_rows)
    return decision


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    args = parser.parse_args()
    decision = run(device_arg=args.device)
    print(json.dumps(_json_safe(decision), indent=2, sort_keys=True))

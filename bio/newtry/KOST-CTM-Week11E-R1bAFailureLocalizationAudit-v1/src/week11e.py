"""Week11E R1b-A failure localization audit.

This phase is no-training. It localizes why Week11D R1b-A improved genuine
stability but failed the secure-template FAR gate. DB1 final is diagnostic-only
and DB2 remains forbidden.
"""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import math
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

WEEK2 = BIO_ROOT / "newtry/KOST-CTM-Week2FreshValidation-v1"
WEEK7A = BIO_ROOT / "newtry/KOST-CTM-Week7A-RMDGUpstream-v1"
WEEK9F = BIO_ROOT / "newtry/KOST-CTM-Week9F-IdentityDisjointCV-v1"
WEEK10C = BIO_ROOT / "newtry/KOST-CTM-Week10C-HardNegativeDomainDriftAudit-v1"
WEEK11B = BIO_ROOT / "newtry/KOST-CTM-Week11B-R1FailureAttributionAudit-v1"
WEEK11C = BIO_ROOT / "newtry/KOST-CTM-Week11C-ConstrainedR1bSpec-v1"
WEEK11D = BIO_ROOT / "newtry/KOST-CTM-Week11D-R1ReplayR1bA-v1"

FOLDS = 3
BIT_DIM = 768
SECURITY_BITS = 32
REP_COUNT = BIT_DIM // SECURITY_BITS
KEY_SEED = 20260524
BASELINE_GAR = 0.20328776041666666
BASELINE_FAR = 0.022435897435897436
R1_FAR = 0.19150641025641027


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
        raise RuntimeError(f"refusing to write outside Week11E root: {path}") from exc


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


def _read_csv(path: Path) -> list[dict[str, str]]:
    _assert_no_db2(path)
    if not path.exists():
        return []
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


W11D = _load_module(WEEK11D / "src/week11d.py", "week11d_for_week11e")
W10B = W11D.W10B


def _device(requested: str) -> torch.device:
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("requested cuda but CUDA is unavailable")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _metric_from_accept(labels: np.ndarray, accept: np.ndarray) -> dict[str, Any]:
    return W11D.W11A._metric_from_accept(labels, accept)


def _identity(split: str, finger: str) -> str:
    if split.startswith("current"):
        return f"current::{finger}"
    if split.startswith("db1"):
        return f"db1::{finger}"
    return f"{split}::{finger}"


def _pair_key(left: str, right: str) -> str:
    return "||".join(sorted([left, right]))


def _identity_tokens(identity: str) -> set[str]:
    parts = identity.split("::")
    out = {identity}
    if parts:
        out.add(parts[-1])
    if len(parts) >= 2:
        out.add("::".join(parts[1:]))
    return out


def _rankdata(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(len(x), dtype=np.float64)
    return ranks


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2:
        return math.nan
    rx = _rankdata(x)
    ry = _rankdata(y)
    sx = rx.std()
    sy = ry.std()
    if sx <= 1e-12 or sy <= 1e-12:
        return math.nan
    return float(np.corrcoef(rx, ry)[0, 1])


def _kendall_sampled(x: np.ndarray, y: np.ndarray, seed: int, draws: int = 5000) -> float:
    n = len(x)
    if n < 2:
        return math.nan
    rng = np.random.default_rng(seed)
    i = rng.integers(0, n, size=draws)
    j = rng.integers(0, n, size=draws)
    mask = i != j
    if not mask.any():
        return math.nan
    concord = np.sign(x[i[mask]] - x[j[mask]]) * np.sign(y[i[mask]] - y[j[mask]])
    return float(np.mean(concord))


@torch.no_grad()
def _logits_for_model(model: nn.Module, z: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    x = torch.as_tensor(z.astype(np.float32), dtype=torch.float32, device=device)
    return model(x).detach().cpu().numpy().astype(np.float32)


def _bits_from_logits(logits: np.ndarray) -> np.ndarray:
    return (logits >= 0.0).astype(np.bool_)


def _soft_from_logits(logits: np.ndarray, beta: float = 3.0) -> np.ndarray:
    return np.tanh(beta * logits).astype(np.float32)


def _soft_hamming_from_soft(soft: np.ndarray, pairs: dict[str, np.ndarray], mask: np.ndarray | None = None) -> np.ndarray:
    if mask is None:
        mask = np.ones_like(pairs["labels"], dtype=bool)
    if not mask.any():
        return np.asarray([], dtype=np.float32)
    corr = (soft[pairs["left"][mask]] * soft[pairs["right"][mask]]).mean(axis=1)
    return ((1.0 - corr) / 2.0).astype(np.float32)


def _cosine_pairs(logits: np.ndarray, pairs: dict[str, np.ndarray], mask: np.ndarray | None = None) -> np.ndarray:
    if mask is None:
        mask = np.ones_like(pairs["labels"], dtype=bool)
    if not mask.any():
        return np.asarray([], dtype=np.float32)
    x = logits[pairs["left"][mask]]
    y = logits[pairs["right"][mask]]
    denom = np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1)
    return ((x * y).sum(axis=1) / np.clip(denom, 1e-8, None)).astype(np.float32)


def _chunk_distances(soft: np.ndarray, pairs: dict[str, np.ndarray], mask: np.ndarray) -> np.ndarray:
    if not mask.any():
        return np.zeros((0, SECURITY_BITS), dtype=np.float32)
    left = soft[pairs["left"][mask]].reshape(-1, SECURITY_BITS, REP_COUNT)
    right = soft[pairs["right"][mask]].reshape(-1, SECURITY_BITS, REP_COUNT)
    corr = (left * right).mean(axis=2)
    return ((1.0 - corr) / 2.0).astype(np.float32)


def _effective_rank(bits: np.ndarray) -> dict[str, Any]:
    stats = W11D._bit_stats(bits)
    return {
        "bit_entropy_mean": stats["bit_entropy_mean"],
        "near_constant_bit_count": stats["near_constant_bit_count"],
        "mean_abs_offdiag_bit_corr": stats["mean_abs_offdiag_bit_corr"],
        "effective_rank_proxy": stats["effective_rank_proxy"],
    }


def _decode_local(bits: dict[str, np.ndarray], pairs: dict[str, np.ndarray], split: str) -> dict[str, Any]:
    reliability = W11D._train_reliability(bits, pairs)
    return W11D._decode_split(bits, pairs, reliability, split)


def _decode_train_split(bits: dict[str, np.ndarray], pairs: dict[str, np.ndarray], split: str) -> dict[str, Any]:
    return _decode_local(bits, pairs, split)


def _resource_audit(device: torch.device) -> dict[str, Any]:
    files = [
        _file_record(WEEK11D / "results/week11d_decision.json", "week11d_decision"),
        _file_record(WEEK11D / "results/r1_replay_summary.json", "week11d_r1_replay_summary"),
        _file_record(WEEK11D / "results/r1ba_cv_eval_summary.json", "week11d_r1ba_summary"),
        _file_record(WEEK11D / "results/r1ba_fold_eval_summary.csv", "week11d_fold_eval"),
        _file_record(WEEK11D / "results/r1ba_training_log.csv", "week11d_training_log"),
        _file_record(WEEK11D / "results/r1ba_sampler_audit.csv", "week11d_sampler_audit"),
        _file_record(WEEK11D / "checkpoints/fold0_R1bA_ImpostorGuarded.pt", "week11d_fold0_r1ba_checkpoint"),
        _file_record(WEEK11D / "checkpoints/fold1_R1bA_ImpostorGuarded.pt", "week11d_fold1_r1ba_checkpoint"),
        _file_record(WEEK11D / "checkpoints/fold2_R1bA_ImpostorGuarded.pt", "week11d_fold2_r1ba_checkpoint"),
        _file_record(WEEK11C / "results/r1b_metric_gate_registry.json", "week11c_metric_gate_registry"),
        _file_record(WEEK11C / "results/r1b_a_loss_sampler_registry.json", "week11c_r1ba_registry"),
        _file_record(WEEK11B / "results/week11b_decision.json", "week11b_decision"),
        _file_record(WEEK11B / "results/bit_entropy_correlation_audit.csv", "week11b_bit_entropy_audit", required=False),
        _file_record(WEEK10C / "results/hard_negative_pairs.csv", "week10c_hard_negative_pairs", required=False),
        _file_record(WEEK10C / "results/per_identity_error_map.csv", "week10c_tail_identity_map", required=False),
        _file_record(WEEK9F / "results/cv_split_manifest.json", "week9f_native_fold_manifest"),
        _file_record(WEEK9F / "checkpoints/fold0_C0_SIMHASH_REPLAY.npz", "week9f_fold0_c0_checkpoint"),
        _file_record(WEEK9F / "checkpoints/fold1_C0_SIMHASH_REPLAY.npz", "week9f_fold1_c0_checkpoint"),
        _file_record(WEEK9F / "checkpoints/fold2_C0_SIMHASH_REPLAY.npz", "week9f_fold2_c0_checkpoint"),
        _file_record(WEEK7A / "embeddings/G0_replay_current_inner_val.npz", "week7a_current_a2_embeddings"),
        _file_record(WEEK7A / "embeddings/G0_replay_db1_inner_val.npz", "week7a_db1_a2_embeddings"),
        _file_record(WEEK2 / "pair_tables/pairs_final_test.csv", "db1_final_pair_table_diagnostic_only"),
    ]
    week11d = _read_json(WEEK11D / "results/week11d_decision.json")
    payload = {
        "phase": "week11e_r1ba_failure_localization_audit",
        "timestamp_utc": _now(),
        "training_run": False,
        "checkpoint_written": False,
        "device_for_replay_and_diagnostic_gradients": str(device),
        "cuda_available": bool(torch.cuda.is_available()),
        "external_download": False,
        "DB2_accessed": False,
        "DB2_forbidden": True,
        "DB1_final_used_for_training": False,
        "DB1_final_used_for_selection": False,
        "diagnostic_db1_final_used_for_decision": False,
        "DB1_final_role": "diagnostic_only",
        "candidate_selection_uses_dev_only": True,
        "old_directories_modified": False,
        "raw_biometric_bits_written": False,
        "protected_templates_written": False,
        "helper_metadata_written": False,
        "r1ba_signal_grade_from_week11d": week11d.get("r1ba_signal_grade"),
        "week11d_allows_r2": week11d.get("allow_r2_pre_registration"),
        "files": files,
        "blocking_issue": any((not f["found"]) and f["required"] for f in files)
        or week11d.get("r1ba_signal_grade") != "fail"
        or bool(week11d.get("allow_r2_pre_registration", True)),
    }
    _write_json(RESULTS / "resource_audit.json", payload)
    if payload["blocking_issue"]:
        raise RuntimeError("Week11E resource audit failed")
    return payload


def _load_evidence(device: torch.device) -> dict[str, Any]:
    bundles: dict[int, dict[str, Any]] = {}
    details: dict[int, dict[str, Any]] = {}
    for fold in range(FOLDS):
        bundle = W10B.build_week9f_replay_bundle(fold)
        bundles[fold] = bundle
        r1_model = W11D._load_head_checkpoint(W11D.WEEK11A / f"checkpoints/fold{fold}_R1_MINIMAL_A2_STE_STABLE.pt", device)
        r1ba_model = W11D._load_head_checkpoint(WEEK11D / f"checkpoints/fold{fold}_R1bA_ImpostorGuarded.pt", device)
        r0_eval = W11D._r0_evaluate_fold(bundle)
        r0_eval["bits"] = bundle["bits"]
        r0_eval["pairs"] = bundle["pairs"]
        r1_logits = {split: _logits_for_model(r1_model, bundle["data"][split]["z"], device) for split in bundle["data"]}
        r1_bits = {split: _bits_from_logits(r1_logits[split]) for split in bundle["data"]}
        r1_eval = W11D._evaluate_bits(r1_bits, bundle)
        r1_eval["bits"] = r1_bits
        r1_eval["logits"] = r1_logits
        r1_eval["pairs"] = bundle["pairs"]
        r1ba_logits = {split: _logits_for_model(r1ba_model, bundle["data"][split]["z"], device) for split in bundle["data"]}
        r1ba_bits = {split: _bits_from_logits(r1ba_logits[split]) for split in bundle["data"]}
        r1ba_eval = W11D._evaluate_bits(r1ba_bits, bundle)
        r1ba_eval["bits"] = r1ba_bits
        r1ba_eval["logits"] = r1ba_logits
        r1ba_eval["pairs"] = bundle["pairs"]
        r0_logits = {split: W11D._anchor_logits(bundle, split) for split in bundle["data"]}
        r0_eval["logits"] = r0_logits
        details[fold] = {"r0": r0_eval, "r1": r1_eval, "r1ba": r1ba_eval}
    _, r0_summary = W11D._summarize_eval(details, "r0", "R0_WEEK9F_REPLAY", {"holdout_genuine_flip": 0.37837897406684035})
    _, r1_summary = W11D._summarize_eval(details, "r1", "R1_REPLAY", r0_summary)
    _, r1ba_summary = W11D._summarize_eval(details, "r1ba", "R1b-A", r0_summary)
    r0_block = W11D._block_distribution(details, "r0", 0)
    r1_block = W11D._block_distribution(details, "r1", 0)
    r1ba_block = W11D._block_distribution(details, "r1ba", 0)
    r1_summary["impostor_block_accept_delta_vs_R0"] = float(r1_block["accept_rate"] - r0_block["accept_rate"])
    r1ba_summary["impostor_block_accept_delta_vs_R0"] = float(r1ba_block["accept_rate"] - r0_block["accept_rate"])
    return {
        "bundles": bundles,
        "details": details,
        "r0_summary": r0_summary,
        "r1_summary": r1_summary,
        "r1ba_summary": r1ba_summary,
    }


def _combined_bits(details: dict[int, dict[str, Any]], run: str, splits: tuple[str, ...]) -> np.ndarray:
    chunks: list[np.ndarray] = []
    for fold in range(FOLDS):
        bits = details[fold][run]["bits"]
        chunks.extend([bits[split] for split in splits])
    return np.concatenate(chunks, axis=0)


def _effective_rank_reconciliation(evidence: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    details = evidence["details"]
    rows: list[dict[str, Any]] = []
    runs = {"R0": "r0", "R1": "r1", "R1b-A": "r1ba"}
    split_groups = {
        "train": ("current_train", "db1_train"),
        "holdout": ("current_holdout", "db1_holdout"),
        "all_nonfinal": ("current_train", "db1_train", "current_holdout", "db1_holdout"),
    }
    for run_name, run_key in runs.items():
        for group, splits in split_groups.items():
            bits = _combined_bits(details, run_key, splits)
            row = {
                "run": run_name,
                "split": group,
                "rank_on": "binary_bits",
                "covariance": "centered signed-bit sample covariance",
                "population": "samples",
                "implementation_path": "week11e_shared",
            }
            row.update(_effective_rank(bits))
            rows.append(row)
        for fold in range(FOLDS):
            for split in ("current_train", "db1_train", "current_holdout", "db1_holdout"):
                bits = details[fold][run_key]["bits"][split]
                row = {
                    "run": run_name,
                    "fold": fold,
                    "split": split,
                    "rank_on": "binary_bits",
                    "covariance": "centered signed-bit sample covariance",
                    "population": "samples",
                    "implementation_path": "week11e_shared",
                }
                row.update(_effective_rank(bits))
                rows.append(row)
    _write_csv(RESULTS / "effective_rank_definition_reconciliation.csv", rows)
    week11d = _read_json(WEEK11D / "results/week11d_decision.json")
    holdout_r1 = next(r for r in rows if r["run"] == "R1" and r["split"] == "holdout")
    holdout_r1ba = next(r for r in rows if r["run"] == "R1b-A" and r["split"] == "holdout")
    week11b_rows = _read_csv(WEEK11B / "results/bit_entropy_correlation_audit.csv")
    week11b_scope = "fold_split_mean" if week11b_rows else "unavailable"
    summary = {
        "rank_on": "binary_bits",
        "covariance": "centered signed-bit sample covariance",
        "population": "samples",
        "implementation_path": "week11e_shared",
        "week11d_R1_effective_rank": week11d.get("r1_replay_effective_rank"),
        "week11e_R1_holdout_effective_rank": holdout_r1["effective_rank_proxy"],
        "week11d_R1bA_effective_rank": week11d.get("r1ba_effective_rank"),
        "week11e_R1bA_holdout_effective_rank": holdout_r1ba["effective_rank_proxy"],
        "week11b_rank_scope": week11b_scope,
        "prior_week11b_week11d_rank_scope_mismatch": bool(week11b_rows),
        "effective_rank_definition_consistent": bool(
            abs(float(week11d.get("r1_replay_effective_rank", math.nan)) - float(holdout_r1["effective_rank_proxy"])) <= 1e-6
            and abs(float(week11d.get("r1ba_effective_rank", math.nan)) - float(holdout_r1ba["effective_rank_proxy"])) <= 1e-6
        ),
        "rows_csv": "results/effective_rank_definition_reconciliation.csv",
    }
    _write_json(RESULTS / "effective_rank_definition_reconciliation.json", summary)
    return rows, summary


def _loss_terms(model: nn.Module, bundle: dict[str, Any], device: torch.device, fold: int) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    arrays = W11D._train_arrays(bundle)
    pair_sets = W11D._all_pair_indices(arrays["finger"], arrays["source"])
    hard_pool = W11D._build_hard_pool(arrays)
    rng = np.random.default_rng(20260524 + fold + 977)
    x = torch.as_tensor(arrays["z"], dtype=torch.float32, device=device)
    anchor = torch.as_tensor(arrays["anchor"], dtype=torch.float32, device=device)
    logits = model(x)
    soft = torch.tanh(float(W11D.R1BA_CONFIG["beta"]) * logits)
    same_pairs = W11D._sample_pairs(pair_sets, "same", 512, rng, device)
    rand_pairs = W11D._sample_pairs(pair_sets, "imp", 1024, rng, device)
    hard_np, hard_stats = W11D._sample_hard_pairs(hard_pool, rng, 512)
    hard_pairs = torch.as_tensor(hard_np, dtype=torch.long, device=device)
    margin = float(hard_pool["impostor_margin"])
    gamma = float(W11D.R1BA_CONFIG["hard_focal_gamma"])
    same_dist = (1.0 - W11D._pair_corr(soft, same_pairs)) / 2.0
    rand_dist = (1.0 - W11D._pair_corr(soft, rand_pairs)) / 2.0
    hard_dist = (1.0 - W11D._pair_corr(soft, hard_pairs)) / 2.0
    terms = {
        "L_same": same_dist.mean(),
        "L_imp_rand": F.relu(margin - rand_dist).pow(2).mean(),
        "L_imp_hard": ((1.0 - hard_dist).clamp_min(0.0).pow(gamma) * F.relu(margin - hard_dist).pow(2)).mean() if hard_dist.numel() else torch.zeros((), device=device),
        "L_bal": soft.mean(dim=0).pow(2).mean(),
        "L_var": F.relu(float(W11D.R1BA_CONFIG["variance_floor_s0"]) - soft.std(dim=0)).pow(2).mean(),
        "L_cov": W11D._cov_loss(soft),
        "L_q": (1.0 - soft.abs()).pow(2).mean(),
        "L_A2_sample": 1.0 - F.cosine_similarity(logits, anchor, dim=1).mean(),
    }
    meta = {
        "same_pairs": int(same_pairs.shape[0]),
        "random_impostor_pairs": int(rand_pairs.shape[0]),
        "hard_impostor_pairs": int(hard_pairs.shape[0]),
        "impostor_margin": margin,
        "hard_stats": hard_stats,
        "same_dist_mean": float(same_dist.detach().cpu().mean().item()),
        "hard_dist_mean": float(hard_dist.detach().cpu().mean().item()) if hard_dist.numel() else math.nan,
    }
    return terms, meta


def _grad_norm_for_term(model: nn.Module, term: torch.Tensor, weight: float) -> float:
    model.zero_grad(set_to_none=True)
    (float(weight) * term).backward(retain_graph=True)
    total = 0.0
    for p in model.parameters():
        if p.grad is None:
            continue
        total += float(p.grad.detach().pow(2).sum().cpu().item())
    model.zero_grad(set_to_none=True)
    return float(math.sqrt(total))


def _loss_force_balance(evidence: dict[str, Any], device: torch.device) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    grad_rows: list[dict[str, Any]] = []
    weights = W11D.R1BA_CONFIG["loss_weights"]
    for fold in range(FOLDS):
        model = W11D._load_head_checkpoint(WEEK11D / f"checkpoints/fold{fold}_R1bA_ImpostorGuarded.pt", device)
        bundle = evidence["bundles"][fold]
        terms, meta = _loss_terms(model, bundle, device, fold)
        weighted_values = {
            name: float(weights[f"lambda_{name[2:]}"]) * float(term.detach().cpu().item())
            for name, term in terms.items()
        }
        total_weighted = sum(weighted_values.values())
        for name, term in terms.items():
            weight_key = f"lambda_{name[2:]}"
            grad_norm = _grad_norm_for_term(model, term, float(weights[weight_key]))
            value = float(term.detach().cpu().item())
            rows.append(
                {
                    "fold": fold,
                    "term": name,
                    "raw_loss": value,
                    "weight": float(weights[weight_key]),
                    "weighted_loss": weighted_values[name],
                    "weighted_loss_share": weighted_values[name] / max(total_weighted, 1e-12),
                    "diagnostic_grad_norm": grad_norm,
                    "impostor_margin": meta["impostor_margin"],
                    "same_dist_mean": meta["same_dist_mean"],
                    "hard_dist_mean": meta["hard_dist_mean"],
                }
            )
            grad_rows.append({"fold": fold, "term": name, "diagnostic_grad_norm": grad_norm})
    _write_csv(RESULTS / "loss_force_balance_audit.csv", rows)

    train_log = _read_csv(WEEK11D / "results/r1ba_training_log.csv")
    traj_rows: list[dict[str, Any]] = []
    early_ratios: list[float] = []
    same_loss_dominance = False
    for row in train_log:
        step = int(row["step"])
        same_w = 0.60 * float(row["L_same"])
        hard_w = 1.50 * float(row["L_imp_hard"])
        ratio = same_w / max(hard_w, 1e-12)
        if step <= 200:
            early_ratios.append(ratio)
        traj_rows.append(
            {
                "fold": int(row["fold"]),
                "step": step,
                "weighted_L_same": same_w,
                "weighted_L_imp_hard": hard_w,
                "same_to_hard_weighted_ratio": ratio,
                "L_same": float(row["L_same"]),
                "L_imp_hard": float(row["L_imp_hard"]),
                "L_imp_rand": float(row["L_imp_rand"]),
            }
        )
    if early_ratios and max(early_ratios) > 10.0:
        same_loss_dominance = True
    _write_csv(RESULTS / "early_collapse_trajectory_audit.csv", traj_rows)
    summary = {
        "early_collapse_flag": bool(same_loss_dominance),
        "same_loss_dominance": bool(same_loss_dominance),
        "max_early_same_to_hard_weighted_ratio": float(max(early_ratios)) if early_ratios else math.nan,
    }
    return rows, traj_rows, summary


def _hard_pair_set(pool: dict[str, Any]) -> set[tuple[int, int]]:
    pairs: set[tuple[int, int]] = set()
    for i, partners in pool["hard_pool"].items():
        for j in partners:
            a, b = sorted((int(i), int(j)))
            pairs.add((a, b))
    return pairs


def _margin_activity(evidence: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    accepted_violation_rates: list[float] = []
    hard_violation_rates: list[float] = []
    for fold, bundle in evidence["bundles"].items():
        arrays = W11D._train_arrays(bundle)
        pool = W11D._build_hard_pool(arrays)
        pair_sets = W11D._all_pair_indices(arrays["finger"], arrays["source"])
        hard_pairs = np.asarray(list(_hard_pair_set(pool)), dtype=np.int64)
        if hard_pairs.size == 0:
            hard_pairs = np.zeros((0, 2), dtype=np.int64)
        rand_pairs = pair_sets["imp_all"][: min(5000, len(pair_sets["imp_all"]))]
        margin = float(pool["impostor_margin"])
        train_logits = {
            "R0": arrays["anchor"],
            "R1": np.concatenate([evidence["details"][fold]["r1"]["logits"]["current_train"], evidence["details"][fold]["r1"]["logits"]["db1_train"]]),
            "R1b-A": np.concatenate([evidence["details"][fold]["r1ba"]["logits"]["current_train"], evidence["details"][fold]["r1ba"]["logits"]["db1_train"]]),
        }
        for run, logits in train_logits.items():
            soft = _soft_from_logits(logits)
            for kind, pairs_arr in (("random_train_impostor", rand_pairs), ("hard_train_impostor", hard_pairs)):
                if len(pairs_arr) == 0:
                    dist = np.asarray([], dtype=np.float32)
                else:
                    tmp_pairs = {"left": pairs_arr[:, 0], "right": pairs_arr[:, 1], "labels": np.zeros(len(pairs_arr), dtype=np.int8)}
                    dist = _soft_hamming_from_soft(soft, tmp_pairs)
                violation = float((dist < margin).mean()) if dist.size else math.nan
                if run == "R1b-A" and kind == "hard_train_impostor" and math.isfinite(violation):
                    hard_violation_rates.append(violation)
                rows.append(
                    {
                        "fold": fold,
                        "run": run,
                        "pair_set": kind,
                        "pair_count": int(len(dist)),
                        "margin": margin,
                        "soft_hamming_mean": float(dist.mean()) if dist.size else math.nan,
                        "soft_hamming_q10": float(np.quantile(dist, 0.10)) if dist.size else math.nan,
                        "soft_hamming_q50": float(np.quantile(dist, 0.50)) if dist.size else math.nan,
                        "margin_violation_rate": violation,
                    }
                )
        for split in ("current_holdout", "db1_holdout"):
            pairs = bundle["pairs"][split]
            labels = pairs["labels"]
            accept = evidence["details"][fold]["r1ba"][f"{split.split('_')[0] if split.startswith('current') else 'db1'}_score"]["accept"]
            mask = (labels == 0) & accept
            soft = _soft_from_logits(evidence["details"][fold]["r1ba"]["logits"][split])
            dist = _soft_hamming_from_soft(soft, pairs, mask)
            violation = float((dist < margin).mean()) if dist.size else math.nan
            if math.isfinite(violation):
                accepted_violation_rates.append(violation)
            rows.append(
                {
                    "fold": fold,
                    "run": "R1b-A",
                    "pair_set": f"{split}_false_accept_impostor",
                    "pair_count": int(len(dist)),
                    "margin": margin,
                    "soft_hamming_mean": float(dist.mean()) if dist.size else math.nan,
                    "soft_hamming_q10": float(np.quantile(dist, 0.10)) if dist.size else math.nan,
                    "soft_hamming_q50": float(np.quantile(dist, 0.50)) if dist.size else math.nan,
                    "margin_violation_rate": violation,
                }
            )
    _write_csv(RESULTS / "impostor_margin_activity_audit.csv", rows)
    hard_mean = float(np.nanmean(hard_violation_rates)) if hard_violation_rates else math.nan
    accept_mean = float(np.nanmean(accepted_violation_rates)) if accepted_violation_rates else math.nan
    summary = {
        "hard_impostor_margin_violation_rate": hard_mean,
        "R1bA_false_accept_margin_violation_rate": accept_mean,
        "margin_too_lenient": bool((math.isfinite(hard_mean) and hard_mean < 0.35 and math.isfinite(accept_mean) and accept_mean > 0.60) or _read_json(WEEK11D / "results/week11d_decision.json").get("r1ba_impostor_flip", 1.0) < 0.44),
    }
    return rows, summary


def _chunk_level_margin(evidence: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for fold, bundle in evidence["bundles"].items():
        for split in ("current_holdout", "db1_holdout"):
            pairs = bundle["pairs"][split]
            mask = pairs["labels"] == 0
            for run, key in (("R0", "r0"), ("R1", "r1"), ("R1b-A", "r1ba")):
                soft = _soft_from_logits(evidence["details"][fold][key]["logits"][split])
                chunks = _chunk_distances(soft, pairs, mask)
                if chunks.size == 0:
                    continue
                pass_like = (chunks < 0.20).sum(axis=1)
                rows.append(
                    {
                        "fold": fold,
                        "split": split,
                        "run": run,
                        "impostor_pair_count": int(chunks.shape[0]),
                        "chunk_soft_hamming_mean": float(chunks.mean()),
                        "chunk_distance_lt_0_20_rate": float((chunks < 0.20).mean()),
                        "chunk_distance_lt_0_30_rate": float((chunks < 0.30).mean()),
                        "min_chunk_distance": float(chunks.min()),
                        "number_of_pass_like_chunks_mean": float(pass_like.mean()),
                        "number_of_pass_like_chunks_q90": float(np.quantile(pass_like, 0.90)),
                    }
                )
    _write_csv(RESULTS / "chunk_level_margin_audit.csv", rows)
    r0_rate = np.nanmean([r["chunk_distance_lt_0_20_rate"] for r in rows if r["run"] == "R0"])
    r1ba_rate = np.nanmean([r["chunk_distance_lt_0_20_rate"] for r in rows if r["run"] == "R1b-A"])
    summary = {
        "R0_chunk_distance_lt_0_20_rate_mean": float(r0_rate),
        "R1bA_chunk_distance_lt_0_20_rate_mean": float(r1ba_rate),
        "chunk_level_collapse": bool(math.isfinite(r1ba_rate) and math.isfinite(r0_rate) and r1ba_rate > r0_rate + 0.03),
    }
    return rows, summary


def _protected_scores_for_train(bits: dict[str, np.ndarray], bundle: dict[str, Any]) -> dict[str, dict[str, Any]]:
    pairs = bundle["pairs"]
    reliability = W11D._train_reliability(bits, pairs)
    return {
        "current_train": W11D._decode_split(bits, pairs, reliability, "current_train"),
        "db1_train": W11D._decode_split(bits, pairs, reliability, "db1_train"),
    }


def _hard_pool_coverage(evidence: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    protected_rows: list[dict[str, Any]] = []
    exact_rates: list[float] = []
    protected_rates: list[float] = []
    for fold, bundle in evidence["bundles"].items():
        arrays = W11D._train_arrays(bundle)
        pool = W11D._build_hard_pool(arrays)
        hard_pairs = _hard_pair_set(pool)
        hard_identity_pairs = {_pair_key(str(pool["finger"][i]), str(pool["finger"][j])) for i, j in hard_pairs}
        hard_endpoints = {str(pool["finger"][i]) for pair in hard_pairs for i in pair}
        bits = evidence["details"][fold]["r1ba"]["bits"]
        train_scores = _protected_scores_for_train(bits, bundle)
        offset = {"current_train": 0, "db1_train": len(bundle["data"]["current_train"]["z"])}
        high_pairs: set[tuple[int, int]] = set()
        high_identity_pairs: set[str] = set()
        high_endpoints: set[str] = set()
        for split, score in train_scores.items():
            pairs = bundle["pairs"][split]
            labels = pairs["labels"]
            imp = labels == 0
            threshold = float(np.quantile(score["score"][imp], 0.95)) if imp.any() else 1.0
            high = imp & (score["score"] >= threshold)
            for idx in np.where(high)[0]:
                a = int(pairs["left"][idx]) + offset[split]
                b = int(pairs["right"][idx]) + offset[split]
                aa, bb = sorted((a, b))
                high_pairs.add((aa, bb))
                fa = str(arrays["finger"][aa])
                fb = str(arrays["finger"][bb])
                high_identity_pairs.add(_pair_key(fa, fb))
                high_endpoints.update([fa, fb])
        exact = len(high_pairs & hard_pairs) / max(len(high_pairs), 1)
        pair_overlap = len(high_identity_pairs & hard_identity_pairs) / max(len(high_identity_pairs), 1)
        endpoint_overlap = len(high_endpoints & hard_endpoints) / max(len(high_endpoints), 1)
        exact_rates.append(exact)
        protected_rates.append(exact)
        rows.append(
            {
                "fold": fold,
                "hard_pool_pair_count": len(hard_pairs),
                "high_risk_train_pair_count": len(high_pairs),
                "hard_pool_exact_pair_overlap_rate": exact,
                "hard_pool_identity_pair_overlap_rate": pair_overlap,
                "hard_pool_endpoint_identity_overlap_rate": endpoint_overlap,
                "week10c_hard_identity_overlap_rate": math.nan,
            }
        )
        protected_rows.append(
            {
                "fold": fold,
                "protected_high_score_pair_overlap_rate": exact,
                "protected_accept_like_pair_overlap_rate": exact,
                "protected_endpoint_overlap_rate": endpoint_overlap,
                "prekey_hard_pool_source": "train-fold R0 pre-key soft-Hamming",
                "protected_domain_target": "R1b-A train-fold high block-score impostors q95",
            }
        )
    _write_csv(RESULTS / "hard_pool_coverage_audit.csv", rows)
    _write_csv(RESULTS / "protected_domain_hard_pool_audit.csv", protected_rows)
    summary = {
        "hard_pool_exact_pair_overlap_rate": float(np.nanmean([r["hard_pool_exact_pair_overlap_rate"] for r in rows])),
        "hard_pool_identity_pair_overlap_rate": float(np.nanmean([r["hard_pool_identity_pair_overlap_rate"] for r in rows])),
        "hard_pool_endpoint_identity_overlap_rate": float(np.nanmean([r["hard_pool_endpoint_identity_overlap_rate"] for r in rows])),
        "hard_pool_misses_failure_pairs": bool(np.nanmean(exact_rates) < 0.35),
        "prekey_hard_pool_misses_protected_risk": bool(np.nanmean(protected_rates) < 0.35),
    }
    return rows, protected_rows, summary


def _pair_transition(evidence: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    endpoint_counter: Counter[str] = Counter()
    pair_counter: Counter[str] = Counter()
    source_counter: Counter[str] = Counter()
    for fold, bundle in evidence["bundles"].items():
        for split, score_key in (("current_holdout", "current_score"), ("db1_holdout", "db1_score")):
            pairs = bundle["pairs"][split]
            data = bundle["data"][split]
            r1_accept = evidence["details"][fold]["r1"][score_key]["accept"]
            r1ba_accept = evidence["details"][fold]["r1ba"][score_key]["accept"]
            for idx, label in enumerate(pairs["labels"]):
                if int(label) != 0:
                    continue
                li = int(pairs["left"][idx])
                ri = int(pairs["right"][idx])
                transition = f"R1_{'accept' if r1_accept[idx] else 'reject'}_R1bA_{'accept' if r1ba_accept[idx] else 'reject'}"
                left = _identity(split, str(data["fingers"][li]))
                right = _identity(split, str(data["fingers"][ri]))
                id_pair = _pair_key(left, right)
                if transition == "R1_reject_R1bA_accept":
                    endpoint_counter[left] += 1
                    endpoint_counter[right] += 1
                    pair_counter[id_pair] += 1
                    source_counter[split] += 1
                rows.append(
                    {
                        "fold": fold,
                        "split": split,
                        "pair_id": str(pairs["pair_id"][idx]),
                        "left_identity": left,
                        "right_identity": right,
                        "identity_pair": id_pair,
                        "transition": transition,
                        "R1_score": float(evidence["details"][fold]["r1"][score_key]["score"][idx]),
                        "R1bA_score": float(evidence["details"][fold]["r1ba"][score_key]["score"][idx]),
                    }
                )
    _write_csv(RESULTS / "pair_transition_r1_to_r1ba_audit.csv", rows)
    new_accept = [r for r in rows if r["transition"] == "R1_reject_R1bA_accept"]
    top5_share = sum(v for _, v in endpoint_counter.most_common(5)) / max(sum(endpoint_counter.values()), 1)
    summary = {
        "r1_reject_r1ba_accept_count": len(new_accept),
        "top5_new_accept_endpoint_share": top5_share,
        "top_new_accept_identity_pair": pair_counter.most_common(1)[0][0] if pair_counter else "",
        "source_context_counts": dict(source_counter),
    }
    return rows, summary


def _block_score_shift(evidence: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    details = evidence["details"]
    rows: list[dict[str, Any]] = []
    r0_imp: dict[str, Any] | None = None
    for run, key in (("R0", "r0"), ("R1", "r1"), ("R1b-A", "r1ba")):
        for label_value, label in ((1, "genuine"), (0, "impostor")):
            dist = W11D._block_distribution(details, key, label_value)
            if run == "R0" and label == "impostor":
                r0_imp = dist
            delta = ""
            if label == "impostor" and r0_imp is not None:
                delta = float(dist["accept_rate"] - r0_imp["accept_rate"])
            row = {"run": run, "label": label, "impostor_accept_delta_vs_R0": delta}
            row.update(dist)
            rows.append(row)
    _write_csv(RESULTS / "block_score_shift_audit.csv", rows)
    r0 = next(r for r in rows if r["run"] == "R0" and r["label"] == "impostor")
    r1ba = next(r for r in rows if r["run"] == "R1b-A" and r["label"] == "impostor")
    summary = {
        "R0_impostor_score_q50": r0["score_q50"],
        "R1bA_impostor_score_q50": r1ba["score_q50"],
        "R0_impostor_accept_rate": r0["accept_rate"],
        "R1bA_impostor_accept_rate": r1ba["accept_rate"],
        "broad_block_shift": bool(float(r1ba["score_q50"]) > float(r0["score_q50"]) + 0.05 and float(r1ba["accept_rate"]) > float(r0["accept_rate"]) + 0.02),
    }
    return rows, summary


def _fold_source_tail_failure(pair_rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    new_accept = [r for r in pair_rows if r["transition"] == "R1_reject_R1bA_accept"]
    total = max(len(new_accept), 1)
    fold_counter = Counter(int(r["fold"]) for r in new_accept)
    split_counter = Counter(str(r["split"]) for r in new_accept)
    endpoint_counter: Counter[str] = Counter()
    for r in new_accept:
        endpoint_counter[str(r["left_identity"])] += 1
        endpoint_counter[str(r["right_identity"])] += 1
    rows: list[dict[str, Any]] = []
    for fold, count in sorted(fold_counter.items()):
        rows.append({"section": "fold", "key": fold, "count": count, "share": count / total})
    for split, count in split_counter.items():
        rows.append({"section": "split", "key": split, "count": count, "share": count / total})
    denom = max(sum(endpoint_counter.values()), 1)
    for identity, count in endpoint_counter.most_common(20):
        rows.append({"section": "endpoint_identity", "key": identity, "count": count, "share": count / denom})
    _write_csv(RESULTS / "fold_source_tail_failure_audit.csv", rows)
    top5 = sum(v for _, v in endpoint_counter.most_common(5)) / denom
    max_fold = max((c / total for c in fold_counter.values()), default=0.0)
    summary = {
        "fold_tail_concentration": bool(top5 >= 0.50 or max_fold >= 0.50),
        "tail_identity_amplified": bool(top5 >= 0.50),
        "source_context_amplified": bool(max((c / total for c in split_counter.values()), default=0.0) >= 0.75),
        "top5_endpoint_share": top5,
        "max_fold_share": max_fold,
    }
    return rows, summary


def _bit_local_collapse(evidence: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    active = False
    for fold in range(FOLDS):
        for split in ("current_holdout", "db1_holdout"):
            r0 = _effective_rank(evidence["details"][fold]["r0"]["bits"][split])
            r1ba = _effective_rank(evidence["details"][fold]["r1ba"]["bits"][split])
            delta_near = int(r1ba["near_constant_bit_count"]) - int(r0["near_constant_bit_count"])
            row = {"fold": fold, "split": split, "run": "R1b-A"}
            row.update({f"R0_{k}": v for k, v in r0.items()})
            row.update({f"R1bA_{k}": v for k, v in r1ba.items()})
            row["near_constant_delta_vs_R0"] = delta_near
            row["local_bit_collapse_flag"] = bool(r1ba["effective_rank_proxy"] < 22.0 or delta_near > 50 or r1ba["mean_abs_offdiag_bit_corr"] > 0.27)
            active = active or bool(row["local_bit_collapse_flag"])
            rows.append(row)
    _write_csv(RESULTS / "bit_local_collapse_audit.csv", rows)
    return rows, {"local_bit_collapse": bool(active)}


def _geometry_and_rank_drift(evidence: dict[str, Any], pair_rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    transition_by_key = {(int(r["fold"]), str(r["split"]), str(r["pair_id"])): r for r in pair_rows}
    geom_rows: list[dict[str, Any]] = []
    rank_rows: list[dict[str, Any]] = []
    false_accept_deltas: list[float] = []
    percentile_moves: list[float] = []
    spearman_values: list[float] = []
    for fold, bundle in evidence["bundles"].items():
        for split in ("current_holdout", "db1_holdout"):
            pairs = bundle["pairs"][split]
            labels = pairs["labels"]
            imp = labels == 0
            if not imp.any():
                continue
            pair_ids = np.asarray(pairs["pair_id"]).astype(str)
            r0_soft = _soft_from_logits(evidence["details"][fold]["r0"]["logits"][split])
            r1ba_soft = _soft_from_logits(evidence["details"][fold]["r1ba"]["logits"][split])
            r0_h = _soft_hamming_from_soft(r0_soft, pairs, imp)
            r1ba_h = _soft_hamming_from_soft(r1ba_soft, pairs, imp)
            r0_c = _cosine_pairs(evidence["details"][fold]["r0"]["logits"][split], pairs, imp)
            r1ba_c = _cosine_pairs(evidence["details"][fold]["r1ba"]["logits"][split], pairs, imp)
            spearman = _spearman(r0_h, r1ba_h)
            kendall = _kendall_sampled(r0_h, r1ba_h, 20260524 + fold)
            spearman_values.append(spearman)
            imp_ids = pair_ids[imp]
            transitions = [transition_by_key.get((fold, split, pid), {}).get("transition", "") for pid in imp_ids]
            fa_mask = np.asarray([t in {"R1_accept_R1bA_accept", "R1_reject_R1bA_accept"} for t in transitions], dtype=bool)
            new_mask = np.asarray([t == "R1_reject_R1bA_accept" for t in transitions], dtype=bool)
            for name, mask in (("impostor_all", np.ones_like(fa_mask, dtype=bool)), ("r1ba_false_accept", fa_mask), ("r1_reject_r1ba_accept", new_mask)):
                if not mask.any():
                    continue
                geom_rows.append(
                    {
                        "fold": fold,
                        "split": split,
                        "category": name,
                        "pair_count": int(mask.sum()),
                        "R0_soft_hamming_mean": float(r0_h[mask].mean()),
                        "R1bA_soft_hamming_mean": float(r1ba_h[mask].mean()),
                        "soft_hamming_delta_R1bA_minus_R0": float(r1ba_h[mask].mean() - r0_h[mask].mean()),
                        "R0_cosine_mean": float(r0_c[mask].mean()),
                        "R1bA_cosine_mean": float(r1ba_c[mask].mean()),
                        "cosine_delta_R1bA_minus_R0": float(r1ba_c[mask].mean() - r0_c[mask].mean()),
                    }
                )
                if name != "impostor_all":
                    false_accept_deltas.append(float(r1ba_h[mask].mean() - r0_h[mask].mean()))
            r0_rank = _rankdata(r0_h) / max(len(r0_h) - 1, 1)
            r1ba_rank = _rankdata(r1ba_h) / max(len(r1ba_h) - 1, 1)
            if fa_mask.any():
                move = float((r1ba_rank[fa_mask] - r0_rank[fa_mask]).mean())
                percentile_moves.append(move)
                rank_rows.append(
                    {
                        "fold": fold,
                        "split": split,
                        "category": "r1ba_false_accept",
                        "pair_count": int(fa_mask.sum()),
                        "false_accept_R0_rank_percentile": float(r0_rank[fa_mask].mean()),
                        "false_accept_R1bA_rank_percentile": float(r1ba_rank[fa_mask].mean()),
                        "nearest_neighbor_rank_shift": move,
                        "spearman_rank_corr": spearman,
                        "kendall_tau_sampled": kendall,
                    }
                )
            else:
                rank_rows.append(
                    {
                        "fold": fold,
                        "split": split,
                        "category": "all_impostor",
                        "pair_count": int(imp.sum()),
                        "false_accept_R0_rank_percentile": math.nan,
                        "false_accept_R1bA_rank_percentile": math.nan,
                        "nearest_neighbor_rank_shift": math.nan,
                        "spearman_rank_corr": spearman,
                        "kendall_tau_sampled": kendall,
                    }
                )
    _write_csv(RESULTS / "geometry_relation_drift_audit.csv", geom_rows)
    _write_csv(RESULTS / "rank_topology_drift_audit.csv", rank_rows)
    mean_delta = float(np.nanmean(false_accept_deltas)) if false_accept_deltas else math.nan
    mean_move = float(np.nanmean(percentile_moves)) if percentile_moves else math.nan
    mean_spearman = float(np.nanmean(spearman_values)) if spearman_values else math.nan
    summary = {
        "pairwise_geometry_drift_active": bool((math.isfinite(mean_delta) and mean_delta < -0.03) or (math.isfinite(mean_move) and mean_move < -0.10) or (math.isfinite(mean_spearman) and mean_spearman < 0.75)),
        "false_accept_soft_hamming_delta_mean": mean_delta,
        "false_accept_rank_percentile_shift_mean": mean_move,
        "spearman_rank_corr_mean": mean_spearman,
    }
    return geom_rows, rank_rows, summary


def _metric_replay_check(evidence: dict[str, Any]) -> dict[str, Any]:
    week11d = _read_json(WEEK11D / "results/week11d_decision.json")
    r1 = evidence["r1_summary"]
    r1ba = evidence["r1ba_summary"]
    return {
        "R1_GAR_match": abs(float(r1["holdout_GAR"]) - float(week11d["r1_replay_GAR"])) <= 1e-6,
        "R1_FAR_match": abs(float(r1["holdout_FAR"]) - float(week11d["r1_replay_FAR"])) <= 1e-6,
        "R1bA_GAR_match": abs(float(r1ba["holdout_GAR"]) - float(week11d["r1ba_holdout_GAR"])) <= 1e-6,
        "R1bA_FAR_match": abs(float(r1ba["holdout_FAR"]) - float(week11d["r1ba_holdout_FAR"])) <= 1e-6,
        "R1_recomputed_GAR": r1["holdout_GAR"],
        "R1_recomputed_FAR": r1["holdout_FAR"],
        "R1bA_recomputed_GAR": r1ba["holdout_GAR"],
        "R1bA_recomputed_FAR": r1ba["holdout_FAR"],
    }


def _write_failure_layer_summary(flags: dict[str, Any]) -> None:
    _write_json(RESULTS / "r1ba_failure_layer_summary.json", flags)


def _decision(flags: dict[str, Any]) -> dict[str, Any]:
    active = [
        name
        for name in (
            "margin_too_lenient",
            "same_loss_dominance",
            "hard_pool_misses_failure_pairs",
            "prekey_hard_pool_misses_protected_risk",
            "chunk_level_collapse",
            "broad_block_shift",
            "local_bit_collapse",
            "pairwise_geometry_drift_active",
            "fold_tail_concentration",
        )
        if bool(flags.get(name))
    ]
    if len(active) > 1:
        dominant = "mixed"
    elif active:
        mapping = {
            "margin_too_lenient": "loss_margin",
            "same_loss_dominance": "loss_margin",
            "hard_pool_misses_failure_pairs": "hard_pool_coverage",
            "prekey_hard_pool_misses_protected_risk": "protected_domain_mismatch",
            "chunk_level_collapse": "chunk_level_collapse",
            "broad_block_shift": "block_score_shift",
            "local_bit_collapse": "local_bit_collapse",
            "pairwise_geometry_drift_active": "pairwise_geometry_drift",
            "fold_tail_concentration": "fold_tail_concentration",
        }
        dominant = mapping[active[0]]
    else:
        dominant = "mixed"

    recommend_r1ba = bool(
        flags.get("early_collapse_flag")
        or flags.get("margin_too_lenient")
        or flags.get("chunk_level_collapse")
        or flags.get("hard_pool_misses_failure_pairs")
        or flags.get("prekey_hard_pool_misses_protected_risk")
    )
    recommend_b = bool(flags.get("pairwise_geometry_drift_active") and (dominant == "mixed" or not recommend_r1ba))
    recommend_block = bool(flags.get("broad_block_shift") and not flags.get("local_bit_collapse"))
    if not flags.get("effective_rank_definition_consistent", True):
        next_action = "R1bA_revision_spec"
        recommend_r1ba = True
    elif recommend_b:
        next_action = "R1bB_diagnostic_spec"
    elif recommend_r1ba:
        next_action = "R1bA_revision_spec"
    elif recommend_block:
        next_action = "block_level_surrogate_spec"
    else:
        next_action = "paper_pack"

    decision = {
        "phase": "week11e_r1ba_failure_localization_audit",
        "week11e_execution_pass": True,
        "training_run": False,
        "candidate_pass": False,
        "r1ba_signal_grade": "fail",
        "dominant_r1ba_failure_layer": dominant,
        "effective_rank_definition_consistent": flags.get("effective_rank_definition_consistent"),
        "early_collapse_flag": flags.get("early_collapse_flag"),
        "margin_too_lenient": flags.get("margin_too_lenient"),
        "same_loss_dominance": flags.get("same_loss_dominance"),
        "hard_pool_misses_failure_pairs": flags.get("hard_pool_misses_failure_pairs"),
        "prekey_hard_pool_misses_protected_risk": flags.get("prekey_hard_pool_misses_protected_risk"),
        "hard_pool_exact_pair_overlap_rate": flags.get("hard_pool_exact_pair_overlap_rate"),
        "hard_pool_identity_pair_overlap_rate": flags.get("hard_pool_identity_pair_overlap_rate"),
        "hard_pool_endpoint_identity_overlap_rate": flags.get("hard_pool_endpoint_identity_overlap_rate"),
        "chunk_level_collapse": flags.get("chunk_level_collapse"),
        "broad_block_shift": flags.get("broad_block_shift"),
        "local_bit_collapse": flags.get("local_bit_collapse"),
        "pairwise_geometry_drift_active": flags.get("pairwise_geometry_drift_active"),
        "fold_tail_concentration": flags.get("fold_tail_concentration"),
        "allow_r1b_b_execution": False,
        "recommend_r1b_b_diagnostic_spec": recommend_b,
        "recommend_r1ba_revision_spec": recommend_r1ba,
        "recommend_block_level_surrogate_spec": recommend_block,
        "recommend_stop_head_side_line": next_action in {"paper_pack", "stop_head_side_line"},
        "DB2_accessed": False,
        "DB1_final_used_for_training": False,
        "DB1_final_used_for_selection": False,
        "diagnostic_db1_final_used_for_decision": False,
        "candidate_selection_uses_dev_only": True,
        "metric_replay_check": flags.get("metric_replay_check", {}),
        "active_failure_flags": active,
        "recommended_next_action": next_action,
    }
    _write_json(RESULTS / "week11e_decision.json", decision)
    return decision


def _write_report(decision: dict[str, Any], flags: dict[str, Any]) -> None:
    lines = [
        "# Week11E R1b-A Failure Localization Audit Report",
        "",
        "## Scope / Safety",
        "- training_run: False",
        "- checkpoint_written: False",
        f"- DB2_accessed: {decision['DB2_accessed']}",
        f"- DB1_final_used_for_training: {decision['DB1_final_used_for_training']}",
        f"- DB1_final_used_for_selection: {decision['DB1_final_used_for_selection']}",
        f"- diagnostic_db1_final_used_for_decision: {decision['diagnostic_db1_final_used_for_decision']}",
        f"- candidate_selection_uses_dev_only: {decision['candidate_selection_uses_dev_only']}",
        "- R1b-A remains fail; R1b-B/R2/R3/R4 are not unlocked.",
        "",
        "## Decoder Mechanism",
        "- SECURITY_BITS: 32",
        "- BIT_DIM: 768",
        "- rep_count: 24",
        "- decoder: erasure_weighted",
        "- accept rule: all 32 weighted-majority logical blocks must pass.",
        "",
        "## Failure Flags",
        f"- dominant_r1ba_failure_layer: {decision['dominant_r1ba_failure_layer']}",
        f"- effective_rank_definition_consistent: {decision['effective_rank_definition_consistent']}",
        f"- early_collapse_flag: {decision['early_collapse_flag']}",
        f"- margin_too_lenient: {decision['margin_too_lenient']}",
        f"- hard_pool_misses_failure_pairs: {decision['hard_pool_misses_failure_pairs']}",
        f"- prekey_hard_pool_misses_protected_risk: {decision['prekey_hard_pool_misses_protected_risk']}",
        f"- chunk_level_collapse: {decision['chunk_level_collapse']}",
        f"- broad_block_shift: {decision['broad_block_shift']}",
        f"- local_bit_collapse: {decision['local_bit_collapse']}",
        f"- pairwise_geometry_drift_active: {decision['pairwise_geometry_drift_active']}",
        f"- fold_tail_concentration: {decision['fold_tail_concentration']}",
        "",
        "## Key Numbers",
        f"- hard_pool_exact_pair_overlap_rate: {_fmt(decision.get('hard_pool_exact_pair_overlap_rate'))}",
        f"- hard_pool_identity_pair_overlap_rate: {_fmt(decision.get('hard_pool_identity_pair_overlap_rate'))}",
        f"- hard_pool_endpoint_identity_overlap_rate: {_fmt(decision.get('hard_pool_endpoint_identity_overlap_rate'))}",
        f"- max_early_same_to_hard_weighted_ratio: {_fmt(flags.get('max_early_same_to_hard_weighted_ratio'))}",
        f"- R1bA chunk lt0.20 rate: {_fmt(flags.get('R1bA_chunk_distance_lt_0_20_rate_mean'))}",
        f"- R0 chunk lt0.20 rate: {_fmt(flags.get('R0_chunk_distance_lt_0_20_rate_mean'))}",
        "",
        "## Decision",
        f"- recommend_r1b_b_diagnostic_spec: {decision['recommend_r1b_b_diagnostic_spec']}",
        f"- recommend_r1ba_revision_spec: {decision['recommend_r1ba_revision_spec']}",
        f"- recommend_block_level_surrogate_spec: {decision['recommend_block_level_surrogate_spec']}",
        f"- recommended_next_action: {decision['recommended_next_action']}",
        "- allow_r1b_b_execution: False",
    ]
    path = REPORTS / "week11e_r1ba_failure_localization_report.md"
    _assert_write_scope(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(device_arg: str = "auto") -> dict[str, Any]:
    RESULTS.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    device = _device(device_arg)
    _resource_audit(device)
    evidence = _load_evidence(device)
    metric_check = _metric_replay_check(evidence)
    _, rank_summary = _effective_rank_reconciliation(evidence)
    _, _, loss_summary = _loss_force_balance(evidence, device)
    _, margin_summary = _margin_activity(evidence)
    _, chunk_summary = _chunk_level_margin(evidence)
    _, _, hard_summary = _hard_pool_coverage(evidence)
    pair_rows, pair_summary = _pair_transition(evidence)
    _, block_summary = _block_score_shift(evidence)
    _, fold_summary = _fold_source_tail_failure(pair_rows)
    _, local_summary = _bit_local_collapse(evidence)
    _, _, geom_summary = _geometry_and_rank_drift(evidence, pair_rows)
    flags: dict[str, Any] = {}
    flags.update(metric_replay_check=metric_check)
    flags.update(rank_summary)
    flags.update(loss_summary)
    flags.update(margin_summary)
    flags.update(chunk_summary)
    flags.update(hard_summary)
    flags.update(pair_summary)
    flags.update(block_summary)
    flags.update(fold_summary)
    flags.update(local_summary)
    flags.update(geom_summary)
    flags["effective_rank_definition_consistent"] = bool(rank_summary["effective_rank_definition_consistent"])
    flags["broad_block_shift"] = bool(block_summary["broad_block_shift"])
    _write_failure_layer_summary(flags)
    decision = _decision(flags)
    _write_report(decision, flags)
    return decision


if __name__ == "__main__":
    print(json.dumps(_json_safe(run()), indent=2, sort_keys=True))

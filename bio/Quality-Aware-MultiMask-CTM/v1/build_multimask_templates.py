from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import shutil
import sys
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np

os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True

EPS = 1e-6
MODE_LINE = (
    "QUALITY-AWARE-MULTIMASK-CTM-V1 MODE: no model training; no binary modification; "
    "quality-aware diverse multi-mask CTM with security-constrained score fusion; no old-directory writes."
)

ROOT = Path(__file__).resolve().parent
BIO_ROOT = Path("/root/autodl-tmp/cui/bio")
TRAIN_EMBEDDINGS = (
    BIO_ROOT
    / "chaotic_system_cui_3_v2_KC-NCT-improve"
    / "results"
    / "embeddings"
    / "v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6"
    / "train_embeddings.npz"
)
TEST_EMBEDDINGS = TRAIN_EMBEDDINGS.parent / "test_embeddings.npz"
CTM_FINAL_D4 = BIO_ROOT / "CTM-chaotic" / "Final-D4-Freeze"
PROFILE_CACHE = BIO_ROOT / "CTM-chaotic" / "Deploy-Refine" / "cache" / "profile_cache.pkl"

REFERENCE_VALUES = {
    "main_ctm_eer": 0.07289326765188835,
    "ctm_aware_retrain_v3_eer": 0.0726912972085385,
    "representation_v1_best_eer": 0.0721264367816092,
    "global_audit_best_eer": 0.07198275862068965,
    "global_replication_best_eer": 0.07120279146141215,
    "overlap_repair_best_eer": 0.07124384236453202,
    "aux_global_v1_best_eer": 0.07175697865353037,
    "unknown_guardrail": 0.001,
    "revocation_guardrail": 0.396,
    "mask_overlap_guardrail": 0.5,
    "max_K": 5,
    "max_union_coverage_ratio_soft": 0.90,
}

REFERENCE_FILES = [
    BIO_ROOT / "Binary-Quality-Evaluation" / "bqct_extended_audit" / "results" / "bqct_extended_master_table.csv",
    BIO_ROOT / "Binary-Quality-Evaluation" / "bqct_extended_audit" / "results" / "bqct_guardrail_table.csv",
    BIO_ROOT / "Binary-Quality-Evaluation" / "baseline_vs_best_bqct" / "results" / "baseline_bqct_metrics.csv",
    BIO_ROOT / "Binary-Quality-Evaluation" / "baseline_vs_best_bqct" / "results" / "best_ctm_bqct_metrics.csv",
    BIO_ROOT / "RawBinary-Backbone-TailImprove" / "stageA" / "results" / "full1024_eval.csv",
    BIO_ROOT / "RawBinary-Backbone-TailImprove" / "stageA" / "results" / "allpairs_tail_eval.csv",
    BIO_ROOT / "RawBinary-Backbone-TailImprove" / "stageA" / "results" / "frozen_d4_eval.csv",
    BIO_ROOT / "RawBinary-Backbone-TailImprove" / "stageA" / "results" / "recomputed_d4_eval.csv",
    BIO_ROOT / "CTM-Compatible-Representation-Learning" / "v1" / "results" / "representation_learning_v1_decision_report.json",
    BIO_ROOT / "CTM-Compatible-Representation-Learning" / "v1" / "results" / "best_representation_candidate.json",
    BIO_ROOT / "Fingerprint-MultiView-Feature-Fusion" / "global_branch_audit_v1" / "results" / "global_branch_audit_decision_report.json",
    BIO_ROOT / "Fingerprint-MultiView-Feature-Fusion" / "global_branch_replication_v2" / "results" / "global_branch_replication_decision_report.json",
    BIO_ROOT / "Fingerprint-MultiView-Feature-Fusion" / "global_branch_overlap_repair_v1" / "results" / "overlap_repair_decision_report.json",
    BIO_ROOT / "Auxiliary-Enhanced-Global-Representation" / "v1" / "results" / "aux_global_decision_report.json",
]


@dataclass
class EmbeddingSet:
    name: str
    path: Path
    hard_pm1: np.ndarray
    z: np.ndarray | None
    labels: np.ndarray
    finger_ids: np.ndarray
    impression_ids: np.ndarray
    paths: np.ndarray
    field_audit: dict[str, Any]
    grouped: dict[str, list[int]]
    attack_probe_indices: dict[str, np.ndarray]

    @property
    def num_bits(self) -> int:
        return int(self.hard_pm1.shape[1])

    @property
    def num_samples(self) -> int:
        return int(self.hard_pm1.shape[0])


def assert_inside_root(path: Path) -> None:
    root = ROOT.resolve()
    resolved = Path(path).resolve()
    if resolved != root and root not in resolved.parents:
        raise RuntimeError(f"refusing to write outside {root}: {resolved}")


def ensure_output_dirs() -> None:
    for rel in ["configs", "cache", "masks", "results", "plots", "reports"]:
        path = ROOT / rel
        assert_inside_root(path)
        path.mkdir(parents=True, exist_ok=True)


def json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return json_safe(obj.tolist())
    if isinstance(obj, np.generic):
        return json_safe(obj.item())
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    return obj


def write_json(path: Path, payload: Any) -> None:
    assert_inside_root(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_safe(payload), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    assert_inside_root(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = []
        for row in rows:
            for key in row:
                if key not in fieldnames:
                    fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def read_csv_dicts(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def stable_seed(*parts: Any) -> int:
    payload = json.dumps(json_safe(parts), ensure_ascii=False, sort_keys=True).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big", signed=False) % (2**32)


def minmax_normalize(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(arr)
    if not finite.any():
        return np.full(arr.shape, np.nan, dtype=np.float64)
    lo = float(np.nanmin(arr[finite]))
    hi = float(np.nanmax(arr[finite]))
    if hi - lo < EPS:
        out = np.full(arr.shape, 0.5, dtype=np.float64)
        out[~finite] = np.nan
        return out
    out = (arr - lo) / (hi - lo)
    out[~finite] = np.nan
    return np.clip(out, 0.0, 1.0)


def percentile_normalize(values: np.ndarray, low: float = 1.0, high: float = 99.0) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(arr)
    if not finite.any():
        return np.full(arr.shape, np.nan, dtype=np.float64)
    lo = float(np.nanpercentile(arr[finite], low))
    hi = float(np.nanpercentile(arr[finite], high))
    if hi - lo < EPS:
        return minmax_normalize(arr)
    out = (np.clip(arr, lo, hi) - lo) / (hi - lo)
    out[~finite] = np.nan
    return np.clip(out, 0.0, 1.0)


def compute_roc_eer_auc(genuine: np.ndarray, impostor: np.ndarray) -> dict[str, float]:
    g = np.asarray(genuine, dtype=np.float32)
    i = np.asarray(impostor, dtype=np.float32)
    if g.size == 0 or i.size == 0:
        return {"eer": math.nan, "auc": math.nan, "eer_threshold": math.nan}
    y_true = np.concatenate([np.ones(g.size, dtype=np.int8), np.zeros(i.size, dtype=np.int8)])
    scores = -np.concatenate([g, i]).astype(np.float32)
    try:
        from sklearn.metrics import auc, roc_curve

        fpr, tpr, thresholds = roc_curve(y_true, scores)
        fnr = 1.0 - tpr
        idx = int(np.nanargmin(np.abs(fpr - fnr)))
        return {"eer": float(fpr[idx]), "auc": float(auc(fpr, tpr)), "eer_threshold": float(-thresholds[idx])}
    except Exception:
        order = np.argsort(scores)
        sorted_scores = scores[order]
        thresholds = np.unique(sorted_scores)
        best = (math.inf, math.nan, math.nan)
        for thr in thresholds:
            accept_g = scores[: g.size] >= thr
            accept_i = scores[g.size :] >= thr
            fpr = float(np.mean(accept_i))
            fnr = float(np.mean(~accept_g))
            gap = abs(fpr - fnr)
            if gap < best[0]:
                best = (gap, 0.5 * (fpr + fnr), -float(thr))
        return {"eer": float(best[1]), "auc": math.nan, "eer_threshold": float(best[2])}


def summarize_distances(genuine: np.ndarray, impostor: np.ndarray) -> dict[str, float]:
    g = np.asarray(genuine, dtype=np.float32)
    i = np.asarray(impostor, dtype=np.float32)
    roc = compute_roc_eer_auc(g, i)
    return {
        "eer": float(roc["eer"]),
        "auc": float(roc["auc"]),
        "threshold_at_eer": float(roc["eer_threshold"]),
        "genuine_mean": float(np.mean(g)) if g.size else math.nan,
        "genuine_std": float(np.std(g)) if g.size else math.nan,
        "impostor_mean": float(np.mean(i)) if i.size else math.nan,
        "impostor_std": float(np.std(i)) if i.size else math.nan,
        "gap": float(np.mean(i) - np.mean(g)) if g.size and i.size else math.nan,
        "genuine_p90": float(np.quantile(g, 0.90)) if g.size else math.nan,
        "genuine_p95": float(np.quantile(g, 0.95)) if g.size else math.nan,
        "impostor_p5": float(np.quantile(i, 0.05)) if i.size else math.nan,
        "impostor_p10": float(np.quantile(i, 0.10)) if i.size else math.nan,
        "num_genuine_scores": int(g.size),
        "num_impostor_scores": int(i.size),
    }


def build_protocol_pairs(source: EmbeddingSet, impostor_sample_per_user: int | None = None, seed: int = 20260520) -> dict[str, Any]:
    genuine_left: list[int] = []
    genuine_right: list[int] = []
    genuine_ids: list[str] = []
    impostor_left: list[int] = []
    impostor_right: list[int] = []
    impostor_ids: list[str] = []
    rng = np.random.default_rng(int(seed))
    for user_id, indices in source.grouped.items():
        enroll = int(indices[0])
        tail = np.asarray(indices[1:], dtype=np.int64)
        for idx in tail.tolist():
            genuine_left.append(enroll)
            genuine_right.append(int(idx))
            genuine_ids.append(f"genuine::{user_id}::{enroll}->{int(idx)}")
        attack = np.asarray(source.attack_probe_indices[user_id], dtype=np.int64)
        if impostor_sample_per_user is not None and attack.size > int(impostor_sample_per_user):
            attack = np.sort(rng.choice(attack, size=int(impostor_sample_per_user), replace=False))
        for idx in attack.tolist():
            impostor_left.append(enroll)
            impostor_right.append(int(idx))
            impostor_ids.append(f"impostor::{user_id}::{enroll}->{int(idx)}")
    return {
        "genuine_left": np.asarray(genuine_left, dtype=np.int64),
        "genuine_right": np.asarray(genuine_right, dtype=np.int64),
        "genuine_pair_ids": genuine_ids,
        "impostor_left": np.asarray(impostor_left, dtype=np.int64),
        "impostor_right": np.asarray(impostor_right, dtype=np.int64),
        "impostor_pair_ids": impostor_ids,
    }


def distances_for_pairs(
    hard_pm1: np.ndarray,
    left: np.ndarray,
    right: np.ndarray,
    mask: list[int] | np.ndarray,
    weights: np.ndarray | None = None,
    chunk_size: int = 8192,
) -> np.ndarray:
    idx = np.asarray(mask, dtype=np.int64)
    if weights is not None:
        w = np.asarray(weights, dtype=np.float32)
        w = np.nan_to_num(w, nan=0.0, posinf=0.0, neginf=0.0)
        w = np.clip(w, EPS, None)
        denom = float(np.sum(w) + EPS)
    else:
        w = None
        denom = float(idx.size)
    out = np.empty(int(left.size), dtype=np.float32)
    for start in range(0, int(left.size), int(chunk_size)):
        end = min(start + int(chunk_size), int(left.size))
        a = hard_pm1[left[start:end]][:, idx]
        b = hard_pm1[right[start:end]][:, idx]
        mismatch = (a != b).astype(np.float32, copy=False)
        if w is None:
            out[start:end] = np.mean(mismatch, axis=1)
        else:
            out[start:end] = (mismatch @ w) / denom
    return out


def get_mask_weights(mask: list[int], quality_rows: list[dict[str, Any]], weighting: str) -> np.ndarray | None:
    if weighting == "unweighted":
        return None
    score_key = "quality_score" if weighting == "quality_weighted" else "ctm_weight_norm"
    table = np.asarray([float(row.get(score_key, math.nan) or math.nan) for row in quality_rows], dtype=np.float64)
    if not np.isfinite(table).any():
        if weighting == "ctm_weighted":
            table = np.asarray([float(row.get("quality_score", math.nan) or math.nan) for row in quality_rows], dtype=np.float64)
        if not np.isfinite(table).any():
            return None
    vals = table[np.asarray(mask, dtype=np.int64)]
    vals = np.nan_to_num(vals, nan=float(np.nanmean(table[np.isfinite(table)])), posinf=1.0, neginf=0.0)
    vals = np.clip(vals, EPS, None)
    return vals.astype(np.float32, copy=False)


def random_mask(G: int, seed: int, num_bits: int = 1024) -> list[int]:
    rng = np.random.default_rng(int(seed))
    return sorted(int(x) for x in rng.choice(np.arange(num_bits), size=int(G), replace=False).tolist())


def wrong_masks_for_config(config_name: str, masks: list[list[int]], purpose: str, num_bits: int = 1024) -> list[list[int]]:
    out: list[list[int]] = []
    for k, mask in enumerate(masks):
        out.append(random_mask(len(mask), stable_seed(config_name, purpose, k), num_bits=num_bits))
    return out


def pairwise_mask_overlap(masks: list[list[int]]) -> list[float]:
    if len(masks) < 2:
        return []
    overlaps: list[float] = []
    sets = [set(map(int, mask)) for mask in masks]
    for i, j in combinations(range(len(sets)), 2):
        denom = float(min(len(sets[i]), len(sets[j])) or 1)
        overlaps.append(float(len(sets[i] & sets[j])) / denom)
    return overlaps


def security_cost_level(K: int, union_coverage_ratio: float, avg_overlap: float) -> str:
    if int(K) <= 3 and float(union_coverage_ratio) <= 0.75 and float(avg_overlap) <= 0.5:
        return "low"
    if int(K) <= 5 and float(union_coverage_ratio) <= 0.90:
        return "medium"
    return "high"


def remove_pycache(root: Path = ROOT) -> None:
    for path in Path(root).rglob("__pycache__"):
        if path.is_dir():
            shutil.rmtree(path, ignore_errors=True)

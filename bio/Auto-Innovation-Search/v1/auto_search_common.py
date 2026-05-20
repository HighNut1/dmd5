from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import pickle
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True

MODE_LINE = (
    "AUTO-INNOVATION-SEARCH-V1 MODE: autonomous method discovery for deploy-feasible "
    "CTM-compatible fingerprint template protection; inspect prior failures, propose "
    "bounded new method, implement, evaluate, report; no old-directory writes."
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
ALIGNED_CHECKPOINT = (
    BIO_ROOT
    / "chaotic_system_cui_3_v1_Protocol-aware-stolen-hard-mining"
    / "checkpoints"
    / "v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6"
    / "v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6_best.pth"
)
CTM_FINAL_D4 = BIO_ROOT / "CTM-chaotic" / "Final-D4-Freeze"
PROFILE_CACHE = BIO_ROOT / "CTM-chaotic" / "Deploy-Refine" / "cache" / "profile_cache.pkl"
BIT_QUALITY_TABLE = BIO_ROOT / "Quality-Aware-MultiMask-CTM" / "v1" / "results" / "bit_quality_table.csv"

IMAGE_PATH_CANDIDATES = [
    BIO_ROOT / "data" / "processed" / "FVC2004enhance" / "train",
    BIO_ROOT / "data" / "processed" / "FVC2004core" / "train",
    BIO_ROOT / "data" / "processed" / "train",
    BIO_ROOT / "data" / "processed" / "FVC2004enhance",
]

REFERENCE_INPUTS = [
    BIO_ROOT / "CTM-Compatible-Representation-Learning" / "v1" / "results" / "representation_learning_v1_decision_report.json",
    BIO_ROOT / "Fingerprint-MultiView-Feature-Fusion" / "global_branch_audit_v1" / "results" / "global_branch_audit_decision_report.json",
    BIO_ROOT / "Fingerprint-MultiView-Feature-Fusion" / "global_branch_replication_v2" / "results" / "global_branch_replication_decision_report.json",
    BIO_ROOT / "Fingerprint-MultiView-Feature-Fusion" / "global_branch_overlap_repair_v1" / "results" / "overlap_repair_decision_report.json",
    BIO_ROOT / "Auxiliary-Enhanced-Global-Representation" / "v1" / "results" / "aux_global_decision_report.json",
    BIO_ROOT / "Quality-Aware-MultiMask-CTM" / "v1" / "results" / "multimask_decision_report.json",
    BIO_ROOT / "Quality-Aware-MultiMask-CTM" / "v1" / "results" / "bit_quality_table.csv",
    BIO_ROOT / "Quality-Aware-MultiMask-CTM" / "v1" / "results" / "multimask_ctm_eval.csv",
    BIO_ROOT / "Quality-Aware-MultiMask-CTM" / "v1" / "results" / "multimask_security_eval.csv",
    BIO_ROOT / "Binary-Quality-Evaluation" / "bqct_extended_audit" / "results" / "bqct_extended_master_table.csv",
    BIO_ROOT / "Binary-Quality-Evaluation" / "baseline_vs_best_bqct" / "results" / "baseline_bqct_metrics.csv",
    BIO_ROOT / "Binary-Quality-Evaluation" / "baseline_vs_best_bqct" / "results" / "best_ctm_bqct_metrics.csv",
    BIO_ROOT / "RawBinary-Backbone-TailImprove" / "stageA" / "results" / "frozen_d4_eval.csv",
    BIO_ROOT / "RawBinary-Backbone-TailImprove" / "stageA" / "results" / "recomputed_d4_eval.csv",
]

REFERENCE_VALUES = {
    "main_ctm_eer": 0.07289326765188835,
    "ctm_aware_v3_eer": 0.0726912972085385,
    "representation_v1_best": 0.0721264367816092,
    "global_audit_best": 0.07198275862068965,
    "global_replication_best_diagnostic": 0.07120279146141215,
    "overlap_repair_best_diagnostic": 0.07124384236453202,
    "aux_global_best_diagnostic": 0.07175697865353037,
    "multimask_v1_best_diagnostic": 0.0748768472906404,
    "unknown_guardrail": 0.001,
    "revocation_guardrail": 0.396,
    "base_G": 768,
    "dim": 1024,
}

CTM_MASTER_KEY_BASE = "chaotic_system_cui_3_v1_kc_nct_v1::ctm"
VERSION_ID = "v1"
REVOCATION_VERSION_ID = "v2"
EPS = 1e-6


@dataclass
class EmbeddingSource:
    name: str
    path: Path
    embeddings: np.ndarray
    labels: np.ndarray
    binary: np.ndarray
    raw_confidence: np.ndarray
    powered_confidence: np.ndarray
    user_ids: np.ndarray
    impression_ids: np.ndarray
    image_paths: np.ndarray
    grouped: dict[str, list[int]]
    attack_probe_indices: dict[str, np.ndarray]
    field_audit: dict[str, Any]

    @property
    def dim(self) -> int:
        return int(self.embeddings.shape[1])

    @property
    def users(self) -> list[str]:
        return list(self.grouped.keys())


def assert_inside_root(path: Path) -> None:
    root = ROOT.resolve()
    resolved = Path(path).resolve()
    if resolved != root and root not in resolved.parents:
        raise RuntimeError(f"refusing to write outside {root}: {resolved}")


def ensure_dirs() -> None:
    for rel in ["configs", "cache", "candidates", "results", "plots", "reports"]:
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


def read_csv_rows(path: Path) -> list[dict[str, str]]:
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


def stable_hash_to_float_seed(*items: Any) -> float:
    payload = "||".join(
        json.dumps(item, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)
        for item in items
    ).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    value = int.from_bytes(digest[:16], byteorder="big", signed=False)
    seed = (value + 0.5) / float(1 << 128)
    return float(np.clip(seed, EPS, 1.0 - EPS))


def stable_seed(*items: Any) -> int:
    payload = json.dumps(json_safe(items), ensure_ascii=False, sort_keys=True).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big", signed=False) % (2**32)


def rank_percentile(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size <= 1:
        return np.full(arr.shape, 0.5, dtype=np.float64)
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty(arr.size, dtype=np.float64)
    ranks[order] = np.arange(arr.size, dtype=np.float64)
    return ranks / float(arr.size - 1)


def normalize_score(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    lo = float(np.min(arr))
    hi = float(np.max(arr))
    if hi - lo < EPS:
        return np.full(arr.shape, 0.5, dtype=np.float32)
    return ((arr - lo) / (hi - lo)).astype(np.float32, copy=False)


def minmax(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(arr)
    if not finite.any():
        return np.full(arr.shape, 0.5, dtype=np.float64)
    lo = float(np.nanmin(arr[finite]))
    hi = float(np.nanmax(arr[finite]))
    if hi - lo < EPS:
        out = np.full(arr.shape, 0.5, dtype=np.float64)
        out[~finite] = 0.5
        return out
    out = (arr - lo) / (hi - lo)
    out[~finite] = 0.5
    return np.clip(out, 0.0, 1.0)


def average_rank_desc(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    order = np.argsort(-arr, kind="mergesort")
    sorted_arr = arr[order]
    ranks = np.empty(arr.size, dtype=np.float64)
    start = 0
    while start < arr.size:
        end = start + 1
        while end < arr.size and abs(float(sorted_arr[end]) - float(sorted_arr[start])) <= 1e-12:
            end += 1
        ranks[order[start:end]] = 0.5 * float(start + end - 1)
        start = end
    return ranks


def rank_desc_current(values: np.ndarray) -> np.ndarray:
    order = np.argsort(-np.asarray(values, dtype=np.float64), kind="mergesort")
    ranks = np.empty(order.size, dtype=np.float64)
    ranks[order] = np.arange(order.size, dtype=np.float64)
    return ranks


def chebyshev_sequence(seed: float, length: int, order: int = 6, burn_in: int = 100) -> np.ndarray:
    x = 2.0 * float(np.clip(seed, EPS, 1.0 - EPS)) - 1.0
    x = float(np.clip(x, -1.0 + EPS, 1.0 - EPS))
    out = np.empty(int(length), dtype=np.float64)
    for step in range(int(burn_in) + int(length)):
        x = float(np.cos(int(order) * np.arccos(np.clip(x, -1.0, 1.0))))
        x = float(np.clip(x, -1.0, 1.0))
        if step >= int(burn_in):
            out[step - int(burn_in)] = 0.5 * (x + 1.0)
    return out.astype(np.float32, copy=False)


def chaos_sequence_for(user_id: str, ctm_seed: str, dim: int, order: int = 6, burn_in: int = 100) -> np.ndarray:
    seed = stable_hash_to_float_seed(str(user_id), str(ctm_seed), "chebyshev", {"burn_in": int(burn_in), "order": int(order)})
    return chebyshev_sequence(seed, int(dim), order=int(order), burn_in=int(burn_in))


def ctm_master_key(seed_index: int, seed_prefix: str, unknown: bool = False) -> str:
    key = f"{CTM_MASTER_KEY_BASE}::{seed_prefix}_{int(seed_index):03d}"
    return f"{key}::unknown" if unknown else key


def select_final_d4_bits(user_id: str, ctm_seed: str, dim: int, reliability: np.ndarray, G: int = 768) -> np.ndarray:
    rel = normalize_score(np.asarray(reliability, dtype=np.float32))[: int(dim)]
    chaos = chaos_sequence_for(user_id, ctm_seed, int(dim), order=6, burn_in=100)
    if float(np.max(rel)) - float(np.min(rel)) <= 1e-12:
        return np.argsort(chaos, kind="mergesort")[: int(G)].astype(np.int64, copy=False)
    rank_reliability = average_rank_desc(rel)
    rank_chaos = rank_desc_current(chaos)
    score = -rank_reliability - 0.04 * rank_chaos
    return np.argsort(-score, kind="mergesort")[: int(G)].astype(np.int64, copy=False)


def sanitize_confidence(confidence: np.ndarray) -> np.ndarray:
    conf = np.abs(np.asarray(confidence, dtype=np.float32))
    conf = np.nan_to_num(conf, nan=0.0, posinf=0.0, neginf=0.0)
    conf = np.clip(conf, a_min=EPS, a_max=None)
    conf = conf / (np.mean(conf, axis=1, keepdims=True) + EPS)
    return np.clip(conf, a_min=EPS, a_max=None).astype(np.float32, copy=False)


def load_embedding_source(name: str, path: Path) -> EmbeddingSource:
    with np.load(Path(path), allow_pickle=False) as data:
        embeddings = np.asarray(data["embeddings"], dtype=np.float32)
        labels = np.asarray(data["labels"]) if "labels" in data.files else np.arange(embeddings.shape[0], dtype=np.int64)
        user_ids = np.asarray(data["user_ids"]).astype(str) if "user_ids" in data.files else labels.astype(str)
        impression_ids = np.asarray(data["impression_ids"], dtype=np.int64) if "impression_ids" in data.files else np.arange(embeddings.shape[0], dtype=np.int64)
        image_paths = np.asarray(data["image_paths"]).astype(str) if "image_paths" in data.files else np.asarray([f"{name}_{i}" for i in range(embeddings.shape[0])])
        keys = list(data.files)
    order = sorted(
        range(int(embeddings.shape[0])),
        key=lambda idx: (str(user_ids[idx]), int(impression_ids[idx]), str(image_paths[idx])),
    )
    order_arr = np.asarray(order, dtype=np.int64)
    embeddings = embeddings[order_arr].astype(np.float32, copy=False)
    labels = labels[order_arr]
    user_ids = user_ids[order_arr]
    impression_ids = impression_ids[order_arr]
    image_paths = image_paths[order_arr]
    binary = (embeddings >= 0.0).astype(np.uint8, copy=False)
    raw_conf = np.clip(np.abs(embeddings).astype(np.float32, copy=False), a_min=EPS, a_max=None)
    powered_conf = np.power(sanitize_confidence(raw_conf), 2.0).astype(np.float32, copy=False)
    grouped: dict[str, list[int]] = {}
    for idx, fid in enumerate(user_ids.tolist()):
        grouped.setdefault(str(fid), []).append(int(idx))
    grouped = {fid: inds for fid, inds in sorted(grouped.items()) if len(inds) >= 2}
    all_probe_by_user = {fid: np.asarray(inds[1:], dtype=np.int64) for fid, inds in grouped.items()}
    attacks: dict[str, np.ndarray] = {}
    for target in grouped:
        chunks = [arr for fid, arr in all_probe_by_user.items() if fid != target and arr.size]
        attacks[target] = np.concatenate(chunks).astype(np.int64, copy=False) if chunks else np.asarray([], dtype=np.int64)
    return EmbeddingSource(
        name=name,
        path=Path(path),
        embeddings=embeddings,
        labels=labels,
        binary=binary,
        raw_confidence=raw_conf,
        powered_confidence=powered_conf,
        user_ids=user_ids,
        impression_ids=impression_ids,
        image_paths=image_paths,
        grouped=grouped,
        attack_probe_indices=attacks,
        field_audit={
            "path": str(path),
            "sha256": sha256_file(path),
            "available_keys": keys,
            "sorted_by": ["user_id", "impression_id", "image_path"],
            "num_samples": int(embeddings.shape[0]),
            "num_users": int(len(grouped)),
            "dim": int(embeddings.shape[1]),
            "hard_binary_rule": "embeddings >= 0",
            "confidence_rule": "abs(embedding) normalized per sample, power=2",
        },
    )


def load_profile_reliability() -> tuple[np.ndarray, dict[str, Any], dict[str, np.ndarray]]:
    if not PROFILE_CACHE.exists():
        raise FileNotFoundError(f"profile cache missing: {PROFILE_CACHE}")
    with PROFILE_CACHE.open("rb") as handle:
        payload = pickle.load(handle)
    rows = list(payload["profile_rows"])
    conf = np.asarray([float(row["train_confidence_mean"]) for row in rows], dtype=np.float64)
    stability = np.asarray([float(row["train_genuine_stability"]) for row in rows], dtype=np.float64)
    flip = np.asarray([float(row["train_genuine_flip_rate"]) for row in rows], dtype=np.float64)
    impostor = np.asarray([float(row.get("train_impostor_diff_rate", 0.5)) for row in rows], dtype=np.float64)
    balance = np.asarray([float(row.get("train_bit_balance_score", 0.5)) for row in rows], dtype=np.float64)
    conf_rank = rank_percentile(conf)
    stability_rank = rank_percentile(stability)
    formula_score = 0.3 * conf_rank + 0.7 * stability_rank
    selector_reliability = rank_percentile(formula_score).astype(np.float32)
    arrays = {
        "confidence": conf,
        "stability": stability,
        "genuine_flip": flip,
        "impostor_diff": impostor,
        "balance": balance,
        "formula_score": formula_score,
        "selector_reliability": selector_reliability,
    }
    audit = {
        "path": str(PROFILE_CACHE),
        "num_rows": int(len(rows)),
        "pair_audit": payload.get("pair_audit", {}),
        "formula": "rank_percentile(0.3*rank(confidence_mean)+0.7*rank(genuine_stability))",
    }
    return selector_reliability, audit, arrays


def load_quality_table() -> dict[str, np.ndarray]:
    if not BIT_QUALITY_TABLE.exists():
        return {}
    rows = read_csv_rows(BIT_QUALITY_TABLE)
    out: dict[str, np.ndarray] = {}
    for key in rows[0].keys():
        vals: list[float] = []
        ok = True
        for row in rows:
            try:
                vals.append(float(row[key]))
            except Exception:
                ok = False
                break
        if ok:
            out[key] = np.asarray(vals, dtype=np.float64)
    return out


def weighted_distances(
    enroll_bits: np.ndarray,
    enroll_confidence: np.ndarray,
    probe_bits: np.ndarray,
    probe_confidence: np.ndarray,
) -> np.ndarray:
    if probe_bits.size == 0:
        return np.asarray([], dtype=np.float32)
    mismatch = (probe_bits != enroll_bits[None, :]).astype(np.float32, copy=False)
    weights = np.minimum(probe_confidence, enroll_confidence[None, :]).astype(np.float32, copy=False)
    return (np.sum(mismatch * weights, axis=1) / (np.sum(weights, axis=1) + EPS)).astype(np.float32, copy=False)


def summarize_values(values: np.ndarray) -> dict[str, float | int]:
    arr = np.asarray(values, dtype=np.float32)
    if arr.size == 0:
        return {"mean": math.nan, "std": math.nan, "min": math.nan, "max": math.nan, "median": math.nan, "num": 0}
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "median": float(np.median(arr)),
        "num": int(arr.size),
    }


def compute_roc_eer_auc(positive_distances: np.ndarray, negative_distances: np.ndarray) -> dict[str, float]:
    positive = np.asarray(positive_distances, dtype=np.float32)
    negative = np.asarray(negative_distances, dtype=np.float32)
    if positive.size == 0 or negative.size == 0:
        return {"eer": math.nan, "auc": math.nan, "eer_threshold": math.nan}
    y_true = np.concatenate([np.ones(len(positive), dtype=np.int32), np.zeros(len(negative), dtype=np.int32)])
    y_score = -np.concatenate([positive, negative]).astype(np.float32)
    try:
        from sklearn.metrics import auc, roc_curve

        fpr, tpr, thresholds = roc_curve(y_true, y_score)
        fnr = 1.0 - tpr
        idx = int(np.nanargmin(np.abs(fpr - fnr)))
        return {"eer": float(fpr[idx]), "auc": float(auc(fpr, tpr)), "eer_threshold": float(-thresholds[idx])}
    except Exception:
        thresholds = np.unique(y_score)
        best = (math.inf, math.nan, math.nan)
        for thr in thresholds:
            accept_g = y_score[: positive.size] >= thr
            accept_i = y_score[positive.size :] >= thr
            fpr = float(np.mean(accept_i))
            fnr = float(np.mean(~accept_g))
            gap = abs(fpr - fnr)
            if gap < best[0]:
                best = (gap, fpr, -float(thr))
        return {"eer": float(best[1]), "auc": math.nan, "eer_threshold": float(best[2])}


def compare_distance_sets(positive: np.ndarray, negative: np.ndarray, negative_name: str = "impostor") -> dict[str, Any]:
    roc = compute_roc_eer_auc(positive, negative)
    positive = np.asarray(positive, dtype=np.float32)
    negative = np.asarray(negative, dtype=np.float32)
    return {
        "positive": summarize_values(positive),
        negative_name: summarize_values(negative),
        "eer": float(roc["eer"]),
        "auc": float(roc["auc"]),
        "eer_threshold": float(roc["eer_threshold"]),
        "margin": float(np.mean(negative) - np.mean(positive)) if positive.size and negative.size else math.nan,
    }


def build_protocol_by_user(
    source: EmbeddingSource,
    impostor_sample_per_user: int | None = None,
    seed: int = 20260517,
) -> dict[str, Any]:
    rng = np.random.default_rng(int(seed))
    by_user: dict[str, dict[str, Any]] = {}
    genuine_ids: list[str] = []
    impostor_ids: list[str] = []
    for user_id, indices in source.grouped.items():
        enroll = int(indices[0])
        genuine = np.asarray(indices[1:], dtype=np.int64)
        impostor = np.asarray(source.attack_probe_indices[user_id], dtype=np.int64)
        if impostor_sample_per_user is not None and impostor.size > int(impostor_sample_per_user):
            impostor = np.sort(rng.choice(impostor, size=int(impostor_sample_per_user), replace=False)).astype(np.int64)
        by_user[user_id] = {"enroll": enroll, "genuine": genuine, "impostor": impostor}
        genuine_ids.extend([f"genuine::{user_id}::{enroll}->{int(idx)}" for idx in genuine.tolist()])
        impostor_ids.extend([f"impostor::{user_id}::{enroll}->{int(idx)}" for idx in impostor.tolist()])
    return {
        "by_user": by_user,
        "genuine_pair_ids": genuine_ids,
        "impostor_pair_ids": impostor_ids,
        "num_genuine": int(len(genuine_ids)),
        "num_impostor": int(len(impostor_ids)),
        "impostor_sample_per_user": impostor_sample_per_user,
    }


def select_aux_bits(
    base_selected: np.ndarray,
    correction_score: np.ndarray,
    pool: np.ndarray,
    user_id: str,
    aux_key: str,
    G_aux: int,
    max_union_coverage: float,
    exclude_base_bits: bool,
    dim: int = 1024,
    eta_aux: float = 0.025,
) -> np.ndarray:
    base = np.asarray(base_selected, dtype=np.int64)
    base_set = set(int(x) for x in base.tolist())
    max_union_bits = max(int(len(base)), int(math.floor(float(max_union_coverage) * int(dim) + 1e-9)))
    chaos = chaos_sequence_for(user_id, aux_key, int(dim), order=5, burn_in=80)
    score = np.asarray(correction_score, dtype=np.float64) + float(eta_aux) * (chaos.astype(np.float64) - 0.5)
    candidates = [int(x) for x in np.asarray(pool, dtype=np.int64).tolist()]
    if exclude_base_bits:
        candidates = [x for x in candidates if x not in base_set]
    order = sorted(candidates, key=lambda bit: (-float(score[bit]), bit))
    selected: list[int] = []
    selected_set: set[int] = set()
    new_bits = 0
    for bit in order:
        if bit in selected_set:
            continue
        if bit not in base_set and int(len(base_set) + new_bits + 1) > max_union_bits:
            continue
        selected.append(bit)
        selected_set.add(bit)
        if bit not in base_set:
            new_bits += 1
        if len(selected) >= int(G_aux):
            break
    if len(selected) < int(G_aux):
        fallback = sorted((int(x) for x in base.tolist()), key=lambda bit: (-float(score[bit]), bit))
        for bit in fallback:
            if bit not in selected_set:
                selected.append(bit)
                selected_set.add(bit)
            if len(selected) >= int(G_aux):
                break
    return np.asarray(selected[: int(G_aux)], dtype=np.int64)


def _score_user_distances(
    source: EmbeddingSource,
    enroll: int,
    probes: np.ndarray,
    left_mask: np.ndarray,
    right_mask: np.ndarray | None = None,
) -> np.ndarray:
    right = left_mask if right_mask is None else right_mask
    left = np.asarray(left_mask, dtype=np.int64)
    right_arr = np.asarray(right, dtype=np.int64)
    enroll_bits = source.binary[enroll, left]
    enroll_conf = source.powered_confidence[enroll, left]
    probe_bits = source.binary[probes][:, right_arr]
    probe_conf = source.powered_confidence[probes][:, right_arr]
    return weighted_distances(enroll_bits, enroll_conf, probe_bits, probe_conf)


def score_seed(
    source: EmbeddingSource,
    protocol: dict[str, Any],
    seed_index: int,
    seed_prefix: str,
    reliability: np.ndarray,
    aux_config: dict[str, Any] | None = None,
    correction_score: np.ndarray | None = None,
    include_security: bool = True,
) -> dict[str, Any]:
    key = ctm_master_key(seed_index, seed_prefix)
    unknown_key = ctm_master_key(seed_index, seed_prefix, unknown=True)
    alpha = 0.0 if aux_config is None else float(aux_config["alpha"])
    pool = None if aux_config is None else np.asarray(aux_config["pool_bits"], dtype=np.int64)
    g_base_cols: list[np.ndarray] = []
    i_base_cols: list[np.ndarray] = []
    g_final_cols: list[np.ndarray] = []
    i_final_cols: list[np.ndarray] = []
    unknown_cols: list[np.ndarray] = []
    rev_cols: list[np.ndarray] = []
    union_sizes: list[int] = []
    overlap_values: list[float] = []
    for user_id, item in protocol["by_user"].items():
        enroll = int(item["enroll"])
        genuine = np.asarray(item["genuine"], dtype=np.int64)
        impostor = np.asarray(item["impostor"], dtype=np.int64)
        base_seed = f"{key}::{VERSION_ID}"
        base = select_final_d4_bits(user_id, base_seed, source.dim, reliability, G=768)
        g_base = _score_user_distances(source, enroll, genuine, base) if genuine.size else np.asarray([], dtype=np.float32)
        i_base = _score_user_distances(source, enroll, impostor, base) if impostor.size else np.asarray([], dtype=np.float32)
        g_base_cols.append(g_base)
        i_base_cols.append(i_base)
        if aux_config is None or correction_score is None or pool is None:
            g_final, i_final = g_base, i_base
            aux = base
        else:
            aux = select_aux_bits(
                base,
                correction_score,
                pool,
                user_id,
                f"{base_seed}::sec_qec_aux",
                int(aux_config["G_aux"]),
                float(aux_config["max_union_coverage"]),
                bool(aux_config["exclude_base_bits"]),
                dim=source.dim,
                eta_aux=float(aux_config.get("eta_aux", 0.025)),
            )
            g_aux = _score_user_distances(source, enroll, genuine, aux) if genuine.size else np.asarray([], dtype=np.float32)
            i_aux = _score_user_distances(source, enroll, impostor, aux) if impostor.size else np.asarray([], dtype=np.float32)
            g_final = ((1.0 - alpha) * g_base + alpha * g_aux).astype(np.float32, copy=False)
            i_final = ((1.0 - alpha) * i_base + alpha * i_aux).astype(np.float32, copy=False)
        g_final_cols.append(g_final)
        i_final_cols.append(i_final)
        union = set(int(x) for x in base.tolist()) | set(int(x) for x in aux.tolist())
        union_sizes.append(len(union))
        overlap_values.append(float(len(set(base.tolist()) & set(aux.tolist()))) / float(max(1, min(len(base), len(aux)))))
        if include_security:
            if impostor.size:
                wrong_base = select_final_d4_bits(user_id, f"{unknown_key}::{VERSION_ID}::unknown", source.dim, reliability, G=768)
                u_base = _score_user_distances(source, enroll, impostor, base, wrong_base)
                if aux_config is None or correction_score is None or pool is None:
                    u_final = u_base
                else:
                    wrong_aux = select_aux_bits(
                        wrong_base,
                        correction_score,
                        pool,
                        user_id,
                        f"{unknown_key}::{VERSION_ID}::unknown::sec_qec_aux",
                        int(aux_config["G_aux"]),
                        float(aux_config["max_union_coverage"]),
                        bool(aux_config["exclude_base_bits"]),
                        dim=source.dim,
                        eta_aux=float(aux_config.get("eta_aux", 0.025)),
                    )
                    u_aux = _score_user_distances(source, enroll, impostor, aux, wrong_aux)
                    u_final = ((1.0 - alpha) * u_base + alpha * u_aux).astype(np.float32, copy=False)
                unknown_cols.append(u_final)
            if genuine.size:
                rev_base = select_final_d4_bits(user_id, f"{key}::{REVOCATION_VERSION_ID}", source.dim, reliability, G=768)
                r_base = _score_user_distances(source, enroll, genuine, base, rev_base)
                if aux_config is None or correction_score is None or pool is None:
                    r_final = r_base
                else:
                    rev_aux = select_aux_bits(
                        rev_base,
                        correction_score,
                        pool,
                        user_id,
                        f"{key}::{REVOCATION_VERSION_ID}::sec_qec_aux",
                        int(aux_config["G_aux"]),
                        float(aux_config["max_union_coverage"]),
                        bool(aux_config["exclude_base_bits"]),
                        dim=source.dim,
                        eta_aux=float(aux_config.get("eta_aux", 0.025)),
                    )
                    r_aux = _score_user_distances(source, enroll, genuine, aux, rev_aux)
                    r_final = ((1.0 - alpha) * r_base + alpha * r_aux).astype(np.float32, copy=False)
                rev_cols.append(r_final)
    out = {
        "base_genuine": np.concatenate(g_base_cols).astype(np.float32, copy=False),
        "base_impostor": np.concatenate(i_base_cols).astype(np.float32, copy=False),
        "genuine": np.concatenate(g_final_cols).astype(np.float32, copy=False),
        "impostor": np.concatenate(i_final_cols).astype(np.float32, copy=False),
        "mean_union_coverage": float(np.mean(union_sizes) / float(source.dim)) if union_sizes else math.nan,
        "mean_mask_overlap": float(np.mean(overlap_values)) if overlap_values else math.nan,
    }
    if include_security:
        out["unknown"] = np.concatenate(unknown_cols).astype(np.float32, copy=False) if unknown_cols else np.asarray([], dtype=np.float32)
        out["revocation"] = np.concatenate(rev_cols).astype(np.float32, copy=False) if rev_cols else np.asarray([], dtype=np.float32)
    return out


def summarize_seed_outputs(seed_outputs: list[dict[str, Any]]) -> dict[str, Any]:
    stolen_metrics: list[dict[str, Any]] = []
    unknown_metrics: list[dict[str, Any]] = []
    fixed_far: list[float] = []
    revocation: list[float] = []
    for item in seed_outputs:
        stolen = compare_distance_sets(item["genuine"], item["impostor"], negative_name="attack")
        stolen_metrics.append(stolen)
        if "unknown" in item:
            unk = compare_distance_sets(item["genuine"], item["unknown"], negative_name="attack")
            unknown_metrics.append(unk)
            thr = float(stolen["eer_threshold"])
            fixed_far.append(float(np.mean(np.asarray(item["unknown"]) <= thr)) if math.isfinite(thr) else math.nan)
        if "revocation" in item:
            revocation.append(float(np.mean(item["revocation"]) - np.mean(item["genuine"])))
    eer = np.asarray([m["eer"] for m in stolen_metrics], dtype=np.float64)
    auc = np.asarray([m["auc"] for m in stolen_metrics], dtype=np.float64)
    thr = np.asarray([m["eer_threshold"] for m in stolen_metrics], dtype=np.float64)
    gmean = np.asarray([m["positive"]["mean"] for m in stolen_metrics], dtype=np.float64)
    gstd = np.asarray([m["positive"]["std"] for m in stolen_metrics], dtype=np.float64)
    imean = np.asarray([m["attack"]["mean"] for m in stolen_metrics], dtype=np.float64)
    istd = np.asarray([m["attack"]["std"] for m in stolen_metrics], dtype=np.float64)
    unknown_eer = np.asarray([m["eer"] for m in unknown_metrics], dtype=np.float64) if unknown_metrics else np.asarray([math.nan])
    unknown_auc = np.asarray([m["auc"] for m in unknown_metrics], dtype=np.float64) if unknown_metrics else np.asarray([math.nan])
    union = np.asarray([x["mean_union_coverage"] for x in seed_outputs], dtype=np.float64)
    overlap = np.asarray([x["mean_mask_overlap"] for x in seed_outputs], dtype=np.float64)
    return {
        "eer": float(np.nanmean(eer)),
        "eer_std_across_seeds": float(np.nanstd(eer)),
        "auc": float(np.nanmean(auc)),
        "threshold": float(np.nanmean(thr)),
        "genuine_mean": float(np.nanmean(gmean)),
        "genuine_std": float(np.nanmean(gstd)),
        "impostor_mean": float(np.nanmean(imean)),
        "impostor_std": float(np.nanmean(istd)),
        "gap": float(np.nanmean(imean - gmean)),
        "unknown_key_eer": float(np.nanmean(unknown_eer)),
        "unknown_auc": float(np.nanmean(unknown_auc)),
        "fixed_unknown_far": float(np.nanmean(np.asarray(fixed_far, dtype=np.float64))) if fixed_far else math.nan,
        "revocation": float(np.nanmean(np.asarray(revocation, dtype=np.float64))) if revocation else math.nan,
        "union_coverage": float(np.nanmean(union)),
        "mask_overlap": float(np.nanmean(overlap)),
        "num_seeds": int(len(seed_outputs)),
    }


def mean_pair_scores(seed_outputs: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    keys = ["base_genuine", "base_impostor", "genuine", "impostor"]
    out: dict[str, np.ndarray] = {}
    for key in keys:
        stack = np.stack([np.asarray(item[key], dtype=np.float32) for item in seed_outputs], axis=0)
        out[key] = np.mean(stack, axis=0).astype(np.float32, copy=False)
    return out


def classify_candidate(row: dict[str, Any]) -> tuple[str, str, str]:
    stolen = float(row["test_stolen_key_eer"])
    unknown = float(row["test_unknown_key_eer"])
    rev = float(row["revocation"])
    union = float(row["union_coverage"])
    storage = float(row["storage_multiplier"])
    security = bool(unknown <= REFERENCE_VALUES["unknown_guardrail"] and rev >= REFERENCE_VALUES["revocation_guardrail"] and union <= 0.75 and storage <= 2)
    failed: list[str] = []
    if unknown > REFERENCE_VALUES["unknown_guardrail"]:
        failed.append("unknown_key")
    if rev < REFERENCE_VALUES["revocation_guardrail"]:
        failed.append("revocation")
    if union > 0.75:
        failed.append("union_coverage")
    if storage > 2:
        failed.append("storage_multiplier")
    if stolen < REFERENCE_VALUES["representation_v1_best"] and security:
        return "ideal_candidate", "candidate", "|".join(failed)
    if stolen < REFERENCE_VALUES["main_ctm_eer"] and security:
        return "strong_candidate", "candidate", "|".join(failed)
    if stolen < REFERENCE_VALUES["main_ctm_eer"]:
        return "security_risk_progress", "diagnostic_only", "|".join(failed)
    return "no_gain", "not_candidate", "|".join(failed)


def security_cost_level(union_coverage: float, storage_multiplier: int, revocation: float, unknown: float) -> str:
    if (
        float(union_coverage) <= 0.75
        and int(storage_multiplier) <= 2
        and float(unknown) <= REFERENCE_VALUES["unknown_guardrail"]
        and float(revocation) >= REFERENCE_VALUES["revocation_guardrail"]
    ):
        return "low"
    if float(union_coverage) <= 0.85 and int(storage_multiplier) <= 2:
        return "medium"
    return "high"


def remove_pycache() -> None:
    for path in ROOT.rglob("__pycache__"):
        if path.is_dir():
            shutil.rmtree(path, ignore_errors=True)

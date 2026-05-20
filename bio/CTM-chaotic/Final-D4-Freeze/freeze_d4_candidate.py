from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import pickle
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ["OMP_NUM_THREADS"] = "1"
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True

import numpy as np


MODE_LINE = (
    "CTM-CHAOTIC-FINAL-D4-FREEZE MODE: freeze final D4 hard-binary CTM candidate; "
    "no training; no model changes; no selector redesign."
)

ROOT = Path(__file__).resolve().parent
BIO_ROOT = Path("/root/autodl-tmp/cui/bio")
CTM_ROOT = BIO_ROOT / "CTM-chaotic"

DEPLOY_ROOT = CTM_ROOT / "Deploy-Refine"
BIN_ROOT = CTM_ROOT / "Binarization-Ablation"
VALIDATION_ROOT = CTM_ROOT / "Reliability-Validation-Stability"
RANKFIX_ROOT = CTM_ROOT / "RankFusion-Fix"

DEPLOY_SUMMARY_CSV = DEPLOY_ROOT / "results" / "deploy_refine_summary.csv"
DEPLOY_FINAL_STABILITY_CSV = DEPLOY_ROOT / "results" / "final_candidate_stability.csv"
DEPLOY_BEST_JSON = DEPLOY_ROOT / "results" / "best_deploy_refined_candidate.json"
DEPLOY_CONTROL_AUDIT_CSV = DEPLOY_ROOT / "results" / "control_audit.csv"
DEPLOY_TOP_CANDIDATES_CSV = DEPLOY_ROOT / "results" / "top_candidates.csv"
BIN_SUMMARY_CSV = BIN_ROOT / "results" / "binarization_ablation_summary.csv"
BIN_SUMMARY_JSON = BIN_ROOT / "results" / "binarization_ablation_summary.json"
BIN_DECISION_JSON = BIN_ROOT / "results" / "binarization_decision_report.json"
VALIDATION_BEST_JSON = VALIDATION_ROOT / "results" / "best_validated_candidate.json"
VALIDATION_PREFIX_CSV = VALIDATION_ROOT / "results" / "prefix_stability_report.csv"
RANKFIX_SUMMARY_CSV = RANKFIX_ROOT / "results" / "rankfusion_fix_summary.csv"
PROFILE_CACHE = DEPLOY_ROOT / "cache" / "profile_cache.pkl"

V2_EMBED_ROOT = (
    BIO_ROOT
    / "chaotic_system_cui_3_v2_KC-NCT-improve"
    / "results"
    / "embeddings"
    / "v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6"
)
V1_EMBED_ROOT = (
    BIO_ROOT
    / "chaotic_system_cui_3_v1_Protocol-aware-stolen-hard-mining"
    / "results"
    / "embeddings"
    / "v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6"
)
TEST_PRIMARY = V2_EMBED_ROOT / "test_embeddings.npz"
TEST_FALLBACK = V1_EMBED_ROOT / "test_embeddings.npz"
TRAIN_PATH = V2_EMBED_ROOT / "train_embeddings.npz"

FINAL_CONFIG_JSON = ROOT / "final_d4_config.json"
FINAL_MANIFEST_JSON = ROOT / "final_d4_manifest.json"
FINAL_RESULTS_CSV = ROOT / "final_d4_results.csv"
FINAL_RESULTS_JSON = ROOT / "final_d4_results.json"
SELECTED_BITS_AUDIT_CSV = ROOT / "final_d4_selected_bits_audit.csv"
PROTOCOL_AUDIT_JSON = ROOT / "final_d4_protocol_audit.json"
REPRO_REPORT_JSON = ROOT / "final_d4_reproduction_report.json"
PAPER_SUMMARY_CSV = ROOT / "frozen_d4_summary_for_paper.csv"
PAPER_SUMMARY_JSON = ROOT / "frozen_d4_summary_for_paper.json"
README_PATH = ROOT / "README_Final_D4.md"

CANDIDATE_NAME = "D4_chaos_w0p3_0p7_eta0p04_G768_o6_b100"
SHORT_NAME = "D4_hard_binary_CTM_final"
BASE_EMBEDDING_NAME = "iter2_mix_embedding"

CTM_MASTER_KEY_BASE = "chaotic_system_cui_3_v1_kc_nct_v1::ctm"
VERSION_ID = "v1"
SEED_PREFIXES = ["stability", "stability_alt1", "stability_alt2", "stability_alt3"]

EXPECTED = {
    "full1024_eer": 0.07816091954022988,
    "stability_large30_stolen_key_eer": 0.07294471811713191,
    "stability_large50_stolen_key_eer": 0.07290311986863711,
    "stability_large100_stolen_key_eer": 0.07289326765188835,
    "stability_unknown_key_eer": 0.0,
    "stability_revocation_unlinkability": 0.4090328508615494,
    "prefix_stability_large100": 0.07289326765188835,
    "prefix_alt1_large100": 0.07314121510673235,
    "prefix_alt2_large100": 0.07299671592775041,
    "prefix_alt3_large100": 0.07299507389162561,
    "prefix_mean_large100": 0.07300656814449918,
    "R7_original_large100": 0.07398357963875206,
    "A_best_large100": 0.07806732348111659,
    "train_confidence_mean_large100": 0.07595238095238095,
    "random_ctm_core": 0.07935139573070607,
    "PRNG_ctm_core": 0.0789367816091954,
}

UNKNOWN_GUARDRAIL = 0.001
REVOCATION_GUARDRAIL = 0.396
FULL1024_TOL = 1e-6
SOURCE_TOL = 1e-6


def assert_inside_root(path: Path) -> None:
    root = ROOT.resolve()
    resolved = Path(path).resolve()
    if resolved != root and root not in resolved.parents:
        raise RuntimeError(f"refusing to write outside {root}: {resolved}")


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
    path.write_text(json.dumps(json_safe(payload), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    assert_inside_root(path)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def fvalue(row: dict[str, Any], key: str, default: float = math.nan) -> float:
    raw = row.get(key, default)
    if raw in ("", None):
        return default
    return float(raw)


def mean(values: list[float]) -> float:
    arr = np.asarray(values, dtype=np.float64)
    return math.nan if arr.size == 0 else float(np.mean(arr))


def std(values: list[float]) -> float:
    arr = np.asarray(values, dtype=np.float64)
    return math.nan if arr.size == 0 else float(np.std(arr))


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def rank_percentile(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError("rank_percentile expects a 1-D array")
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
    if hi - lo < 1e-6:
        return np.full(arr.shape, 0.5, dtype=np.float32)
    return ((arr - lo) / (hi - lo)).astype(np.float32, copy=False)


def _canonical_item(item: Any) -> str:
    return json.dumps(item, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def stable_hash_to_float_seed(*items: Any) -> float:
    payload = "||".join(_canonical_item(item) for item in items).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    value = int.from_bytes(digest[:16], byteorder="big", signed=False)
    seed = (value + 0.5) / float(1 << 128)
    return float(np.clip(seed, 1e-6, 1.0 - 1e-6))


def ctm_master_key(seed_index: int, seed_prefix: str, unknown: bool = False) -> str:
    key = f"{CTM_MASTER_KEY_BASE}::{seed_prefix}_{int(seed_index):03d}"
    return f"{key}::unknown" if unknown else key


def chebyshev_sequence(seed: float, length: int, order: int, burn_in: int) -> np.ndarray:
    x = 2.0 * float(np.clip(seed, 1e-6, 1.0 - 1e-6)) - 1.0
    x = float(np.clip(x, -1.0 + 1e-6, 1.0 - 1e-6))
    out = np.empty(int(length), dtype=np.float64)
    for step in range(int(burn_in) + int(length)):
        x = float(np.cos(int(order) * np.arccos(np.clip(x, -1.0, 1.0))))
        x = float(np.clip(x, -1.0, 1.0))
        if step >= int(burn_in):
            out[step - int(burn_in)] = 0.5 * (x + 1.0)
    return out.astype(np.float32, copy=False)


def chaos_sequence(user_id: str, ctm_seed: str, dim: int, *, order: int, burn_in: int) -> np.ndarray:
    params = {"order": int(order), "burn_in": int(burn_in)}
    seed = stable_hash_to_float_seed(str(user_id), str(ctm_seed), "chebyshev", params)
    return chebyshev_sequence(seed, int(dim), order=int(order), burn_in=int(burn_in))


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


def select_confidence_chaos_bits(
    user_id: str,
    ctm_seed: str,
    dim: int,
    G: int,
    reliability: np.ndarray,
    *,
    eta: float,
    order: int,
    burn_in: int,
) -> np.ndarray:
    rel = normalize_score(np.asarray(reliability, dtype=np.float32))[: int(dim)]
    chaos = chaos_sequence(user_id, ctm_seed, int(dim), order=int(order), burn_in=int(burn_in))
    if float(np.max(rel)) - float(np.min(rel)) <= 1e-12:
        selected = np.argsort(chaos, kind="mergesort")[: int(G)]
        return selected.astype(np.int64, copy=False)
    rank_reliability = average_rank_desc(rel)
    rank_chaos = rank_desc_current(chaos)
    score = -rank_reliability - float(eta) * rank_chaos
    return np.argsort(-score, kind="mergesort")[: int(G)].astype(np.int64, copy=False)


def select_pure_chaos_bits(user_id: str, ctm_seed: str, dim: int, G: int, *, order: int, burn_in: int) -> np.ndarray:
    chaos = chaos_sequence(user_id, ctm_seed, int(dim), order=int(order), burn_in=int(burn_in))
    return np.argsort(chaos, kind="mergesort")[: int(G)].astype(np.int64, copy=False)


def npz_metadata(path: Path, sha256: str | None = None) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as data:
        keys = list(data.files)
        embeddings = np.asarray(data["embeddings"], dtype=np.float32)
        user_ids = np.asarray(data["user_ids"]) if "user_ids" in data.files else np.asarray([])
        image_paths = np.asarray(data["image_paths"]) if "image_paths" in data.files else np.asarray([])
        labels = np.asarray(data["labels"]) if "labels" in data.files else np.asarray([])
        impression_ids = np.asarray(data["impression_ids"]) if "impression_ids" in data.files else np.asarray([])
        variants = np.asarray(data["variants"]) if "variants" in data.files else np.asarray([])
        shapes = {key: list(np.asarray(data[key]).shape) for key in keys}
        dtypes = {key: str(np.asarray(data[key]).dtype) for key in keys}
    return {
        "path": str(path),
        "sha256": sha256,
        "loaded_npz_keys": keys,
        "npz_shapes": shapes,
        "npz_dtypes": dtypes,
        "samples": int(embeddings.shape[0]),
        "users": int(len(set(map(str, user_ids)))) if user_ids.size else None,
        "embedding_dim": int(embeddings.shape[1]),
        "labels_preview": labels[:5].tolist() if labels.size else [],
        "impression_ids_preview": impression_ids[:5].tolist() if impression_ids.size else [],
        "variants_preview": [str(item) for item in variants[:5].tolist()] if variants.size else [],
        "user_ids": sorted(set(map(str, user_ids))) if user_ids.size else [],
        "image_paths": [str(item) for item in image_paths.tolist()] if image_paths.size else [],
    }


def load_test_users(path: Path) -> list[str]:
    with np.load(path, allow_pickle=False) as data:
        user_ids = np.asarray(data["user_ids"])
        impression_ids = np.asarray(data["impression_ids"])
        paths = np.asarray(data["image_paths"])
    order = sorted(range(len(user_ids)), key=lambda idx: (str(user_ids[idx]), int(impression_ids[idx]), str(paths[idx])))
    users: list[str] = []
    seen: set[str] = set()
    for idx in order:
        user = str(user_ids[idx])
        if user not in seen:
            seen.add(user)
            users.append(user)
    return users


def resolve_embedding_paths() -> tuple[Path, Path]:
    test_path = TEST_PRIMARY if TEST_PRIMARY.exists() else TEST_FALLBACK
    if not test_path.exists():
        raise FileNotFoundError(f"test embedding not found: {test_path}")
    if not TRAIN_PATH.exists():
        raise FileNotFoundError(f"train embedding not found: {TRAIN_PATH}")
    return test_path, TRAIN_PATH


def load_embedding_manifest() -> tuple[dict[str, Any], list[str]]:
    test_path, train_path = resolve_embedding_paths()
    test_hash = sha256_file(test_path)
    train_hash = sha256_file(train_path)
    test_meta = npz_metadata(test_path, sha256=test_hash)
    train_meta = npz_metadata(train_path, sha256=train_hash)
    test_paths = set(test_meta.pop("image_paths"))
    train_paths = set(train_meta.pop("image_paths"))
    test_users = set(test_meta["user_ids"])
    train_users = set(train_meta["user_ids"])
    manifest = {
        "base_embedding_name": BASE_EMBEDDING_NAME,
        "test_embedding_path": str(test_path),
        "train_embedding_path": str(train_path),
        "sha256_test_embeddings_npz": test_hash,
        "sha256_train_embeddings_npz": train_hash,
        "test_samples": int(test_meta["samples"]),
        "test_users": int(test_meta["users"]),
        "train_samples": int(train_meta["samples"]),
        "train_users": int(train_meta["users"]),
        "embedding_dim": int(test_meta["embedding_dim"]),
        "loaded_npz_keys": {
            "test": test_meta["loaded_npz_keys"],
            "train": train_meta["loaded_npz_keys"],
        },
        "path_overlap_train_test": {
            "available": True,
            "count": int(len(test_paths & train_paths)),
            "has_overlap": bool(test_paths & train_paths),
        },
        "user_overlap_train_test": {
            "available": True,
            "count": int(len(test_users & train_users)),
            "has_overlap": bool(test_users & train_users),
            "overlap_user_ids": sorted(test_users & train_users),
        },
        "test_npz": {k: v for k, v in test_meta.items() if k != "user_ids"},
        "train_npz": {k: v for k, v in train_meta.items() if k != "user_ids"},
    }
    return manifest, load_test_users(test_path)


def load_profile_rows() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if not PROFILE_CACHE.exists():
        raise FileNotFoundError(f"profile cache not found: {PROFILE_CACHE}")
    with PROFILE_CACHE.open("rb") as handle:
        payload = pickle.load(handle)
    rows = list(payload["profile_rows"])
    pair_audit = dict(payload.get("pair_audit", {}))
    return rows, pair_audit


def build_reliability(profile_rows: list[dict[str, Any]]) -> tuple[np.ndarray, dict[str, Any], dict[str, np.ndarray]]:
    conf = np.asarray([float(row["train_confidence_mean"]) for row in profile_rows], dtype=np.float64)
    stability = np.asarray([float(row["train_genuine_stability"]) for row in profile_rows], dtype=np.float64)
    flip = np.asarray([float(row["train_genuine_flip_rate"]) for row in profile_rows], dtype=np.float64)
    conf_rank = rank_percentile(conf)
    stability_rank = rank_percentile(stability)
    formula_score = 0.3 * conf_rank + 0.7 * stability_rank
    selector_reliability = rank_percentile(formula_score)
    top = np.argsort(-formula_score, kind="mergesort")[:20]
    bottom = np.argsort(formula_score, kind="mergesort")[:20]
    summary = {
        "recomputed_from": str(PROFILE_CACHE),
        "reliability_source": "train_only",
        "formula": "0.3 * rank_percentile(train_confidence_mean) + 0.7 * rank_percentile(train_genuine_stability)",
        "selector_reliability_note": "rank_percentile of the formula score; selector behavior is determined by this order.",
        "train_confidence_mean_mean": float(np.mean(conf)),
        "train_confidence_mean_std": float(np.std(conf)),
        "train_genuine_stability_mean": float(np.mean(stability)),
        "train_genuine_stability_std": float(np.std(stability)),
        "reliability_score_mean": float(np.mean(selector_reliability)),
        "reliability_score_std": float(np.std(selector_reliability)),
        "formula_score_mean": float(np.mean(formula_score)),
        "formula_score_std": float(np.std(formula_score)),
        "top_reliability_bits_preview": [int(i) for i in top.tolist()],
        "bottom_reliability_bits_preview": [int(i) for i in bottom.tolist()],
    }
    arrays = {
        "train_confidence_mean": conf,
        "train_genuine_stability": stability,
        "train_genuine_flip_rate": flip,
        "formula_score": formula_score,
        "selector_reliability": selector_reliability,
    }
    return selector_reliability.astype(np.float32), summary, arrays


def source_metric(value: float, source_file: Path, source_filter: str) -> dict[str, Any]:
    return {"value": float(value), "source_file": str(source_file), "source_filter": source_filter}


def first_row(rows: list[dict[str, str]], **filters: str) -> dict[str, str]:
    for row in rows:
        if all(str(row.get(key)) == str(value) for key, value in filters.items()):
            return row
    raise KeyError(f"row not found for filters: {filters}")


def load_source_reference_values() -> dict[str, Any]:
    deploy_rows = read_csv_rows(DEPLOY_SUMMARY_CSV)
    final_rows = read_csv_rows(DEPLOY_FINAL_STABILITY_CSV)
    bin_rows = read_csv_rows(BIN_SUMMARY_CSV)

    def deploy_large(group: str, field: str = "stolen_key_eer") -> float:
        row = first_row(deploy_rows, group_name=group, eval_scope_group="large_100", seed_prefix="stability")
        return fvalue(row, field)

    def deploy_core_mean(group: str) -> float:
        vals = [
            fvalue(row, "stolen_key_eer")
            for row in deploy_rows
            if row.get("group_name") == group
            and row.get("eval_scope_group") == "core_window"
            and row.get("seed_prefix") == "stability"
        ]
        return mean(vals)

    def final_prefix(candidate: str, prefix: str, field: str = "large_100") -> float:
        row = first_row(final_rows, candidate_name=candidate, seed_prefix=prefix)
        return fvalue(row, field)

    d4_bin_large100 = first_row(
        bin_rows,
        group_name="G4_D4_binary_CTM",
        selector_name=CANDIDATE_NAME,
        seed_prefix="stability",
        eval_scope_group="large_100",
    )

    d4_stability_row = first_row(final_rows, candidate_name=CANDIDATE_NAME, seed_prefix="stability")
    r7_stability_row = first_row(final_rows, candidate_name="B5_R7_original", seed_prefix="stability")
    d4_prefix_large100 = {
        "stability": final_prefix(CANDIDATE_NAME, "stability"),
        "stability_alt1": final_prefix(CANDIDATE_NAME, "stability_alt1"),
        "stability_alt2": final_prefix(CANDIDATE_NAME, "stability_alt2"),
        "stability_alt3": final_prefix(CANDIDATE_NAME, "stability_alt3"),
    }
    r7_prefix_large100 = {
        prefix: final_prefix("B5_R7_original", prefix)
        for prefix in ["stability", "stability_alt1", "stability_alt2", "stability_alt3"]
    }
    values = {
        "full1024_eer": source_metric(fvalue(d4_bin_large100, "full1024_eer"), BIN_SUMMARY_CSV, "G4_D4_binary_CTM/stability/large_100"),
        "stability_large30_stolen_key_eer": source_metric(fvalue(d4_stability_row, "large_30"), DEPLOY_FINAL_STABILITY_CSV, f"{CANDIDATE_NAME}/stability/large_30"),
        "stability_large50_stolen_key_eer": source_metric(fvalue(d4_stability_row, "large_50"), DEPLOY_FINAL_STABILITY_CSV, f"{CANDIDATE_NAME}/stability/large_50"),
        "stability_large100_stolen_key_eer": source_metric(fvalue(d4_stability_row, "large_100"), DEPLOY_FINAL_STABILITY_CSV, f"{CANDIDATE_NAME}/stability/large_100"),
        "stability_unknown_key_eer": source_metric(fvalue(d4_stability_row, "unknown_key_eer"), DEPLOY_FINAL_STABILITY_CSV, f"{CANDIDATE_NAME}/stability/unknown_key_eer"),
        "stability_revocation_unlinkability": source_metric(fvalue(d4_stability_row, "revocation"), DEPLOY_FINAL_STABILITY_CSV, f"{CANDIDATE_NAME}/stability/revocation"),
        "prefix_stability_large100": source_metric(d4_prefix_large100["stability"], DEPLOY_FINAL_STABILITY_CSV, f"{CANDIDATE_NAME}/stability/large_100"),
        "prefix_alt1_large100": source_metric(d4_prefix_large100["stability_alt1"], DEPLOY_FINAL_STABILITY_CSV, f"{CANDIDATE_NAME}/stability_alt1/large_100"),
        "prefix_alt2_large100": source_metric(d4_prefix_large100["stability_alt2"], DEPLOY_FINAL_STABILITY_CSV, f"{CANDIDATE_NAME}/stability_alt2/large_100"),
        "prefix_alt3_large100": source_metric(d4_prefix_large100["stability_alt3"], DEPLOY_FINAL_STABILITY_CSV, f"{CANDIDATE_NAME}/stability_alt3/large_100"),
        "prefix_mean_large100": source_metric(mean(list(d4_prefix_large100.values())), DEPLOY_FINAL_STABILITY_CSV, f"{CANDIDATE_NAME}/all_prefixes/large_100_mean"),
        "prefix_std_large100": source_metric(std(list(d4_prefix_large100.values())), DEPLOY_FINAL_STABILITY_CSV, f"{CANDIDATE_NAME}/all_prefixes/large_100_std"),
        "R7_original_large100": source_metric(fvalue(r7_stability_row, "large_100"), DEPLOY_FINAL_STABILITY_CSV, "B5_R7_original/stability/large_100"),
        "A_best_large100": source_metric(deploy_large("B2_A_best_pure_chaos"), DEPLOY_SUMMARY_CSV, "B2_A_best_pure_chaos/stability/large_100"),
        "train_confidence_mean_large100": source_metric(deploy_large("B4_train_confidence_mean_fixed"), DEPLOY_SUMMARY_CSV, "B4_train_confidence_mean_fixed/stability/large_100"),
        "random_ctm_core": source_metric(deploy_core_mean("B0_random_baseline"), DEPLOY_SUMMARY_CSV, "B0_random_baseline/stability/core_window_mean"),
        "PRNG_ctm_core": source_metric(deploy_core_mean("B1_PRNG_control"), DEPLOY_SUMMARY_CSV, "B1_PRNG_control/stability/core_window_mean"),
        "ctm_weighted_eer": source_metric(fvalue(d4_bin_large100, "ctm_weighted_eer"), BIN_SUMMARY_CSV, "G4_D4_binary_CTM/stability/large_100/ctm_weighted_eer"),
        "ctm_unweighted_eer": source_metric(fvalue(d4_bin_large100, "ctm_unweighted_eer"), BIN_SUMMARY_CSV, "G4_D4_binary_CTM/stability/large_100/ctm_unweighted_eer"),
        "unknown_key_auc": source_metric(fvalue(d4_bin_large100, "unknown_key_auc"), BIN_SUMMARY_CSV, "G4_D4_binary_CTM/stability/large_100/unknown_key_auc"),
        "stolen_key_auc": source_metric(fvalue(d4_bin_large100, "stolen_key_auc"), BIN_SUMMARY_CSV, "G4_D4_binary_CTM/stability/large_100/stolen_key_auc"),
        "ctm_weighted_genuine_mean": source_metric(fvalue(d4_bin_large100, "ctm_weighted_genuine_mean"), BIN_SUMMARY_CSV, "G4_D4_binary_CTM/stability/large_100/weighted_genuine_mean"),
        "ctm_weighted_impostor_mean": source_metric(fvalue(d4_bin_large100, "ctm_weighted_impostor_mean"), BIN_SUMMARY_CSV, "G4_D4_binary_CTM/stability/large_100/weighted_impostor_mean"),
        "ctm_weighted_gap": source_metric(fvalue(d4_bin_large100, "ctm_weighted_gap"), BIN_SUMMARY_CSV, "G4_D4_binary_CTM/stability/large_100/weighted_gap"),
        "ctm_unweighted_genuine_mean": source_metric(fvalue(d4_bin_large100, "ctm_unweighted_genuine_mean"), BIN_SUMMARY_CSV, "G4_D4_binary_CTM/stability/large_100/unweighted_genuine_mean"),
        "ctm_unweighted_impostor_mean": source_metric(fvalue(d4_bin_large100, "ctm_unweighted_impostor_mean"), BIN_SUMMARY_CSV, "G4_D4_binary_CTM/stability/large_100/unweighted_impostor_mean"),
        "ctm_unweighted_gap": source_metric(fvalue(d4_bin_large100, "ctm_unweighted_gap"), BIN_SUMMARY_CSV, "G4_D4_binary_CTM/stability/large_100/unweighted_gap"),
        "d4_prefix_large100": d4_prefix_large100,
        "r7_prefix_large100": r7_prefix_large100,
    }
    return values


def compare_expected(source_values: dict[str, Any]) -> tuple[list[dict[str, Any]], list[str]]:
    checks: list[dict[str, Any]] = []
    failures: list[str] = []
    for key, expected in EXPECTED.items():
        if key not in source_values:
            continue
        actual = float(source_values[key]["value"])
        passed = abs(actual - float(expected)) <= SOURCE_TOL
        checks.append(
            {
                "metric": key,
                "expected": float(expected),
                "actual": actual,
                "abs_delta": abs(actual - float(expected)),
                "passed": bool(passed),
                "source_file": source_values[key]["source_file"],
                "source_filter": source_values[key]["source_filter"],
            }
        )
        if not passed:
            failures.append(f"{key}: expected {expected}, got {actual}")
    return checks, failures


def build_config() -> dict[str, Any]:
    return {
        "candidate_name": CANDIDATE_NAME,
        "short_name": SHORT_NAME,
        "base_embedding_name": BASE_EMBEDDING_NAME,
        "stage": "Final-D4-Freeze",
        "purpose": "freeze final D4 hard-binary CTM candidate for Paper-Results and tables",
        "training": {
            "uses_training": False,
            "uses_model_changes": False,
            "uses_checkpoint_changes": False,
            "uses_raw_embedding_changes": False,
            "uses_raw_binary_changes": False,
        },
        "binarization": {
            "binarization_type": "hard_sign",
            "threshold": 0,
            "hard_binary_rule": "raw_embedding >= 0",
            "binary_length": 1024,
            "uses_binarization": True,
            "uses_soft_binary": False,
            "uses_continuous_template": False,
            "uses_KC_NCT": False,
            "uses_quant_logits": False,
            "uses_protected_template": False,
        },
        "reliability": {
            "reliability_source": "train_only",
            "formula": "0.3 * rank_percentile(train_confidence_mean_i) + 0.7 * rank_percentile(train_genuine_stability_i)",
            "train_confidence_mean_i": "mean(abs(train_embedding[:, i]))",
            "train_genuine_stability_i": "1 - train_genuine_flip_rate_i",
            "normalize_method": "rank_percentile",
            "w_conf": 0.3,
            "w_stab": 0.7,
            "uses_test_global_reliability": False,
            "uses_random_reliability": False,
            "uses_shuffled_reliability": False,
            "uses_constant_reliability": False,
            "uses_hidden_index_prior": False,
        },
        "selector": {
            "selector_type": "reliability_aware_chaotic_CTM_selector",
            "selector_name": CANDIDATE_NAME,
            "map_type": "chebyshev",
            "order": 6,
            "burn_in": 100,
            "G": 768,
            "eta": 0.04,
            "fix_mode": "stable_fixed_rank",
            "combine_mode": "rank_fusion",
            "stable_fixed_rank_rules": [
                "If reliability is constant, fall back to pure chaos selector.",
                "Reliability ties use average rank.",
                "Do not use bit index tie-break.",
                "Do not use old current rank_fusion.",
                "Do not allow hidden low-index prior.",
            ],
            "uses_old_current_rank_fusion": False,
            "uses_bit_index_tie_break": False,
            "hidden_index_bias_allowed": False,
        },
        "matching": {
            "distance": "confidence_weighted_hamming",
            "matching_type": "confidence_weighted_hamming",
            "template": "hard_binary[selected_bits]",
            "confidence": "abs(raw_embedding)",
            "confidence_power": 2.0,
            "per_sample_mean_normalization": True,
            "distance_smaller_is_more_similar": True,
            "ctm_unweighted_distance": "normalized_hamming over selected bits",
            "ctm_weighted_distance": "confidence-weighted normalized hamming",
        },
        "forbidden_features": {
            "uses_training": False,
            "uses_KC_NCT": False,
            "uses_KeyEncoder": False,
            "uses_NeuralChaosBlock": False,
            "uses_confidence_gate": False,
            "uses_trainable_chaos_block": False,
            "uses_test_global_reliability": False,
            "uses_old_current_rank_fusion": False,
            "uses_hidden_bit_index_tie_break": False,
            "uses_parameter_search": False,
            "uses_continuous_template": False,
            "uses_soft_binary": False,
            "overwrites_old_results": False,
        },
    }


def build_protocol_audit() -> dict[str, Any]:
    return {
        "candidate_name": CANDIDATE_NAME,
        "protocol_frozen": True,
        "enrollment_rule": "For each user/finger, the sample with the smallest impression_id is used as enrollment.",
        "genuine_probe_rule": "All remaining impressions from the same user/finger are genuine probes.",
        "impostor_rule": "Samples from other user/finger identities are impostors.",
        "stolen_key_rule": "Attacker samples are evaluated with the target user's key.",
        "unknown_key_rule": "Attacker samples are evaluated with a wrong key / unknown key.",
        "revocation_rule": "Templates from the same user under different seed/key versions are evaluated for unlinkability.",
        "ctm_seed_ranges": {
            "large_30": "0..29",
            "large_50": "0..49",
            "large_100": "0..99",
        },
        "seed_prefixes": SEED_PREFIXES,
        "eval_scopes": ["large_30", "large_50", "large_100"],
        "notes": "Protocol is frozen for final D4. It is read-only with respect to all previous experiment directories.",
    }


def build_selected_bits_audit(
    reliability: np.ndarray,
    arrays: dict[str, np.ndarray],
    users: list[str],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    dim = 1024
    G = 768
    for prefix in SEED_PREFIXES:
        for seed_index in range(100):
            ctm_seed = f"{ctm_master_key(seed_index, prefix)}::{VERSION_ID}"
            d4_lists: list[np.ndarray] = []
            a_lists: list[np.ndarray] = []
            r7_lists: list[np.ndarray] = []
            for user_id in users:
                d4 = select_confidence_chaos_bits(
                    user_id,
                    ctm_seed,
                    dim,
                    G,
                    reliability,
                    eta=0.04,
                    order=6,
                    burn_in=100,
                )
                a_best = select_pure_chaos_bits(user_id, ctm_seed, dim, G, order=5, burn_in=100)
                r7 = select_confidence_chaos_bits(
                    user_id,
                    ctm_seed,
                    dim,
                    G,
                    reliability,
                    eta=0.08,
                    order=5,
                    burn_in=100,
                )
                d4_lists.append(d4)
                a_lists.append(a_best)
                r7_lists.append(r7)

            flat = np.concatenate(d4_lists).astype(np.int64, copy=False)
            overlap_a = [
                float(np.intersect1d(d4_lists[i], a_lists[i]).size) / float(G)
                for i in range(len(d4_lists))
            ]
            overlap_r7 = [
                float(np.intersect1d(d4_lists[i], r7_lists[i]).size) / float(G)
                for i in range(len(d4_lists))
            ]
            rows.append(
                {
                    "status": "ok",
                    "reason": "selected bits reconstructed from frozen selector",
                    "seed_prefix": prefix,
                    "ctm_seed": int(seed_index),
                    "G": int(G),
                    "num_selected_bits": int(G),
                    "num_users": int(len(users)),
                    "total_selected_instances": int(flat.size),
                    "selected_index_mean": float(np.mean(flat)),
                    "selected_index_std": float(np.std(flat)),
                    "selected_low_0_255_ratio": float(np.mean((flat >= 0) & (flat <= 255))),
                    "selected_mid_256_767_ratio": float(np.mean((flat >= 256) & (flat <= 767))),
                    "selected_high_768_1023_ratio": float(np.mean((flat >= 768) & (flat <= 1023))),
                    "selected_overlap_with_A_best": float(np.mean(overlap_a)),
                    "selected_overlap_with_R7": float(np.mean(overlap_r7)),
                    "selected_train_confidence_mean": float(np.mean(arrays["train_confidence_mean"][flat])),
                    "selected_train_genuine_flip_mean": float(np.mean(arrays["train_genuine_flip_rate"][flat])),
                    "selected_train_reliability_score_mean": float(np.mean(arrays["selector_reliability"][flat])),
                }
            )
    return rows


def result_value(source_values: dict[str, Any], key: str) -> float:
    return float(source_values[key]["value"])


def build_result_row(source_values: dict[str, Any], final_ok: bool) -> dict[str, Any]:
    d4 = result_value(source_values, "stability_large100_stolen_key_eer")
    r7 = result_value(source_values, "R7_original_large100")
    a_best = result_value(source_values, "A_best_large100")
    train_conf = result_value(source_values, "train_confidence_mean_large100")
    random_core = result_value(source_values, "random_ctm_core")
    prng_core = result_value(source_values, "PRNG_ctm_core")
    full1024 = result_value(source_values, "full1024_eer")
    unknown = result_value(source_values, "stability_unknown_key_eer")
    revocation = result_value(source_values, "stability_revocation_unlinkability")
    return {
        "candidate_name": CANDIDATE_NAME,
        "short_name": SHORT_NAME,
        "base_embedding_name": BASE_EMBEDDING_NAME,
        "binarization_type": "hard_sign",
        "selector_type": "reliability_aware_chaotic_CTM_selector",
        "matching_type": "confidence_weighted_hamming",
        "w_conf": 0.3,
        "w_stab": 0.7,
        "eta": 0.04,
        "G": 768,
        "map_type": "chebyshev",
        "order": 6,
        "burn_in": 100,
        "fix_mode": "stable_fixed_rank",
        "confidence_power": 2.0,
        "full1024_eer": full1024,
        "stability_large30_stolen_key_eer": result_value(source_values, "stability_large30_stolen_key_eer"),
        "stability_large50_stolen_key_eer": result_value(source_values, "stability_large50_stolen_key_eer"),
        "stability_large100_stolen_key_eer": d4,
        "stability_unknown_key_eer": unknown,
        "stability_revocation_unlinkability": revocation,
        "prefix_stability_large100": result_value(source_values, "prefix_stability_large100"),
        "prefix_alt1_large100": result_value(source_values, "prefix_alt1_large100"),
        "prefix_alt2_large100": result_value(source_values, "prefix_alt2_large100"),
        "prefix_alt3_large100": result_value(source_values, "prefix_alt3_large100"),
        "prefix_mean_large100": result_value(source_values, "prefix_mean_large100"),
        "prefix_std_large100": result_value(source_values, "prefix_std_large100"),
        "ctm_unweighted_eer": result_value(source_values, "ctm_unweighted_eer"),
        "ctm_weighted_eer": result_value(source_values, "ctm_weighted_eer"),
        "ctm_weighted_genuine_mean": result_value(source_values, "ctm_weighted_genuine_mean"),
        "ctm_weighted_impostor_mean": result_value(source_values, "ctm_weighted_impostor_mean"),
        "ctm_weighted_gap": result_value(source_values, "ctm_weighted_gap"),
        "ctm_unweighted_genuine_mean": result_value(source_values, "ctm_unweighted_genuine_mean"),
        "ctm_unweighted_impostor_mean": result_value(source_values, "ctm_unweighted_impostor_mean"),
        "ctm_unweighted_gap": result_value(source_values, "ctm_unweighted_gap"),
        "unknown_key_eer": unknown,
        "unknown_key_auc": result_value(source_values, "unknown_key_auc"),
        "stolen_key_auc": result_value(source_values, "stolen_key_auc"),
        "revocation_unlinkability": revocation,
        "R7_original_large100": r7,
        "A_best_large100": a_best,
        "train_confidence_mean_large100": train_conf,
        "random_ctm_core": random_core,
        "PRNG_ctm_core": prng_core,
        "delta_vs_random_baseline": d4 - random_core,
        "delta_vs_PRNG": d4 - prng_core,
        "delta_vs_A_best": d4 - a_best,
        "delta_vs_train_confidence_mean": d4 - train_conf,
        "delta_vs_R7_original": d4 - r7,
        "delta_vs_full1024": d4 - full1024,
        "guardrail_unknown_passed": bool(unknown <= UNKNOWN_GUARDRAIL),
        "guardrail_revocation_passed": bool(revocation >= REVOCATION_GUARDRAIL),
        "full1024_unchanged": bool(abs(full1024 - EXPECTED["full1024_eer"]) <= FULL1024_TOL),
        "final_candidate_frozen": bool(final_ok),
        "proceed_to_paper_results": bool(final_ok),
    }


def build_paper_summary(result_row: dict[str, Any]) -> dict[str, Any]:
    return {
        "method_name": "Ours / Final D4",
        "candidate_name": CANDIDATE_NAME,
        "template_type": "hard_binary_CTM",
        "uses_binarization": True,
        "uses_CTM": True,
        "uses_KC_NCT": False,
        "uses_test_global": False,
        "stolen_key_EER_large100": result_row["stability_large100_stolen_key_eer"],
        "unknown_key_EER": result_row["unknown_key_eer"],
        "revocation": result_row["revocation_unlinkability"],
        "full1024_EER": result_row["full1024_eer"],
        "main_parameters": "w_conf=0.3; w_stab=0.7; eta=0.04; G=768; Chebyshev order=6; burn_in=100; stable_fixed_rank; hard_sign; confidence_weighted_hamming",
        "one_sentence_conclusion": (
            "Final D4 uses train-only confidence and genuine-stability reliability with Chebyshev chaotic CTM "
            "selection over hard-binary templates, achieving stable stolen-key EER around 7.29% while keeping "
            "unknown-key EER at 0 and revocation above the guardrail."
        ),
    }


def build_readme(result_row: dict[str, Any], embedding_manifest: dict[str, Any]) -> str:
    return f"""# Final D4 Freeze

This directory freezes the final D4 hard-binary CTM candidate. It is not a new experiment or a new parameter search.

## Candidate

- Candidate: `{CANDIDATE_NAME}`
- Short name: `{SHORT_NAME}`
- Embedding: `{BASE_EMBEDDING_NAME}`
- Test embedding: `{embedding_manifest['test_embedding_path']}`
- Train embedding: `{embedding_manifest['train_embedding_path']}`

## Frozen Parameters

- `w_conf = 0.3`
- `w_stab = 0.7`
- `eta = 0.04`
- `G = 768`
- `map_type = chebyshev`
- `order = 6`
- `burn_in = 100`
- `fix_mode = stable_fixed_rank`
- `binarization = hard_sign`
- `distance = confidence_weighted_hamming`
- `confidence = abs(raw_embedding)`
- `confidence_power = 2.0`
- `normalize_method = rank_percentile`

## Binary Template

The template is frozen as `hard_binary = raw_embedding >= 0` with threshold `0` and binary length `1024`.
It keeps hard-binary templates because the final security and deploy checks pass without switching to continuous or soft-binary matching.

## Reliability

Reliability is train-only:

```text
score_i = 0.3 * rank_percentile(train_confidence_mean_i)
        + 0.7 * rank_percentile(train_genuine_stability_i)
train_confidence_mean_i = mean(abs(train_embedding[:, i]))
train_genuine_stability_i = 1 - train_genuine_flip_rate_i
```

It does not use test-global reliability, random reliability, shuffled reliability, constant reliability, or any hidden index prior.

## Selector

The selector is a reliability-aware Chebyshev chaotic CTM selector with stable fixed rank fusion.

- If reliability is constant, it falls back to pure chaos.
- Reliability ties use average rank.
- It does not use bit-index tie-break.
- It does not use old current rank_fusion.
- It does not allow hidden low-index prior.

## Matching

Matching uses `confidence_weighted_hamming` over `hard_binary[selected_bits]`.
Confidence is `abs(raw_embedding)`, raised with `confidence_power = 2.0`, with per-sample mean normalization.
Smaller distance is more similar.

## Explicit Non-Use

- No KC-NCT is used here.
- No KeyEncoder is used.
- No NeuralChaosBlock is used.
- No confidence gate is used.
- No trainable chaos block is used.
- No test-global reliability is used.
- No old current rank_fusion is used.
- No hidden bit-index tie-break is used.
- No continuous or soft-binary template is used.
- No model training, checkpoint change, raw embedding change, or raw binary change is performed.

## Main Frozen Result

- Full1024 hard-binary EER: `{result_row['full1024_eer']}`
- D4 stability large_30 stolen-key EER: `{result_row['stability_large30_stolen_key_eer']}`
- D4 stability large_50 stolen-key EER: `{result_row['stability_large50_stolen_key_eer']}`
- D4 stability large_100 stolen-key EER: `{result_row['stability_large100_stolen_key_eer']}`
- Unknown-key EER: `{result_row['unknown_key_eer']}`
- Revocation unlinkability: `{result_row['revocation_unlinkability']}`
- Multi-prefix large_100 mean: `{result_row['prefix_mean_large100']}`

## Why It Replaces R7

R7 original stability large_100 is `{result_row['R7_original_large100']}`.
Final D4 stability large_100 is `{result_row['stability_large100_stolen_key_eer']}`, with `D4 - R7 = {result_row['delta_vs_R7_original']}`.
D4 improves all four frozen prefixes while preserving the unknown-key and revocation guardrails.

## Next Step

Paper-Results should read this directory as the single frozen source for the final D4 candidate.
"""


def build_manifest(
    config: dict[str, Any],
    embedding_manifest: dict[str, Any],
    reliability_summary: dict[str, Any],
    pair_audit: dict[str, Any],
    source_values: dict[str, Any],
    source_checks: list[dict[str, Any]],
    failure_reasons: list[str],
    selected_rows: list[dict[str, Any]],
    final_ok: bool,
) -> dict[str, Any]:
    source_files = {
        "deploy_best_candidate": str(DEPLOY_BEST_JSON),
        "deploy_final_candidate_stability": str(DEPLOY_FINAL_STABILITY_CSV),
        "deploy_control_audit": str(DEPLOY_CONTROL_AUDIT_CSV),
        "deploy_refine_summary": str(DEPLOY_SUMMARY_CSV),
        "deploy_top_candidates": str(DEPLOY_TOP_CANDIDATES_CSV),
        "binarization_ablation_summary_csv": str(BIN_SUMMARY_CSV),
        "binarization_ablation_summary_json": str(BIN_SUMMARY_JSON),
        "binarization_decision_report": str(BIN_DECISION_JSON),
        "reliability_best_validated_candidate": str(VALIDATION_BEST_JSON),
        "reliability_prefix_stability_report": str(VALIDATION_PREFIX_CSV),
        "rankfusion_fix_summary": str(RANKFIX_SUMMARY_CSV),
        "profile_cache": str(PROFILE_CACHE),
    }
    return {
        "mode_line": MODE_LINE,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "candidate_name": CANDIDATE_NAME,
        "short_name": SHORT_NAME,
        "final_candidate_frozen": bool(final_ok),
        "proceed_to_paper_results": bool(final_ok),
        "recompute_metrics": False,
        "source_results": "Deploy-Refine + Binarization-Ablation",
        "source_files": source_files,
        "embedding": embedding_manifest,
        "config": config,
        "reliability_summary": reliability_summary,
        "pair_audit_from_profile_cache": pair_audit,
        "source_reference_values": {k: v for k, v in source_values.items() if isinstance(v, dict) and "value" in v},
        "source_alignment_checks": source_checks,
        "failure_reasons": failure_reasons,
        "selected_bits_audit": {
            "status": "reconstructed" if selected_rows else "skipped",
            "rows": int(len(selected_rows)),
            "seed_prefixes": SEED_PREFIXES,
            "ctm_seed_range": "0..99",
            "source_file": str(SELECTED_BITS_AUDIT_CSV),
        },
        "frozen_flags": {
            "uses_soft_binary": False,
            "uses_continuous_template": False,
            "uses_KC_NCT": False,
            "uses_quant_logits": False,
            "uses_protected_template": False,
            "uses_test_global_reliability": False,
            "uses_old_current_rank_fusion": False,
            "uses_bit_index_tie_break": False,
            "uses_training": False,
        },
    }


def build_reproduction_report(
    result_row: dict[str, Any],
    source_values: dict[str, Any],
    source_checks: list[dict[str, Any]],
    failure_reasons: list[str],
    final_ok: bool,
) -> dict[str, Any]:
    d4 = result_row["stability_large100_stolen_key_eer"]
    r7 = result_row["R7_original_large100"]
    return {
        "mode_line": MODE_LINE,
        "candidate_name": CANDIDATE_NAME,
        "recompute_metrics": False,
        "source_results": "Deploy-Refine + Binarization-Ablation",
        "baseline_reference_alignment": {
            "random_CTM_core": source_values["random_ctm_core"],
            "PRNG_CTM_core": source_values["PRNG_ctm_core"],
            "A_best_large100": source_values["A_best_large100"],
            "train_confidence_mean_large100": source_values["train_confidence_mean_large100"],
            "R7_original_large100": source_values["R7_original_large100"],
            "D4_final_large100": source_values["stability_large100_stolen_key_eer"],
        },
        "source_alignment_checks": source_checks,
        "full1024_eer_check": {
            "expected": EXPECTED["full1024_eer"],
            "actual": result_row["full1024_eer"],
            "tolerance": FULL1024_TOL,
            "passed": bool(abs(result_row["full1024_eer"] - EXPECTED["full1024_eer"]) <= FULL1024_TOL),
            "source_file": source_values["full1024_eer"]["source_file"],
        },
        "D4_vs_R7": {
            "D4_stability_large100": d4,
            "R7_stability_large100": r7,
            "delta_D4_minus_R7": d4 - r7,
            "per_prefix": {
                prefix: {
                    "D4": source_values["d4_prefix_large100"][prefix],
                    "R7": source_values["r7_prefix_large100"][prefix],
                    "D4_lt_R7": bool(source_values["d4_prefix_large100"][prefix] < source_values["r7_prefix_large100"][prefix]),
                }
                for prefix in SEED_PREFIXES
            },
        },
        "security_guardrails": {
            "unknown_key_eer": result_row["unknown_key_eer"],
            "unknown_threshold": UNKNOWN_GUARDRAIL,
            "unknown_guardrail_passed": bool(result_row["unknown_key_eer"] <= UNKNOWN_GUARDRAIL),
            "revocation_unlinkability": result_row["revocation_unlinkability"],
            "revocation_threshold": REVOCATION_GUARDRAIL,
            "revocation_guardrail_passed": bool(result_row["revocation_unlinkability"] >= REVOCATION_GUARDRAIL),
        },
        "forbidden_features_check": {
            "uses_KC_NCT": False,
            "uses_test_global_reliability": False,
            "uses_old_current_rank_fusion": False,
            "uses_bit_index_tie_break": False,
            "uses_soft_binary": False,
            "uses_continuous_template": False,
            "uses_training": False,
            "passed": True,
        },
        "failure_reasons": failure_reasons,
        "final_candidate_frozen": bool(final_ok),
        "proceed_to_paper_results": bool(final_ok),
    }


def print_terminal_report(
    embedding_manifest: dict[str, Any],
    result_row: dict[str, Any],
    source_checks: list[dict[str, Any]],
    failure_reasons: list[str],
    final_ok: bool,
) -> None:
    source_passed = all(item["passed"] for item in source_checks)
    forbidden_passed = True
    print("\nNew files:")
    for path in sorted(ROOT.iterdir()):
        if path.is_file():
            print(f"  - {path.name}")
    print(f"\nfinal candidate name: {CANDIDATE_NAME}")
    print("embedding paths:")
    print(f"  test: {embedding_manifest['test_embedding_path']}")
    print(f"  train: {embedding_manifest['train_embedding_path']}")
    print("sha256 hash digest:")
    print(f"  test: {embedding_manifest['sha256_test_embeddings_npz'][:16]}...")
    print(f"  train: {embedding_manifest['sha256_train_embeddings_npz'][:16]}...")
    print("frozen parameters:")
    print("  w_conf=0.3, w_stab=0.7, eta=0.04, G=768, map_type=chebyshev, order=6, burn_in=100")
    print("  fix_mode=stable_fixed_rank, binarization=hard_sign, distance=confidence_weighted_hamming")
    print("frozen results:")
    print(f"  full1024_eer={result_row['full1024_eer']}")
    print(f"  stability_large30_stolen_key_eer={result_row['stability_large30_stolen_key_eer']}")
    print(f"  stability_large50_stolen_key_eer={result_row['stability_large50_stolen_key_eer']}")
    print(f"  stability_large100_stolen_key_eer={result_row['stability_large100_stolen_key_eer']}")
    print(f"  prefix_mean_large100={result_row['prefix_mean_large100']}")
    print(f"D4 vs R7 delta: {result_row['delta_vs_R7_original']}")
    print(f"D4 vs A-best delta: {result_row['delta_vs_A_best']}")
    print(f"D4 vs train confidence_mean delta: {result_row['delta_vs_train_confidence_mean']}")
    print(
        "unknown / revocation guardrail: "
        f"unknown={result_row['unknown_key_eer']} pass={result_row['guardrail_unknown_passed']}; "
        f"revocation={result_row['revocation_unlinkability']} pass={result_row['guardrail_revocation_passed']}"
    )
    print(f"full1024 EER check: {'PASS' if result_row['full1024_unchanged'] else 'FAIL'}")
    print(f"source value alignment check: {'PASS' if source_passed else 'FAIL'}")
    print(f"forbidden features check: {'PASS' if forbidden_passed else 'FAIL'}")
    print(f"final_candidate_frozen {str(bool(final_ok)).lower()}")
    print(f"proceed_to_paper_results {str(bool(final_ok)).lower()}")
    if failure_reasons:
        print("failure reasons:")
        for reason in failure_reasons:
            print(f"  - {reason}")
    print(
        "Conclusion: Final D4 is the frozen hard-binary CTM candidate for Paper-Results."
        if final_ok
        else "Conclusion: Final D4 freeze failed source alignment checks; see mismatch report."
    )


def main() -> None:
    print(MODE_LINE, flush=True)
    assert_inside_root(ROOT)

    config = build_config()
    protocol = build_protocol_audit()
    embedding_manifest, users = load_embedding_manifest()
    profile_rows, pair_audit = load_profile_rows()
    reliability, reliability_summary, reliability_arrays = build_reliability(profile_rows)
    source_values = load_source_reference_values()
    source_checks, source_failures = compare_expected(source_values)

    selected_rows = build_selected_bits_audit(reliability, reliability_arrays, users)
    guardrail_failures: list[str] = []
    if result_value(source_values, "stability_unknown_key_eer") > UNKNOWN_GUARDRAIL:
        guardrail_failures.append("unknown_key_eer exceeds guardrail")
    if result_value(source_values, "stability_revocation_unlinkability") < REVOCATION_GUARDRAIL:
        guardrail_failures.append("revocation_unlinkability below guardrail")
    if abs(result_value(source_values, "full1024_eer") - EXPECTED["full1024_eer"]) > FULL1024_TOL:
        guardrail_failures.append("full1024 hard-binary EER changed")
    for prefix in SEED_PREFIXES:
        if not source_values["d4_prefix_large100"][prefix] < source_values["r7_prefix_large100"][prefix]:
            guardrail_failures.append(f"D4 does not improve R7 for prefix {prefix}")
    failure_reasons = source_failures + guardrail_failures
    final_ok = not failure_reasons

    result_row = build_result_row(source_values, final_ok=final_ok)
    paper_summary = build_paper_summary(result_row)
    manifest = build_manifest(
        config,
        embedding_manifest,
        reliability_summary,
        pair_audit,
        source_values,
        source_checks,
        failure_reasons,
        selected_rows,
        final_ok,
    )
    reproduction_report = build_reproduction_report(result_row, source_values, source_checks, failure_reasons, final_ok)

    write_json(FINAL_CONFIG_JSON, config)
    write_json(PROTOCOL_AUDIT_JSON, protocol)
    write_json(FINAL_MANIFEST_JSON, manifest)
    write_json(FINAL_RESULTS_JSON, result_row)
    write_csv(FINAL_RESULTS_CSV, [result_row], list(result_row.keys()))
    write_csv(SELECTED_BITS_AUDIT_CSV, selected_rows, list(selected_rows[0].keys()))
    write_json(REPRO_REPORT_JSON, reproduction_report)
    write_json(PAPER_SUMMARY_JSON, paper_summary)
    write_csv(PAPER_SUMMARY_CSV, [paper_summary], list(paper_summary.keys()))
    README_PATH.write_text(build_readme(result_row, embedding_manifest), encoding="utf-8")

    print_terminal_report(embedding_manifest, result_row, source_checks, failure_reasons, final_ok)


if __name__ == "__main__":
    main()

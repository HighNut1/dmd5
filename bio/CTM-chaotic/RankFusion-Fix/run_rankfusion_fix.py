from __future__ import annotations

import csv
import importlib.util
import json
import math
import os
import pickle
import sys
from dataclasses import replace
from pathlib import Path
from statistics import mean, pstdev
from typing import Any

os.environ["OMP_NUM_THREADS"] = "1"
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True

import numpy as np

LOCAL_ROOT = Path(__file__).resolve().parent
if str(LOCAL_ROOT) not in sys.path:
    sys.path.insert(0, str(LOCAL_ROOT))

from bit_quality_utils import (
    bit_index_correlations,
    compute_bit_quality_profile,
    json_safe as quality_json_safe,
    merge_train_test_profiles,
    selected_frequency_correlations,
)
from confidence_selector_utils import normalize_score, select_confidence_only_bits
from fixed_rankfusion_utils import (
    FIX_MODE_AVERAGE_TIE,
    FIX_MODE_CURRENT,
    FIX_MODE_HASH_TIE,
    FIX_MODE_PURE_CHAOS_WHEN_CONSTANT,
    FIX_MODE_STABLE_FIXED_RANK,
    RANK_MODE_AVERAGE_TIE,
    RANK_MODE_CURRENT,
    RANK_MODE_HASH_TIE,
    RANK_MODE_PURE_CHAOS_WHEN_CONSTANT,
    confidence_chaos_scores,
    fixed_rankfusion_diagnostics,
    rank_mode_to_tie_mode,
    select_confidence_chaos_bits,
)
from selector_analysis_utils import (
    block_ratio_stats,
    block_rows,
    json_text,
    mean_overlap,
    original_space_counts_from_permuted,
    overlap_mean,
    seed_ids_to_string,
    selected_index_stats,
    selected_quality_summary,
    selection_frequency,
    wide_frequency_columns,
)


ROOT = LOCAL_ROOT
CONFIG_DIR = ROOT / "configs"
CACHE_DIR = ROOT / "cache"
RESULT_DIR = ROOT / "results"

SUMMARY_CSV = RESULT_DIR / "rankfusion_fix_summary.csv"
SUMMARY_JSON = RESULT_DIR / "rankfusion_fix_summary.json"
AGG_CSV = RESULT_DIR / "rankfusion_fix_aggregate.csv"
AGG_JSON = RESULT_DIR / "rankfusion_fix_aggregate.json"
DEPLOY_CSV = RESULT_DIR / "fixed_deploy_recheck.csv"
DEPLOY_JSON = RESULT_DIR / "fixed_deploy_recheck.json"
SELECTED_ANALYSIS_CSV = RESULT_DIR / "selected_bit_analysis_fixed.csv"
TIE_BREAK_CSV = RESULT_DIR / "tie_fix_ablation.csv"
BIT_QUALITY_CSV = RESULT_DIR / "bit_quality_profile.csv"
BIT_QUALITY_CORR_JSON = RESULT_DIR / "bit_quality_correlation.json"
BLOCK_ANALYSIS_CSV = RESULT_DIR / "selected_bit_block_analysis.csv"
CONFIG_JSON = CONFIG_DIR / "rankfusion_fix_config.json"
README_PATH = ROOT / "README_RankFusion_Fix.md"
BASE_CACHE_PATH = CACHE_DIR / "rankfusion_fix_base_eval_cache.pkl"
CACHE_VERSION = "rankfusion_fix_v1"

BIO_ROOT = Path("/root/autodl-tmp/cui/bio")
V2_ROOT = BIO_ROOT / "chaotic_system_cui_3_v2_KC-NCT-improve"
V1_ROOT = BIO_ROOT / "chaotic_system_cui_3_v1_Protocol-aware-stolen-hard-mining"
B_CORE_PATH = BIO_ROOT / "CTM-chaotic" / "B" / "run_ctm_chaotic_B.py"

TEST_PRIMARY = (
    V2_ROOT
    / "results"
    / "embeddings"
    / "v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6"
    / "test_embeddings.npz"
)
TEST_FALLBACK = (
    V1_ROOT
    / "results"
    / "embeddings"
    / "v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6"
    / "test_embeddings.npz"
)
TRAIN_PATH = (
    V2_ROOT
    / "results"
    / "embeddings"
    / "v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6"
    / "train_embeddings.npz"
)

MODE_LINE = (
    "CTM-CHAOTIC-RANKFUSION-FIX MODE: fix rank-fusion tie/index bias and recheck deploy reliability; "
    "no training; raw embedding and raw binary will not be modified."
)

BASE_NAME = "iter2_mix_embedding"
MAP_TYPE = "chebyshev"
ORDER = 5
BURN_IN = 100
G_BITS = 768
COMBINE_MODE = "rank_fusion"
CONFIDENCE_POWER = 2.0

FULL1024_REFERENCE = 0.07816091954022988
FULL1024_TOL = 1e-12
REPRO_TOL = 5e-4

CORE_WINDOW_OFFSETS = [0, 10, 20, 30]
TIE_SEEDS = [0, 1, 2, 3, 4, 5, 10, 20, 50, 100]
MINIMAL_RUN = True
MINIMAL_CONFIG_GROUPS = {
    "OLD_S0_random",
    "OLD_S1_PRNG",
    "OLD_S2_A_best",
    "OLD_S3_train_global_current",
    "OLD_S4_constant_current",
    "OLD_S5_inverted_current",
    "G4_constant_fixed_pure_chaos_when_constant",
    "G5_constant_fixed_average_tie",
    "G6_constant_fixed_stable_fixed_rank",
    "G8_train_global_fixed_eta0p05",
    "G8_train_global_fixed_eta0p08",
    "G8_train_global_fixed_eta0p10",
    "G9_train_global_fixed_median_eta0p08",
    "G10_shuffled_train_fixed_seed20_eta0p08",
    "G11_random_reliability_fixed_seed5_eta0p05",
    "G11_random_reliability_fixed_seed20260504_eta0p05",
    "G12_inverted_train_fixed_eta0p08",
    "G13_index_ascending_eta0p05",
    "G13_index_descending_eta0p05",
    "G13_block_descending_eta0p05",
    "G13_block_ascending_eta0p05",
    "T0_constant_current_old_bias",
    "T1_constant_fixed_pure_chaos_when_constant",
    "T2_constant_fixed_average_tie",
    "T3_constant_fixed_hash_tie_seed0",
    "T3_constant_fixed_hash_tie_seed1",
    "T3_constant_fixed_hash_tie_seed2",
    "T3_constant_fixed_hash_tie_seed3",
    "T3_constant_fixed_hash_tie_seed4",
    "T3_constant_fixed_hash_tie_seed5",
    "T3_constant_fixed_hash_tie_seed10",
    "T3_constant_fixed_hash_tie_seed20",
    "T3_constant_fixed_hash_tie_seed50",
    "T3_constant_fixed_hash_tie_seed100",
    "T4_constant_fixed_stable_fixed_rank",
}

SUMMARY_FIELDS = [
    "group_name",
    "experiment_family",
    "eval_scope",
    "scope_label",
    "eval_scope_group",
    "seed_prefix",
    "ctm_seed_offset",
    "num_ctm_seeds",
    "ctm_seed_ids",
    "base_embedding_name",
    "selector_type",
    "rank_mode",
    "fix_mode",
    "tie_mode",
    "tie_seed",
    "reliability_source",
    "reliability_mode",
    "random_reliability_seed",
    "shuffle_seed",
    "eta",
    "combine_mode",
    "map_type",
    "order",
    "burn_in",
    "G",
    "is_old_bias_reference",
    "is_fixed_rank",
    "is_deploy_recheck",
    "is_constant_control",
    "is_random_control",
    "is_shuffled_control",
    "is_inverted_control",
    "is_index_prior_diagnostic",
    "deploy_allowed",
    "diagnostic_only",
    "constant_fallback_triggered",
    "num_reliability_ties",
    "tie_handling_method",
    "uses_bit_index_tie_break",
    "hidden_index_bias_allowed",
    "full1024_genuine_mean",
    "full1024_impostor_mean",
    "full1024_gap",
    "full1024_eer",
    "ctm_weighted_genuine_mean",
    "ctm_weighted_impostor_mean",
    "ctm_weighted_gap",
    "ctm_weighted_eer",
    "ctm_unweighted_genuine_mean",
    "ctm_unweighted_impostor_mean",
    "ctm_unweighted_gap",
    "ctm_unweighted_eer",
    "unknown_key_eer",
    "unknown_key_auc",
    "stolen_key_eer",
    "stolen_key_auc",
    "revocation_unlinkability",
    "selected_index_mean",
    "selected_index_std",
    "selected_low_0_255_ratio",
    "selected_mid_256_767_ratio",
    "selected_high_768_1023_ratio",
    "selected_block_0_127_ratio",
    "selected_block_128_255_ratio",
    "selected_block_256_383_ratio",
    "selected_block_384_511_ratio",
    "selected_block_512_639_ratio",
    "selected_block_640_767_ratio",
    "selected_block_768_895_ratio",
    "selected_block_896_1023_ratio",
    "selected_train_confidence_mean",
    "selected_test_confidence_mean",
    "selected_train_genuine_flip_mean",
    "selected_test_genuine_flip_mean",
    "selected_train_impostor_diff_mean",
    "selected_test_impostor_diff_mean",
    "selected_train_bit_variance_mean",
    "selected_test_bit_variance_mean",
    "selected_stable_discriminative_score_mean",
    "selected_overlap_with_A_best",
    "selected_overlap_with_constant_current",
    "selected_overlap_with_train_global_current",
    "selected_overlap_with_train_global_fixed",
    "delta_stolen_vs_A_best",
    "delta_stolen_vs_train_global_current",
    "delta_stolen_vs_constant_current",
    "pass_full1024_unchanged",
    "pass_constant_fixed_returns_to_A_best",
    "pass_train_fixed_improves_A_best",
    "pass_train_fixed_deploy_guardrail",
    "pass_shuffled_not_stronger_than_train",
    "pass_random_not_stronger_than_train",
    "pass_inverted_degrades",
    "pass_overall",
    "status",
    "notes",
]

TIE_BREAK_FIELDS = [
    "group_name",
    "fix_mode",
    "tie_mode",
    "tie_seed",
    "eta",
    "core_mean_stolen",
    "large_30_stolen",
    "large_50_stolen",
    "unknown_key_eer",
    "revocation_unlinkability",
    "full1024_eer",
    "selected_index_mean",
    "selected_index_std",
    "selected_low_0_255_ratio",
    "selected_mid_256_767_ratio",
    "selected_high_768_1023_ratio",
    "selected_genuine_flip_mean",
    "selected_impostor_diff_mean",
    "selected_confidence_mean",
    "selected_variance_mean",
    "selected_overlap_with_A_best",
    "selected_overlap_with_constant_current",
    "constant_fallback_triggered",
    "num_reliability_ties",
    "tie_handling_method",
    "uses_bit_index_tie_break",
    "status",
    "notes",
]

AGG_FIELDS = [
    "group_name",
    "reliability_source",
    "reliability_mode",
    "rank_mode",
    "fix_mode",
    "eta",
    "eval_scope_group",
    "n_runs",
    "stolen_key_eer_mean",
    "stolen_key_eer_std",
    "stolen_key_eer_min",
    "stolen_key_eer_max",
    "stolen_key_eer_median",
    "ctm_weighted_eer_mean",
    "ctm_weighted_eer_std",
    "unknown_key_eer_mean",
    "unknown_key_eer_std",
    "revocation_unlinkability_mean",
    "revocation_unlinkability_std",
    "full1024_eer_mean",
    "full1024_eer_std",
    "selected_index_mean",
    "selected_low_0_255_ratio",
    "selected_high_768_1023_ratio",
    "selected_overlap_with_A_best_mean",
    "pass_full1024_unchanged_rate",
    "pass_train_fixed_improves_A_best_rate",
    "pass_train_fixed_deploy_guardrail_rate",
    "pass_inverted_degrades_rate",
    "pass_overall_rate",
]

BIT_QUALITY_FIELDS = [
    "bit_index",
    "train_confidence_mean",
    "train_confidence_median",
    "test_confidence_mean",
    "test_confidence_median",
    "train_bit_variance",
    "test_bit_variance",
    "train_positive_ratio",
    "test_positive_ratio",
    "train_genuine_flip_rate",
    "test_genuine_flip_rate",
    "train_impostor_diff_rate",
    "test_impostor_diff_rate",
    "train_stable_discriminative_score",
    "test_stable_discriminative_score",
    "train_stable_discriminative_score_lambda0p5",
    "test_stable_discriminative_score_lambda0p5",
    "train_stable_discriminative_score_lambda2p0",
    "test_stable_discriminative_score_lambda2p0",
]

BLOCK_ANALYSIS_FIELDS = [
    "selector_name",
    "block_label",
    "block_start",
    "block_end",
    "selected_count",
    "selected_ratio",
    "train_confidence_mean",
    "test_confidence_mean",
    "train_genuine_flip_mean",
    "test_genuine_flip_mean",
    "train_impostor_diff_mean",
    "test_impostor_diff_mean",
    "train_stable_discriminative_score_mean",
    "test_stable_discriminative_score_mean",
]


def import_b_core() -> Any:
    spec = importlib.util.spec_from_file_location("_ctm_chaotic_b_core_readonly_rankfusion_sanity", B_CORE_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import B core from {B_CORE_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[str(spec.name)] = module
    spec.loader.exec_module(module)
    return module


B = import_b_core()

_INDEX_CACHE: dict[tuple[Any, ...], np.ndarray] = {}
_SCORE_CACHE: dict[tuple[Any, ...], tuple[np.ndarray, np.ndarray]] = {}
_EVAL_CACHE: dict[tuple[Any, ...], dict[str, float]] = {}


def ensure_dirs() -> None:
    for path in (CONFIG_DIR, CACHE_DIR, RESULT_DIR):
        path.mkdir(parents=True, exist_ok=True)


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(quality_json_safe(payload), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def load_pickle_cache(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    with path.open("rb") as handle:
        payload = pickle.load(handle)
    if not isinstance(payload, dict) or payload.get("version") != CACHE_VERSION:
        return None
    return payload


def save_pickle_cache(path: Path, payload: dict[str, Any]) -> None:
    with path.open("wb") as handle:
        pickle.dump({"version": CACHE_VERSION, **payload}, handle, protocol=pickle.HIGHEST_PROTOCOL)


def safe_mean(values: list[float]) -> float:
    return float(mean(values)) if values else math.nan


def safe_std(values: list[float]) -> float:
    return float(pstdev(values)) if len(values) > 1 else 0.0


def tag_float(value: float | None) -> str:
    if value is None:
        return "none"
    return f"{float(value):.3g}".replace(".", "p").replace("-", "m")


def random_reliability(dim: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(int(seed))
    return normalize_score(rng.random(int(dim), dtype=np.float32))


def shuffled_reliability(base: np.ndarray, seed: int) -> np.ndarray:
    arr = np.asarray(base, dtype=np.float32)
    rng = np.random.default_rng(int(seed))
    return arr[rng.permutation(arr.size)].astype(np.float32, copy=False)


def constant_reliability(dim: int) -> np.ndarray:
    return np.ones(int(dim), dtype=np.float32)


def inverted_reliability(base: np.ndarray) -> np.ndarray:
    arr = normalize_score(np.asarray(base, dtype=np.float32))
    return (1.0 - arr).astype(np.float32, copy=False)


def confidence_mean_reliability(embeddings: np.ndarray) -> np.ndarray:
    return normalize_score(np.mean(np.abs(np.asarray(embeddings, dtype=np.float32)), axis=0))


def confidence_median_reliability(embeddings: np.ndarray) -> np.ndarray:
    return normalize_score(np.median(np.abs(np.asarray(embeddings, dtype=np.float32)), axis=0))


def rank_correlation(left: np.ndarray, right: np.ndarray) -> float:
    a = np.asarray(left, dtype=np.float64)
    b = np.asarray(right, dtype=np.float64)
    if a.size != b.size or a.size == 0:
        return math.nan
    ra = np.argsort(np.argsort(a, kind="mergesort"), kind="mergesort").astype(np.float64)
    rb = np.argsort(np.argsort(b, kind="mergesort"), kind="mergesort").astype(np.float64)
    if float(np.std(ra)) == 0.0 or float(np.std(rb)) == 0.0:
        return 0.0
    return float(np.corrcoef(ra, rb)[0, 1])


def vector_stats(values: np.ndarray) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def resolve_test_path() -> Path:
    if TEST_PRIMARY.exists():
        return TEST_PRIMARY
    if TEST_FALLBACK.exists():
        return TEST_FALLBACK
    raise FileNotFoundError(f"test embedding not found in {TEST_PRIMARY} or {TEST_FALLBACK}")


def resolve_train_path() -> Path:
    if not TRAIN_PATH.exists():
        raise FileNotFoundError(f"train embedding not found: {TRAIN_PATH}")
    return TRAIN_PATH


def make_setting(
    eval_scope: str,
    scope_label: str,
    eval_scope_group: str,
    seed_ids: list[int],
    seed_prefix: str = "stability",
) -> dict[str, Any]:
    return {
        "eval_scope": str(eval_scope),
        "scope_label": str(scope_label),
        "eval_scope_group": str(eval_scope_group),
        "seed_prefix": str(seed_prefix),
        "ctm_seed_offset": int(seed_ids[0]) if seed_ids else 0,
        "ctm_seed_ids": list(seed_ids),
    }


def build_settings() -> list[dict[str, Any]]:
    settings = [
        make_setting("core_window", f"window_{offset}_{offset + 9}", "core_window", list(range(offset, offset + 10)))
        for offset in CORE_WINDOW_OFFSETS
    ]
    settings.append(make_setting("large_seed", "large_30", "large_30", list(range(30))))
    settings.append(make_setting("large_seed", "large_50", "large_50", list(range(50))))
    return settings


def make_config(
    group_name: str,
    experiment_family: str,
    selector_type: str,
    notes: str,
    *,
    rank_mode: str = "",
    fix_mode: str = "",
    tie_seed: int | None = None,
    reliability_source: str = "",
    reliability_mode: str = "",
    reliability_array: np.ndarray | None = None,
    reliability_source_path: str = "",
    random_reliability_seed: int | None = None,
    shuffle_seed: int | None = None,
    eta: float | None = None,
    map_type: str = "",
    run_large50: bool = False,
    deploy_allowed: bool = False,
    diagnostic_only: bool = True,
    is_old_bias_reference: bool = False,
    is_fixed_rank: bool = False,
    is_deploy_recheck: bool = False,
    is_constant_control: bool = False,
    is_random_control: bool = False,
    is_shuffled_control: bool = False,
    is_inverted_control: bool = False,
    is_index_prior_diagnostic: bool = False,
) -> dict[str, Any]:
    return {
        "group_name": str(group_name),
        "experiment_family": str(experiment_family),
        "selector_type": str(selector_type),
        "rank_mode": str(rank_mode or fix_mode or ""),
        "fix_mode": str(fix_mode or rank_mode or ""),
        "tie_seed": None if tie_seed is None else int(tie_seed),
        "reliability_source": str(reliability_source or ""),
        "reliability_mode": str(reliability_mode or ""),
        "reliability_array": None if reliability_array is None else np.asarray(reliability_array, dtype=np.float32),
        "reliability_source_path": str(reliability_source_path or ""),
        "random_reliability_seed": None if random_reliability_seed is None else int(random_reliability_seed),
        "shuffle_seed": None if shuffle_seed is None else int(shuffle_seed),
        "eta": None if eta is None else float(eta),
        "combine_mode": COMBINE_MODE if reliability_array is not None else "",
        "map_type": str(map_type or ""),
        "params": {"order": ORDER, "burn_in": BURN_IN} if map_type else {},
        "run_large50": bool(run_large50),
        "deploy_allowed": bool(deploy_allowed),
        "diagnostic_only": bool(diagnostic_only),
        "is_old_bias_reference": bool(is_old_bias_reference),
        "is_fixed_rank": bool(is_fixed_rank),
        "is_deploy_recheck": bool(is_deploy_recheck),
        "is_constant_control": bool(is_constant_control),
        "is_random_control": bool(is_random_control),
        "is_shuffled_control": bool(is_shuffled_control),
        "is_inverted_control": bool(is_inverted_control),
        "is_index_prior_diagnostic": bool(is_index_prior_diagnostic),
        "notes": str(notes),
    }


def build_index_prior(name: str, dim: int, block_id: int | None = None) -> np.ndarray:
    idx = np.arange(int(dim), dtype=np.float32)
    if name == "index_ascending_reliability":
        return normalize_score(-idx)
    if name == "index_descending_reliability":
        return normalize_score(idx)
    if name == "center_prior_reliability":
        return normalize_score(-np.abs(idx - (float(dim) - 1.0) / 2.0))
    if name == "edge_prior_reliability":
        return normalize_score(np.abs(idx - (float(dim) - 1.0) / 2.0))
    if name == "block_prior_reliability_block_high":
        if block_id is None:
            raise ValueError("block_id required for block_high prior")
        scores = np.zeros(int(dim), dtype=np.float32)
        start = int(block_id) * 128
        scores[start : start + 128] = 1.0
        return normalize_score(scores)
    if name == "block_prior_reliability_descending":
        scores = np.zeros(int(dim), dtype=np.float32)
        for block in range(8):
            scores[block * 128 : (block + 1) * 128] = float(7 - block)
        return normalize_score(scores)
    if name == "block_prior_reliability_ascending":
        scores = np.zeros(int(dim), dtype=np.float32)
        for block in range(8):
            scores[block * 128 : (block + 1) * 128] = float(block)
        return normalize_score(scores)
    raise ValueError(f"unknown prior {name}")


def build_base_configs(train_rel: np.ndarray, dim: int) -> list[dict[str, Any]]:
    train_median_rel = confidence_median_reliability(B.load_embedding_source("train_embedding", resolve_train_path()).embeddings)
    constant_rel = constant_reliability(dim)
    inverted_rel = inverted_reliability(train_rel)
    shuffled_seed20 = shuffled_reliability(train_rel, 20)
    configs: list[dict[str, Any]] = [
        make_config("OLD_S0_random", "baseline_reproduction", "random", "random baseline.", run_large50=True),
        make_config("OLD_S1_PRNG", "baseline_reproduction", "prng_control", "PRNG control."),
        make_config(
            "OLD_S2_A_best",
            "baseline_reproduction",
            "chaos",
            "A-best pure chaos reference.",
            map_type=MAP_TYPE,
            run_large50=True,
        ),
        make_config(
            "OLD_S3_train_global_current",
            "baseline_reproduction",
            "confidence_chaos",
            "train-global current deploy reference.",
            reliability_source="train_global",
            reliability_mode="confidence_mean",
            reliability_array=train_rel,
            reliability_source_path=str(TRAIN_PATH),
            eta=0.08,
            map_type=MAP_TYPE,
            fix_mode=FIX_MODE_CURRENT,
            run_large50=True,
            deploy_allowed=True,
            diagnostic_only=False,
            is_deploy_recheck=True,
        ),
        make_config(
            "OLD_S4_constant_current",
            "baseline_reproduction",
            "confidence_chaos",
            "constant reliability with current rank_fusion.",
            reliability_source="constant_reliability",
            reliability_mode="constant_reliability",
            reliability_array=constant_rel,
            reliability_source_path="all ones",
            eta=0.05,
            map_type=MAP_TYPE,
            fix_mode=FIX_MODE_CURRENT,
            run_large50=True,
            is_old_bias_reference=True,
            is_constant_control=True,
        ),
        make_config(
            "OLD_S5_inverted_current",
            "baseline_reproduction",
            "confidence_chaos",
            "inverted train reliability current reference.",
            reliability_source="inverted_train_reliability",
            reliability_mode="inverted_train_confidence_mean",
            reliability_array=inverted_rel,
            reliability_source_path=f"1-normalize(train_global) from {TRAIN_PATH}",
            eta=0.08,
            map_type=MAP_TYPE,
            fix_mode=FIX_MODE_CURRENT,
            is_inverted_control=True,
        ),
        make_config(
            "G4_constant_fixed_pure_chaos_when_constant",
            "constant_fixed",
            "confidence_chaos",
            "constant reliability with pure-chaos fallback on fixed rankfusion.",
            reliability_source="constant_reliability",
            reliability_mode="constant_reliability",
            reliability_array=constant_rel,
            reliability_source_path="all ones",
            eta=0.05,
            map_type=MAP_TYPE,
            fix_mode=FIX_MODE_PURE_CHAOS_WHEN_CONSTANT,
            run_large50=True,
            is_fixed_rank=True,
            is_constant_control=True,
        ),
        make_config(
            "G5_constant_fixed_average_tie",
            "constant_fixed",
            "confidence_chaos",
            "constant reliability with average-rank tie handling.",
            reliability_source="constant_reliability",
            reliability_mode="constant_reliability",
            reliability_array=constant_rel,
            reliability_source_path="all ones",
            eta=0.05,
            map_type=MAP_TYPE,
            fix_mode=FIX_MODE_AVERAGE_TIE,
            is_fixed_rank=True,
            is_constant_control=True,
        ),
        make_config(
            "G6_constant_fixed_stable_fixed_rank",
            "constant_fixed",
            "confidence_chaos",
            "constant reliability with stable fixed rank.",
            reliability_source="constant_reliability",
            reliability_mode="constant_reliability",
            reliability_array=constant_rel,
            reliability_source_path="all ones",
            eta=0.05,
            map_type=MAP_TYPE,
            fix_mode=FIX_MODE_STABLE_FIXED_RANK,
            run_large50=True,
            is_fixed_rank=True,
            is_constant_control=True,
        ),
    ]

    for eta, eta_label in ((0.05, "0p05"), (0.08, "0p08"), (0.10, "0p10")):
        configs.append(
            make_config(
                f"G8_train_global_fixed_eta{eta_label}",
                "fixed_deploy_recheck",
                "confidence_chaos",
                "train-global confidence_mean under stable fixed rank.",
                reliability_source="train_global",
                reliability_mode="confidence_mean",
                reliability_array=train_rel,
                reliability_source_path=str(TRAIN_PATH),
                eta=eta,
                map_type=MAP_TYPE,
                fix_mode=FIX_MODE_STABLE_FIXED_RANK,
                run_large50=eta == 0.08,
                deploy_allowed=True,
                diagnostic_only=False,
                is_fixed_rank=True,
                is_deploy_recheck=True,
            )
        )

    configs.append(
        make_config(
            "G9_train_global_fixed_median_eta0p08",
            "fixed_deploy_recheck",
            "confidence_chaos",
            "train-global confidence_median under stable fixed rank.",
            reliability_source="train_global",
            reliability_mode="confidence_median",
            reliability_array=train_median_rel,
            reliability_source_path=str(TRAIN_PATH),
            eta=0.08,
            map_type=MAP_TYPE,
            fix_mode=FIX_MODE_STABLE_FIXED_RANK,
            deploy_allowed=True,
            diagnostic_only=False,
            is_fixed_rank=True,
            is_deploy_recheck=True,
        )
    )

    configs.extend(
        [
            make_config(
                "G10_shuffled_train_fixed_seed20_eta0p08",
                "control_recheck",
                "confidence_chaos",
                "shuffled train reliability under stable fixed rank.",
                reliability_source="shuffled_train_reliability",
                reliability_mode="shuffled_train_confidence_mean",
                reliability_array=shuffled_seed20,
                reliability_source_path=f"{TRAIN_PATH} shuffled with seed=20",
                shuffle_seed=20,
                eta=0.08,
                map_type=MAP_TYPE,
                fix_mode=FIX_MODE_STABLE_FIXED_RANK,
                is_fixed_rank=True,
                is_shuffled_control=True,
            ),
            make_config(
                "G11_random_reliability_fixed_seed5_eta0p05",
                "control_recheck",
                "confidence_chaos",
                "random reliability seed5 under stable fixed rank.",
                reliability_source="random_reliability",
                reliability_mode="random_reliability",
                reliability_array=random_reliability(dim, 5),
                reliability_source_path="np.random.default_rng(seed=5).uniform(0,1,size=1024)",
                random_reliability_seed=5,
                eta=0.05,
                map_type=MAP_TYPE,
                fix_mode=FIX_MODE_STABLE_FIXED_RANK,
                run_large50=True,
                is_fixed_rank=True,
                is_random_control=True,
            ),
            make_config(
                "G11_random_reliability_fixed_seed20260504_eta0p05",
                "control_recheck",
                "confidence_chaos",
                "random reliability seed20260504 under stable fixed rank.",
                reliability_source="random_reliability",
                reliability_mode="random_reliability",
                reliability_array=random_reliability(dim, 20260504),
                reliability_source_path="np.random.default_rng(seed=20260504).uniform(0,1,size=1024)",
                random_reliability_seed=20260504,
                eta=0.05,
                map_type=MAP_TYPE,
                fix_mode=FIX_MODE_STABLE_FIXED_RANK,
                is_fixed_rank=True,
                is_random_control=True,
            ),
            make_config(
                "G12_inverted_train_fixed_eta0p08",
                "control_recheck",
                "confidence_chaos",
                "inverted train reliability under stable fixed rank.",
                reliability_source="inverted_train_reliability",
                reliability_mode="inverted_train_confidence_mean",
                reliability_array=inverted_rel,
                reliability_source_path=f"1-normalize(train_global) from {TRAIN_PATH}",
                eta=0.08,
                map_type=MAP_TYPE,
                fix_mode=FIX_MODE_STABLE_FIXED_RANK,
                is_fixed_rank=True,
                is_inverted_control=True,
            ),
        ]
    )

    priors = [
        ("index_ascending_reliability", "index_ascending"),
        ("index_descending_reliability", "index_descending"),
        ("block_prior_reliability_descending", "block_descending"),
        ("block_prior_reliability_ascending", "block_ascending"),
    ]
    for name, short_name in priors:
        configs.append(
            make_config(
                f"G13_{short_name}_eta0p05",
                "index_prior_diagnostic",
                "confidence_chaos",
                f"{short_name} prior under current biased rankfusion.",
                reliability_source=name,
                reliability_mode=name,
                reliability_array=build_index_prior(name, dim),
                reliability_source_path=name,
                eta=0.05,
                map_type=MAP_TYPE,
                fix_mode=FIX_MODE_CURRENT,
                is_old_bias_reference=True,
                is_index_prior_diagnostic=True,
            )
        )

    configs.extend(
        [
            make_config(
                "T0_constant_current_old_bias",
                "tie_fix_ablation",
                "confidence_chaos",
                "constant reliability under current biased rankfusion.",
                reliability_source="constant_reliability",
                reliability_mode="constant_reliability",
                reliability_array=constant_rel,
                reliability_source_path="all ones",
                eta=0.05,
                map_type=MAP_TYPE,
                fix_mode=FIX_MODE_CURRENT,
                run_large50=True,
                is_old_bias_reference=True,
                is_constant_control=True,
            ),
            make_config(
                "T1_constant_fixed_pure_chaos_when_constant",
                "tie_fix_ablation",
                "confidence_chaos",
                "constant reliability pure-chaos fallback ablation.",
                reliability_source="constant_reliability",
                reliability_mode="constant_reliability",
                reliability_array=constant_rel,
                reliability_source_path="all ones",
                eta=0.05,
                map_type=MAP_TYPE,
                fix_mode=FIX_MODE_PURE_CHAOS_WHEN_CONSTANT,
                run_large50=True,
                is_fixed_rank=True,
                is_constant_control=True,
            ),
            make_config(
                "T2_constant_fixed_average_tie",
                "tie_fix_ablation",
                "confidence_chaos",
                "constant reliability average-rank tie ablation.",
                reliability_source="constant_reliability",
                reliability_mode="constant_reliability",
                reliability_array=constant_rel,
                reliability_source_path="all ones",
                eta=0.05,
                map_type=MAP_TYPE,
                fix_mode=FIX_MODE_AVERAGE_TIE,
                is_fixed_rank=True,
                is_constant_control=True,
            ),
            make_config(
                "T4_constant_fixed_stable_fixed_rank",
                "tie_fix_ablation",
                "confidence_chaos",
                "constant reliability stable fixed rank ablation.",
                reliability_source="constant_reliability",
                reliability_mode="constant_reliability",
                reliability_array=constant_rel,
                reliability_source_path="all ones",
                eta=0.05,
                map_type=MAP_TYPE,
                fix_mode=FIX_MODE_STABLE_FIXED_RANK,
                run_large50=True,
                is_fixed_rank=True,
                is_constant_control=True,
            ),
        ]
    )

    for tie_seed in TIE_SEEDS:
        configs.append(
            make_config(
                f"T3_constant_fixed_hash_tie_seed{tie_seed}",
                "tie_fix_ablation",
                "confidence_chaos",
                "constant reliability deterministic hash tie ablation.",
                reliability_source="constant_reliability",
                reliability_mode="constant_reliability",
                reliability_array=constant_rel,
                reliability_source_path="all ones",
                eta=0.05,
                map_type=MAP_TYPE,
                fix_mode=FIX_MODE_HASH_TIE,
                tie_seed=tie_seed,
                is_fixed_rank=True,
                is_constant_control=True,
            )
        )

    if MINIMAL_RUN:
        configs = [config for config in configs if config["group_name"] in MINIMAL_CONFIG_GROUPS]
    return configs


def clone_for_permutation(config: dict[str, Any], perm_seed: int, perm: np.ndarray) -> dict[str, Any]:
    cloned = dict(config)
    cloned["is_permutation_test"] = True
    cloned["experiment_family"] = "permutation_test"
    cloned["perm_seed"] = int(perm_seed)
    cloned["perm"] = np.asarray(perm, dtype=np.int64)
    if cloned.get("reliability_array") is not None:
        rel = np.asarray(cloned["reliability_array"], dtype=np.float32)
        cloned["reliability_array"] = rel[np.asarray(perm, dtype=np.int64)].astype(np.float32, copy=False)
    return cloned


def permute_source(source: Any, perm: np.ndarray) -> Any:
    perm_arr = np.asarray(perm, dtype=np.int64)
    embeddings = np.asarray(source.embeddings[:, perm_arr], dtype=np.float32)
    binary = (embeddings >= 0.0).astype(np.uint8, copy=False)
    raw_confidence = np.clip(np.abs(embeddings).astype(np.float32, copy=False), a_min=B.EPS, a_max=None)
    normalized_confidence = B.sanitize_confidence(raw_confidence)
    powered_confidence = np.power(normalized_confidence, CONFIDENCE_POWER).astype(np.float32, copy=False)
    return replace(
        source,
        embeddings=embeddings,
        binary=binary,
        raw_confidence=raw_confidence,
        normalized_confidence=normalized_confidence,
        powered_confidence=powered_confidence,
        reliabilities={},
    )


def config_signature(config: dict[str, Any]) -> tuple[Any, ...]:
    params = tuple(sorted((str(k), v) for k, v in dict(config.get("params", {})).items()))
    return (
        str(config["group_name"]),
        str(config["selector_type"]),
        str(config.get("rank_mode") or ""),
        str(config.get("fix_mode") or ""),
        str(config.get("reliability_source") or ""),
        str(config.get("reliability_mode") or ""),
        None if config.get("random_reliability_seed") is None else int(config["random_reliability_seed"]),
        None if config.get("shuffle_seed") is None else int(config["shuffle_seed"]),
        None if config.get("eta") is None else float(config["eta"]),
        str(config.get("combine_mode") or ""),
        str(config.get("map_type") or ""),
        params,
        None if config.get("tie_seed") is None else int(config["tie_seed"]),
    )


def get_confidence_chaos_score_local(
    config: dict[str, Any],
    user_id: str,
    ctm_seed: str,
    dim: int,
    seed_prefix: str,
) -> tuple[np.ndarray, np.ndarray]:
    key = (
        "score",
        config_signature(config),
        str(user_id),
        str(ctm_seed),
        str(seed_prefix),
        int(dim),
    )
    if key not in _SCORE_CACHE:
        rel = np.asarray(config["reliability_array"], dtype=np.float32)
        _SCORE_CACHE[key] = confidence_chaos_scores(
            user_id=user_id,
            ctm_seed=ctm_seed,
            dim=dim,
            reliability=rel,
            map_type=str(config["map_type"]),
            params=dict(config.get("params", {})),
            eta=float(config.get("eta") or 0.0),
            combine_mode=str(config.get("combine_mode")),
            rank_mode=str(config.get("rank_mode") or RANK_MODE_CURRENT),
            fix_mode=str(config.get("fix_mode") or config.get("rank_mode") or FIX_MODE_CURRENT),
            tie_seed=int(config.get("tie_seed") or 0),
            seed_prefix=str(seed_prefix),
        )
    return _SCORE_CACHE[key]


def get_selected_indices_local(
    config: dict[str, Any],
    user_id: str,
    version_id: str,
    ctm_key: str,
    dim: int,
    seed_prefix: str,
) -> np.ndarray:
    key = (
        "selected",
        config_signature(config),
        str(user_id),
        str(version_id),
        str(ctm_key),
        str(seed_prefix),
        int(dim),
    )
    if key in _INDEX_CACHE:
        return _INDEX_CACHE[key]

    G = int(config.get("G", G_BITS))
    selector_type = str(config["selector_type"])
    if selector_type == "random":
        selected = B.baseline_random_indices(user_id, version_id, ctm_key, dim, G)
    elif selector_type == "prng_control":
        selected = B.get_prng_permutation(user_id, f"{ctm_key}::{version_id}", dim)[:G]
    elif selector_type == "chaos":
        selected = B.get_chaos_permutation(
            user_id,
            f"{ctm_key}::{version_id}",
            dim,
            str(config["map_type"]),
            dict(config.get("params", {})),
        )[:G]
    elif selector_type == "confidence_only":
        selected = select_confidence_only_bits(np.asarray(config["reliability_array"], dtype=np.float32), G)
    elif selector_type == "confidence_chaos":
        selected = select_confidence_chaos_bits(
            user_id=user_id,
            ctm_seed=f"{ctm_key}::{version_id}",
            dim=dim,
            G=G,
            reliability=np.asarray(config["reliability_array"], dtype=np.float32),
            map_type=str(config["map_type"]),
            params=dict(config.get("params", {})),
            eta=float(config["eta"]),
            combine_mode=str(config["combine_mode"]),
            rank_mode=str(config.get("rank_mode") or RANK_MODE_CURRENT),
            fix_mode=str(config.get("fix_mode") or config.get("rank_mode") or FIX_MODE_CURRENT),
            tie_seed=int(config.get("tie_seed") or 0),
            seed_prefix=str(seed_prefix),
        )
    else:
        raise ValueError(f"unknown selector_type: {selector_type}")
    _INDEX_CACHE[key] = np.asarray(selected, dtype=np.int64)
    return _INDEX_CACHE[key]


def evaluate_seed_local(source: Any, config: dict[str, Any], seed_index: int, seed_prefix: str, source_tag: str) -> dict[str, float]:
    cache_key = ("eval", source_tag, config_signature(config), int(seed_index), str(seed_prefix))
    if cache_key in _EVAL_CACHE:
        return _EVAL_CACHE[cache_key]

    key = B.ctm_master_key(seed_index, seed_prefix)
    unknown_key = B.ctm_master_key(seed_index, seed_prefix, unknown=True)
    unweighted_genuine: list[np.ndarray] = []
    unweighted_impostor: list[np.ndarray] = []
    weighted_genuine: list[np.ndarray] = []
    weighted_impostor: list[np.ndarray] = []
    unknown_attack: list[np.ndarray] = []
    revocation_mated: list[np.ndarray] = []

    for target_user, indices in source.grouped.items():
        enroll_index = indices[0]
        tail = np.asarray(indices[1:], dtype=np.int64)
        attack = source.attack_probe_indices[target_user]

        selected = get_selected_indices_local(config, target_user, B.VERSION_ID, key, source.dim, seed_prefix)
        enroll_bits = source.binary[enroll_index, selected]
        enroll_conf = source.powered_confidence[enroll_index, selected]

        if tail.size:
            tail_bits = source.binary[tail][:, selected]
            tail_conf = source.powered_confidence[tail][:, selected]
            unweighted_genuine.append(B.unweighted_distances(enroll_bits, tail_bits))
            weighted_genuine.append(B.weighted_distances(enroll_bits, enroll_conf, tail_bits, tail_conf))

            rev_selected = get_selected_indices_local(config, target_user, B.REVOCATION_VERSION_ID, key, source.dim, seed_prefix)
            revocation_mated.append(
                B.weighted_distances(
                    enroll_bits,
                    enroll_conf,
                    source.binary[tail][:, rev_selected],
                    source.powered_confidence[tail][:, rev_selected],
                )
            )

        if attack.size:
            attack_bits = source.binary[attack][:, selected]
            attack_conf = source.powered_confidence[attack][:, selected]
            unweighted_impostor.append(B.unweighted_distances(enroll_bits, attack_bits))
            weighted_impostor.append(B.weighted_distances(enroll_bits, enroll_conf, attack_bits, attack_conf))

            unknown_selected = get_selected_indices_local(
                config,
                target_user,
                f"{B.VERSION_ID}::unknown",
                unknown_key,
                source.dim,
                seed_prefix,
            )
            unknown_attack.append(
                B.weighted_distances(
                    enroll_bits,
                    enroll_conf,
                    source.binary[attack][:, unknown_selected],
                    source.powered_confidence[attack][:, unknown_selected],
                )
            )

    ug = np.concatenate(unweighted_genuine).astype(np.float32, copy=False)
    ui = np.concatenate(unweighted_impostor).astype(np.float32, copy=False)
    wg = np.concatenate(weighted_genuine).astype(np.float32, copy=False)
    wi = np.concatenate(weighted_impostor).astype(np.float32, copy=False)
    ua = np.concatenate(unknown_attack).astype(np.float32, copy=False)
    rm = np.concatenate(revocation_mated).astype(np.float32, copy=False)

    unweighted = B.compare_distance_sets(ug, ui, negative_name="impostor")
    weighted = B.compare_distance_sets(wg, wi, negative_name="impostor")
    unknown = B.compare_distance_sets(wg, ua, negative_name="attack")
    stolen = B.compare_distance_sets(wg, wi, negative_name="attack")
    row = {
        "ctm_unweighted_genuine_mean": float(unweighted["positive"]["mean"]),
        "ctm_unweighted_impostor_mean": float(unweighted["impostor"]["mean"]),
        "ctm_unweighted_gap": float(unweighted["impostor"]["mean"] - unweighted["positive"]["mean"]),
        "ctm_unweighted_eer": float(unweighted["eer"]),
        "ctm_weighted_genuine_mean": float(weighted["positive"]["mean"]),
        "ctm_weighted_impostor_mean": float(weighted["impostor"]["mean"]),
        "ctm_weighted_gap": float(weighted["impostor"]["mean"] - weighted["positive"]["mean"]),
        "ctm_weighted_eer": float(weighted["eer"]),
        "unknown_key_eer": float(unknown["eer"]),
        "unknown_key_auc": float(unknown["auc"]),
        "stolen_key_eer": float(stolen["eer"]),
        "stolen_key_auc": float(stolen["auc"]),
        "revocation_unlinkability": float(np.mean(rm) - np.mean(wg)),
    }
    _EVAL_CACHE[cache_key] = row
    return row


def setting_applies(config: dict[str, Any], setting: dict[str, Any]) -> bool:
    if setting["eval_scope_group"] == "large_50" and not bool(config.get("run_large50")):
        return False
    return True


def collect_selection_bundle(
    source: Any,
    config: dict[str, Any],
    setting: dict[str, Any],
    profile_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    selected_lists: list[np.ndarray] = []
    selected_lists_original: list[np.ndarray] = []
    for seed_index in setting["ctm_seed_ids"]:
        key = B.ctm_master_key(int(seed_index), str(setting["seed_prefix"]))
        for user_id in source.users:
            selected = get_selected_indices_local(config, user_id, B.VERSION_ID, key, source.dim, str(setting["seed_prefix"]))
            selected_lists.append(selected)
            perm = config.get("perm")
            if perm is None:
                selected_lists_original.append(np.asarray(selected, dtype=np.int64))
            else:
                perm_arr = np.asarray(perm, dtype=np.int64)
                selected_lists_original.append(perm_arr[np.asarray(selected, dtype=np.int64)])

    counts, frequencies = selection_frequency(selected_lists, dim=source.dim)
    if config.get("perm") is None:
        counts_original = counts.copy()
        frequencies_original = frequencies.copy()
    else:
        counts_original = original_space_counts_from_permuted(counts, np.asarray(config["perm"], dtype=np.int64))
        frequencies_original = counts_original / float(max(len(selected_lists), 1))

    stats = selected_index_stats(selected_lists, dim=source.dim)
    stats.update(selected_quality_summary(profile_rows, counts_original))
    if config.get("perm") is None:
        original_stats = stats
    else:
        original_stats = selected_index_stats(selected_lists_original, dim=source.dim)
    return {
        "selected_lists": selected_lists,
        "selected_lists_original": selected_lists_original,
        "counts": counts,
        "frequencies": frequencies,
        "counts_original": counts_original,
        "frequencies_original": frequencies_original,
        "stats": stats,
        "original_stats": original_stats,
    }


def evaluate_config_setting(
    source: Any,
    source_tag: str,
    full_metrics: dict[str, float],
    config: dict[str, Any],
    setting: dict[str, Any],
    profile_rows: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    seed_rows = [
        evaluate_seed_local(source, config, int(seed_index), str(setting["seed_prefix"]), source_tag)
        for seed_index in setting["ctm_seed_ids"]
    ]
    aggregate = B.aggregate_seed_rows(seed_rows)
    bundle = collect_selection_bundle(source, config, setting, profile_rows)
    mode_name = str(config.get("fix_mode") or config.get("rank_mode") or "")
    if config["selector_type"] == "confidence_chaos" and config.get("reliability_array") is not None:
        diagnostics = fixed_rankfusion_diagnostics(
            np.asarray(config["reliability_array"], dtype=np.float32),
            fix_mode=mode_name or FIX_MODE_CURRENT,
        )
    else:
        diagnostics = {
            "constant_fallback_triggered": False,
            "num_reliability_ties": 0,
            "tie_handling_method": "",
            "uses_bit_index_tie_break": False,
            "hidden_index_bias_allowed": False,
        }
    row: dict[str, Any] = {
        "group_name": str(config["group_name"]),
        "experiment_family": str(config["experiment_family"]),
        "eval_scope": str(setting["eval_scope"]),
        "scope_label": str(setting["scope_label"]),
        "eval_scope_group": str(setting["eval_scope_group"]),
        "seed_prefix": str(setting["seed_prefix"]),
        "ctm_seed_offset": int(setting["ctm_seed_offset"]),
        "num_ctm_seeds": int(len(setting["ctm_seed_ids"])),
        "ctm_seed_ids": seed_ids_to_string([int(v) for v in setting["ctm_seed_ids"]]),
        "base_embedding_name": BASE_NAME,
        "selector_type": str(config["selector_type"]),
        "rank_mode": str(config.get("rank_mode") or ""),
        "fix_mode": mode_name,
        "tie_mode": rank_mode_to_tie_mode(mode_name) if mode_name else "",
        "tie_seed": config.get("tie_seed"),
        "reliability_source": str(config.get("reliability_source") or ""),
        "reliability_mode": str(config.get("reliability_mode") or ""),
        "random_reliability_seed": config.get("random_reliability_seed"),
        "shuffle_seed": config.get("shuffle_seed"),
        "eta": config.get("eta"),
        "combine_mode": str(config.get("combine_mode") or ""),
        "map_type": str(config.get("map_type") or ""),
        "order": config.get("params", {}).get("order"),
        "burn_in": config.get("params", {}).get("burn_in"),
        "G": int(G_BITS),
        "is_old_bias_reference": bool(config.get("is_old_bias_reference")),
        "is_fixed_rank": bool(config.get("is_fixed_rank")),
        "is_deploy_recheck": bool(config.get("is_deploy_recheck")),
        "is_constant_control": bool(config.get("is_constant_control")),
        "is_random_control": bool(config.get("is_random_control")),
        "is_shuffled_control": bool(config.get("is_shuffled_control")),
        "is_inverted_control": bool(config.get("is_inverted_control")),
        "is_index_prior_diagnostic": bool(config.get("is_index_prior_diagnostic")),
        "deploy_allowed": bool(config.get("deploy_allowed")),
        "diagnostic_only": bool(config.get("diagnostic_only")),
        "constant_fallback_triggered": bool(diagnostics["constant_fallback_triggered"]),
        "num_reliability_ties": int(diagnostics["num_reliability_ties"]),
        "tie_handling_method": str(diagnostics["tie_handling_method"]),
        "uses_bit_index_tie_break": bool(diagnostics["uses_bit_index_tie_break"]),
        "hidden_index_bias_allowed": bool(diagnostics["hidden_index_bias_allowed"]),
        "pass_full1024_unchanged": bool(abs(float(full_metrics["full1024_eer"]) - FULL1024_REFERENCE) <= FULL1024_TOL),
        "pass_constant_fixed_returns_to_A_best": False,
        "pass_train_fixed_improves_A_best": False,
        "pass_train_fixed_deploy_guardrail": False,
        "pass_shuffled_not_stronger_than_train": False,
        "pass_random_not_stronger_than_train": False,
        "pass_inverted_degrades": False,
        "pass_overall": False,
        "status": "ok",
        "notes": str(config.get("notes") or ""),
        "source_tag": str(source_tag),
        "setting_key": f"{source_tag}::{setting['scope_label']}::{setting['seed_prefix']}::{seed_ids_to_string(setting['ctm_seed_ids'])}",
        "config_uid": f"{source_tag}::{config['group_name']}::{setting['scope_label']}",
        "selected_overlap_with_A_best": math.nan,
        "selected_overlap_with_constant_current": math.nan,
        "selected_overlap_with_train_global_current": math.nan,
        "selected_overlap_with_train_global_fixed": math.nan,
        "delta_stolen_vs_A_best": math.nan,
        "delta_stolen_vs_train_global_current": math.nan,
        "delta_stolen_vs_constant_current": math.nan,
    }
    row.update(full_metrics)
    row.update(aggregate)
    row.update(bundle["stats"])
    if not row["pass_full1024_unchanged"]:
        row["status"] = "full1024_changed_bug"
        row["notes"] = f"{row['notes']} full1024 changed under this source/config.".strip()
    return row, bundle


def evaluate_suite(
    source: Any,
    source_tag: str,
    configs: list[dict[str, Any]],
    settings: list[dict[str, Any]],
    profile_rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    full_metrics = B.compute_full1024_metrics(source)
    if abs(float(full_metrics["full1024_eer"]) - FULL1024_REFERENCE) > FULL1024_TOL:
        raise RuntimeError(
            f"full1024 EER changed for source_tag={source_tag}: {full_metrics['full1024_eer']} vs {FULL1024_REFERENCE}"
        )

    rows: list[dict[str, Any]] = []
    bundles: dict[str, dict[str, Any]] = {}
    total = sum(1 for config in configs for setting in settings if setting_applies(config, setting))
    done = 0
    for config in configs:
        for setting in settings:
            if not setting_applies(config, setting):
                continue
            row, bundle = evaluate_config_setting(source, source_tag, full_metrics, config, setting, profile_rows)
            rows.append(row)
            bundles[row["config_uid"]] = bundle
            done += 1
            print(
                f"[{done:03d}/{total}] {source_tag} {row['group_name']} {row['scope_label']} "
                f"stolen={row['stolen_key_eer']:.6f} unknown={row['unknown_key_eer']:.6f} rev={row['revocation_unlinkability']:.6f}",
                flush=True,
            )
    return rows, bundles


def rows_by_key(rows: list[dict[str, Any]]) -> dict[tuple[str, str, str], dict[str, Any]]:
    return {(row["source_tag"], row["group_name"], row["setting_key"]): row for row in rows}


def reference_group_for_row(row: dict[str, Any], concept: str) -> str | None:
    if concept == "A_best":
        return "OLD_S2_A_best"
    if concept == "train_global_current":
        return "OLD_S3_train_global_current"
    if concept == "train_global_fixed":
        return "G8_train_global_fixed_eta0p08"
    if concept == "constant_current":
        return "OLD_S4_constant_current"
    return None


def attach_reference_metrics(rows: list[dict[str, Any]], bundles: dict[str, dict[str, Any]]) -> None:
    row_lookup = rows_by_key(rows)
    for row in rows:
        for concept, field in [
            ("A_best", "selected_overlap_with_A_best"),
            ("constant_current", "selected_overlap_with_constant_current"),
            ("train_global_current", "selected_overlap_with_train_global_current"),
            ("train_global_fixed", "selected_overlap_with_train_global_fixed"),
        ]:
            group_name = reference_group_for_row(row, concept)
            if group_name is None:
                continue
            ref_row = row_lookup.get((row["source_tag"], group_name, row["setting_key"]))
            if ref_row is None:
                continue
            row[field] = overlap_mean(
                bundles[row["config_uid"]]["selected_lists"],
                bundles[ref_row["config_uid"]]["selected_lists"],
                G_BITS,
            )

        for concept, field in [
            ("A_best", "delta_stolen_vs_A_best"),
            ("train_global_current", "delta_stolen_vs_train_global_current"),
            ("constant_current", "delta_stolen_vs_constant_current"),
        ]:
            group_name = reference_group_for_row(row, concept)
            if group_name is None:
                continue
            ref_row = row_lookup.get((row["source_tag"], group_name, row["setting_key"]))
            if ref_row is None:
                continue
            row[field] = float(row["stolen_key_eer"] - ref_row["stolen_key_eer"])

def config_rows(rows: list[dict[str, Any]], source_tag: str, group_name: str) -> list[dict[str, Any]]:
    return [row for row in rows if row["source_tag"] == source_tag and row["group_name"] == group_name]


def summarize_config(rows: list[dict[str, Any]]) -> dict[str, Any]:
    core_rows = [row for row in rows if row["eval_scope_group"] == "core_window"]
    large30_rows = [row for row in rows if row["eval_scope_group"] == "large_30"]
    large50_rows = [row for row in rows if row["eval_scope_group"] == "large_50"]
    core_values = [float(row["stolen_key_eer"]) for row in core_rows]
    return {
        "core_mean_stolen": safe_mean(core_values),
        "core_std_stolen": safe_std(core_values),
        "large_30_stolen": None if not large30_rows else float(large30_rows[0]["stolen_key_eer"]),
        "large_50_stolen": None if not large50_rows else float(large50_rows[0]["stolen_key_eer"]),
        "unknown_key_eer": None if not core_rows else safe_mean([float(row["unknown_key_eer"]) for row in core_rows]),
        "revocation_unlinkability": None if not core_rows else safe_mean([float(row["revocation_unlinkability"]) for row in core_rows]),
        "full1024_eer": None if not rows else float(rows[0]["full1024_eer"]),
        "core_rows": core_rows,
        "large30_row": None if not large30_rows else large30_rows[0],
        "large50_row": None if not large50_rows else large50_rows[0],
    }


def build_baseline_reproduction(rows: list[dict[str, Any]]) -> dict[str, Any]:
    references = {
        "OLD_S0_random": 0.079351,
        "OLD_S1_PRNG": 0.078937,
        "OLD_S2_A_best": 0.077533,
        "OLD_S3_train_global_current": 0.075850,
        "OLD_S4_constant_current": 0.071683,
        "OLD_S5_inverted_current": 0.080788,
    }
    large30_refs = {
        "OLD_S2_A_best": 0.077367,
        "OLD_S3_train_global_current": 0.075939,
        "OLD_S4_constant_current": 0.071719,
        "OLD_S5_inverted_current": 0.080783,
    }
    payload: dict[str, Any] = {"full1024_reference": FULL1024_REFERENCE}
    for group_name, target in references.items():
        summary = summarize_config(config_rows(rows, "base", group_name))
        actual = summary["core_mean_stolen"]
        payload[group_name] = {
            "core_mean_actual": actual,
            "core_mean_target": target,
            "core_mean_delta": None if actual is None else float(actual - target),
            "core_mean_reproduced": bool(actual is not None and abs(float(actual) - float(target)) <= REPRO_TOL),
        }
        if group_name in large30_refs:
            actual_large = summary["large_30_stolen"]
            target_large = large30_refs[group_name]
            payload[group_name]["large_30_actual"] = actual_large
            payload[group_name]["large_30_target"] = target_large
            payload[group_name]["large_30_delta"] = None if actual_large is None else float(actual_large - target_large)
            payload[group_name]["large_30_reproduced"] = bool(
                actual_large is not None and abs(float(actual_large) - float(target_large)) <= REPRO_TOL
            )
    payload["full1024_ok"] = bool(abs(float(config_rows(rows, "base", "OLD_S0_random")[0]["full1024_eer"]) - FULL1024_REFERENCE) <= FULL1024_TOL)
    payload["baseline_reproduced"] = bool(
        payload["full1024_ok"]
        and all(payload[group]["core_mean_reproduced"] for group in references)
        and all(payload[group].get("large_30_reproduced", True) for group in references)
    )
    return payload


def find_best_group(rows: list[dict[str, Any]], prefix: str) -> tuple[str, dict[str, Any]]:
    candidates = sorted(
        [
            (row["group_name"], summarize_config(config_rows(rows, "base", row["group_name"])))
            for row in rows
            if row["source_tag"] == "base" and row["group_name"].startswith(prefix) and row["eval_scope_group"] == "core_window"
        ],
        key=lambda item: float(item[1]["core_mean_stolen"]),
    )
    return candidates[0]


def summarise_tie_breaking(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    group_names = sorted(
        {
            row["group_name"]
            for row in rows
            if row["source_tag"] == "base" and bool(row["is_tie_breaking_ablation"])
        }
    )
    output: list[dict[str, Any]] = []
    current_cache: dict[float, dict[str, Any]] = {}
    for eta in (0.05, 0.08):
        group = "S4_constant_current" if eta == 0.05 else "T_constant_current_eta0p08"
        large30_row = summarize_config(config_rows(rows, "base", group))["large30_row"]
        if large30_row is not None:
            current_cache[eta] = large30_row

    for group_name in group_names:
        group_rows = config_rows(rows, "base", group_name)
        summary = summarize_config(group_rows)
        sample_row = group_rows[0]
        detail_row = summary["large30_row"] or summary["core_rows"][0]
        output.append(
            {
                "group_name": group_name,
                "rank_mode": sample_row["rank_mode"],
                "tie_mode": sample_row["tie_mode"],
                "tie_seed": sample_row.get("tie_seed"),
                "eta": sample_row.get("eta"),
                "core_mean_stolen": summary["core_mean_stolen"],
                "large_30_stolen": summary["large_30_stolen"],
                "large_50_stolen": summary["large_50_stolen"],
                "unknown_key_eer": summary["unknown_key_eer"],
                "revocation_unlinkability": summary["revocation_unlinkability"],
                "full1024_eer": summary["full1024_eer"],
                "selected_index_mean": detail_row["selected_index_mean"],
                "selected_index_std": detail_row["selected_index_std"],
                "selected_low_0_255_ratio": detail_row["selected_low_0_255_ratio"],
                "selected_mid_256_767_ratio": detail_row["selected_mid_256_767_ratio"],
                "selected_high_768_1023_ratio": detail_row["selected_high_768_1023_ratio"],
                "selected_genuine_flip_mean": detail_row["selected_genuine_flip_mean"],
                "selected_impostor_diff_mean": detail_row["selected_impostor_diff_mean"],
                "selected_confidence_mean": detail_row["selected_confidence_mean"],
                "selected_variance_mean": detail_row["selected_variance_mean"],
                "selected_overlap_with_A_best": detail_row["selected_overlap_with_A_best"],
                "selected_overlap_with_current_constant": math.nan,
                "status": sample_row["status"],
                "notes": sample_row["notes"],
            }
        )
        current_row = current_cache.get(float(sample_row.get("eta") or 0.0))
        if current_row is not None:
            output[-1]["selected_overlap_with_current_constant"] = detail_row["selected_overlap_with_constant_current"]
    return output


def bundle_for_row_uid(rows: list[dict[str, Any]], bundles: dict[str, dict[str, Any]], source_tag: str, group_name: str, scope: str) -> dict[str, Any] | None:
    matching = [
        row for row in rows if row["source_tag"] == source_tag and row["group_name"] == group_name and row["eval_scope_group"] == scope
    ]
    if not matching:
        return None
    return bundles.get(matching[0]["config_uid"])


def combine_bundles(bundles_list: list[dict[str, Any]], dim: int, profile_rows: list[dict[str, Any]]) -> dict[str, Any]:
    all_selected = []
    all_selected_original = []
    for bundle in bundles_list:
        all_selected.extend(bundle["selected_lists"])
        all_selected_original.extend(bundle["selected_lists_original"])
    counts, frequencies = selection_frequency(all_selected, dim)
    counts_original, frequencies_original = selection_frequency(all_selected_original, dim)
    stats = selected_index_stats(all_selected, dim)
    stats.update(selected_quality_summary(profile_rows, counts_original))
    original_stats = selected_index_stats(all_selected_original, dim)
    return {
        "selected_lists": all_selected,
        "selected_lists_original": all_selected_original,
        "counts": counts,
        "frequencies": frequencies,
        "counts_original": counts_original,
        "frequencies_original": frequencies_original,
        "stats": stats,
        "original_stats": original_stats,
    }


def build_selected_analysis(
    rows: list[dict[str, Any]],
    bundles: dict[str, dict[str, Any]],
    profile_rows: list[dict[str, Any]],
    bit_corr: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    selected_rows: list[dict[str, Any]] = []
    block_rows_out: list[dict[str, Any]] = []
    selector_corr: dict[str, Any] = {}

    hash_groups = sorted(
        {
            row["group_name"]
            for row in rows
            if row["source_tag"] == "base"
            and row["group_name"].startswith("T_constant_hash_tie_eta0p05")
            and row["eval_scope_group"] == "core_window"
        }
    )
    random_groups = sorted(
        {
            row["group_name"]
            for row in rows
            if row["source_tag"] == "base"
            and row["group_name"].startswith("T_constant_random_tie_eta0p05")
            and row["eval_scope_group"] == "core_window"
        }
    )
    best_hash_group, _ = min(
        ((group, summarize_config(config_rows(rows, "base", group))) for group in hash_groups),
        key=lambda item: float(item[1]["core_mean_stolen"]),
    )
    best_random_group, _ = min(
        ((group, summarize_config(config_rows(rows, "base", group))) for group in random_groups),
        key=lambda item: float(item[1]["core_mean_stolen"]),
    )

    specs: list[tuple[str, dict[str, Any]]] = [
        ("A_best_pure_chaos", bundle_for_row_uid(rows, bundles, "base", "S2_A_best_pure_chaos", "large_30")),
        ("train_global_eta0p08", bundle_for_row_uid(rows, bundles, "base", "S3_train_global_best", "large_30")),
        ("constant_current_eta0p05", bundle_for_row_uid(rows, bundles, "base", "S4_constant_current", "large_30")),
        ("constant_average_tie_eta0p05", bundle_for_row_uid(rows, bundles, "base", "T_constant_average_tie_eta0p05", "large_30")),
        ("constant_hash_tie_best", bundle_for_row_uid(rows, bundles, "base", best_hash_group, "large_30")),
        (
            "constant_hash_tie_average",
            combine_bundles(
                [
                    bundle_for_row_uid(rows, bundles, "base", group, "large_30")
                    for group in hash_groups
                    if bundle_for_row_uid(rows, bundles, "base", group, "large_30") is not None
                ],
                dim=1024,
                profile_rows=profile_rows,
            ),
        ),
        ("constant_random_tie_best", bundle_for_row_uid(rows, bundles, "base", best_random_group, "large_30")),
        (
            "constant_random_tie_average",
            combine_bundles(
                [
                    bundle_for_row_uid(rows, bundles, "base", group, "large_30")
                    for group in random_groups
                    if bundle_for_row_uid(rows, bundles, "base", group, "large_30") is not None
                ],
                dim=1024,
                profile_rows=profile_rows,
            ),
        ),
        ("random_seed5_eta0p05", bundle_for_row_uid(rows, bundles, "base", "S6_random_seed5", "large_30")),
        ("random_seed50_eta0p05", bundle_for_row_uid(rows, bundles, "base", "S9_random_seed50", "large_30")),
        ("random_seed100_eta0p05", bundle_for_row_uid(rows, bundles, "base", "S10_random_seed100", "large_30")),
        ("random_seed20260504_eta0p05", bundle_for_row_uid(rows, bundles, "base", "S5_random_seed20260504", "large_30")),
        ("shuffled_train_best", bundle_for_row_uid(rows, bundles, "base", "S8_shuffled_train_seed20", "large_30")),
        ("inverted_train_eta0p08", bundle_for_row_uid(rows, bundles, "base", "S7_inverted_train", "large_30")),
        ("index_ascending", bundle_for_row_uid(rows, bundles, "base", "I_index_ascending_eta0p05", "large_30")),
        ("index_descending", bundle_for_row_uid(rows, bundles, "base", "I_index_descending_eta0p05", "large_30")),
    ]

    for selector_name, bundle in specs:
        if bundle is None:
            continue
        counts = np.asarray(bundle["counts_original"], dtype=np.float64)
        freq = np.asarray(bundle["frequencies_original"], dtype=np.float64)
        row = {
            "selector_name": selector_name,
            "selected_index_mean": bundle["original_stats"]["selected_index_mean"],
            "selected_index_std": bundle["original_stats"]["selected_index_std"],
            "selected_index_min": bundle["original_stats"]["selected_index_min"],
            "selected_index_max": bundle["original_stats"]["selected_index_max"],
        }
        row.update(block_ratio_stats(counts))
        row.update(selected_quality_summary(profile_rows, counts))
        row.update(wide_frequency_columns(counts, freq))
        selected_rows.append(row)
        block_rows_out.extend(block_rows(selector_name, counts, profile_rows))
        selector_corr[selector_name] = selected_frequency_correlations(freq, profile_rows)

    bit_corr["selector_frequency_correlations"] = selector_corr
    return selected_rows, block_rows_out, {
        "best_hash_group": best_hash_group,
        "best_random_group": best_random_group,
    }


def build_permutation_summary(
    rows: list[dict[str, Any]],
    bundles: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    selectors = [
        ("S2_A_best_pure_chaos", "A_best_pure_chaos"),
        ("S4_constant_current", "constant_current_eta0p05"),
        ("T_constant_average_tie_eta0p05", "constant_average_tie_eta0p05"),
        ("T_constant_pure_chaos_when_constant_eta0p05", "constant_pure_chaos_when_constant_eta0p05"),
        ("S3_train_global_best", "train_global_eta0p08"),
        ("S6_random_seed5", "random_seed5_eta0p05"),
        ("S5_random_seed20260504", "random_seed20260504_eta0p05"),
    ]
    for perm_seed in PERM_SEEDS:
        source_tag = f"perm_{perm_seed}"
        for group_name, selector_name in selectors:
            matching = config_rows(rows, source_tag, group_name, perm_seed=perm_seed)
            summary = summarize_config(matching)
            large30_row = summary["large30_row"] or matching[0]
            perm_bundle = bundles[large30_row["config_uid"]]
            original_match = config_rows(rows, "base", group_name, perm_seed=None)
            original_large30 = summarize_config(original_match)["large30_row"] or original_match[0]
            original_bundle = bundles[original_large30["config_uid"]]
            overlap = overlap_mean(
                perm_bundle["selected_lists_original"],
                original_bundle["selected_lists_original"],
                G_BITS,
            )
            output.append(
                {
                    "perm_seed": perm_seed,
                    "selector_name": selector_name,
                    "rank_mode": large30_row["rank_mode"],
                    "reliability_source": large30_row["reliability_source"],
                    "eta": large30_row["eta"],
                    "core_mean_stolen": summary["core_mean_stolen"],
                    "large_30_stolen": summary["large_30_stolen"],
                    "unknown_key_eer": summary["unknown_key_eer"],
                    "revocation_unlinkability": summary["revocation_unlinkability"],
                    "full1024_eer": summary["full1024_eer"],
                    "selected_overlap_with_original": overlap,
                    "selected_index_mean_in_permuted_space": perm_bundle["stats"]["selected_index_mean"],
                    "selected_index_mean_in_original_space": perm_bundle["original_stats"]["selected_index_mean"],
                    "selected_block_ratios_original_space": json_text(block_ratio_stats(perm_bundle["counts_original"])),
                    "status": large30_row["status"],
                    "notes": large30_row["notes"],
                }
            )
    return output


def build_bit_quality_correlation(profile_rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "bit_index_correlations": bit_index_correlations(profile_rows),
    }


def build_index_prior_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    constant_current = summarize_config(config_rows(rows, "base", "S4_constant_current"))
    compare_groups = ["I_index_ascending_eta0p05", "I_index_descending_eta0p05"]
    comparisons = {}
    for group in compare_groups:
        summary = summarize_config(config_rows(rows, "base", group))
        comparisons[group] = {
            "core_mean_stolen": summary["core_mean_stolen"],
            "delta_vs_constant_current": None
            if summary["core_mean_stolen"] is None
            else float(summary["core_mean_stolen"] - constant_current["core_mean_stolen"]),
        }
    closest = min(comparisons.items(), key=lambda item: abs(float(item[1]["delta_vs_constant_current"])))
    return {
        "constant_current_core": constant_current["core_mean_stolen"],
        "comparisons": comparisons,
        "closest_to_constant_current": closest[0],
    }


def build_key_findings(
    rows: list[dict[str, Any]],
    tie_rows: list[dict[str, Any]],
    selected_summary_meta: dict[str, Any],
    perm_rows: list[dict[str, Any]],
    bit_corr: dict[str, Any],
    baseline: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], str]:
    a_best = summarize_config(config_rows(rows, "base", "S2_A_best_pure_chaos"))
    train_global = summarize_config(config_rows(rows, "base", "S3_train_global_best"))
    constant_current = summarize_config(config_rows(rows, "base", "S4_constant_current"))
    constant_avg = summarize_config(config_rows(rows, "base", "T_constant_average_tie_eta0p05"))
    constant_pure = summarize_config(config_rows(rows, "base", "T_constant_pure_chaos_when_constant_eta0p05"))
    reverse_index = summarize_config(config_rows(rows, "base", "T_constant_reverse_index_tie_eta0p05"))
    hash_eta05 = [row for row in tie_rows if row["rank_mode"] == RANK_MODE_HASH_TIE and float(row["eta"]) == 0.05]
    random_eta05 = [row for row in tie_rows if row["rank_mode"] == RANK_MODE_RANDOM_TIE and float(row["eta"]) == 0.05]
    index_prior_summary = build_index_prior_summary(rows)

    perm_constant = [row for row in perm_rows if row["selector_name"] == "constant_current_eta0p05"]
    perm_train = [row for row in perm_rows if row["selector_name"] == "train_global_eta0p08"]
    constant_perm_mean = safe_mean([float(row["core_mean_stolen"]) for row in perm_constant])
    train_perm_mean = safe_mean([float(row["core_mean_stolen"]) for row in perm_train])
    constant_perm_gap = float(constant_perm_mean - constant_current["core_mean_stolen"])
    train_perm_gap = float(train_perm_mean - train_global["core_mean_stolen"])

    q8_row = next(row for row in tie_rows if row["group_name"] == "S4_constant_current")
    a_best_large30 = summarize_config(config_rows(rows, "base", "S2_A_best_pure_chaos"))["large30_row"]
    q9_flip_lower = bool(q8_row["selected_genuine_flip_mean"] < a_best_large30["selected_genuine_flip_mean"])
    q10_diff_higher = bool(q8_row["selected_impostor_diff_mean"] > a_best_large30["selected_impostor_diff_mean"])

    tie_bias_detected = bool(
        constant_current["core_mean_stolen"] + 0.003 < constant_avg["core_mean_stolen"]
        and abs(float(constant_pure["core_mean_stolen"]) - float(a_best["core_mean_stolen"])) <= 0.0015
    )
    bit_index_prior_detected = bool(
        reverse_index["core_mean_stolen"] >= constant_current["core_mean_stolen"] + 0.003
        or abs(float(bit_corr["bit_index_correlations"]["corr(bit_index, train_stable_discriminative_score)"])) >= 0.1
    )
    permutation_sensitive = bool(constant_perm_gap >= 0.0020)
    reliability_semantic_signal = bool(
        summarize_config(config_rows(rows, "base", "S7_inverted_train"))["core_mean_stolen"]
        >= train_global["core_mean_stolen"] + 0.003
    )

    recommendation = (
        "RankFusion-Fix + Reliability-Redesign first; do not treat constant/random/shuffled reliability as deployable, and pause Deploy-Refine as the main next step."
    )

    decision_flags = {
        "baseline_reproduced": bool(baseline["baseline_reproduced"]),
        "constant_current_reproduced": bool(baseline["S4_constant_current"]["core_mean_reproduced"]),
        "tie_breaking_bias_detected": tie_bias_detected,
        "bit_index_prior_detected": bit_index_prior_detected,
        "permutation_sensitive": permutation_sensitive,
        "constant_reduces_to_A_best_under_average_tie": bool(
            abs(float(constant_avg["core_mean_stolen"]) - float(a_best["core_mean_stolen"])) <= 0.0015
        ),
        "constant_reduces_to_A_best_under_pure_chaos_when_constant": bool(
            abs(float(constant_pure["core_mean_stolen"]) - float(a_best["core_mean_stolen"])) <= 0.0010
        ),
        "hash_tie_still_strong": bool(safe_mean([float(row["core_mean_stolen"]) for row in hash_eta05]) <= float(a_best["core_mean_stolen"])),
        "random_tie_still_strong": bool(safe_mean([float(row["core_mean_stolen"]) for row in random_eta05]) <= float(a_best["core_mean_stolen"])),
        "reverse_index_degrades": bool(reverse_index["core_mean_stolen"] >= constant_current["core_mean_stolen"] + 0.003),
        "reliability_semantic_signal_detected": reliability_semantic_signal,
        "recommended_rankfusion_fix": True,
        "recommended_reliability_redesign": True,
        "recommended_deploy_refine": False,
    }

    key_findings = {
        "q1_baseline_reproduced": baseline["baseline_reproduced"],
        "q2_constant_current_reproduced": baseline["S4_constant_current"]["core_mean_reproduced"],
        "q3_constant_average_tie_returns_near_A_best": {
            "core_mean": constant_avg["core_mean_stolen"],
            "A_best_core_mean": a_best["core_mean_stolen"],
        },
        "q4_constant_hash_tie_still_strong": {
            "mean": safe_mean([float(row["core_mean_stolen"]) for row in hash_eta05]),
            "std": safe_std([float(row["core_mean_stolen"]) for row in hash_eta05]),
            "best_group": selected_summary_meta["best_hash_group"],
        },
        "q5_constant_random_tie_still_strong": {
            "mean": safe_mean([float(row["core_mean_stolen"]) for row in random_eta05]),
            "std": safe_std([float(row["core_mean_stolen"]) for row in random_eta05]),
            "best_group": selected_summary_meta["best_random_group"],
        },
        "q6_reverse_index_tie_degrades": reverse_index["core_mean_stolen"],
        "q7_index_ascending_or_descending_closer_to_constant_current": index_prior_summary["closest_to_constant_current"],
        "q8_constant_current_selected_bits_bias": {
            "selected_low_0_255_ratio": q8_row["selected_low_0_255_ratio"],
            "selected_mid_256_767_ratio": q8_row["selected_mid_256_767_ratio"],
            "selected_high_768_1023_ratio": q8_row["selected_high_768_1023_ratio"],
        },
        "q9_constant_current_selected_bits_have_lower_genuine_flip": q9_flip_lower,
        "q10_constant_current_selected_bits_have_higher_impostor_diff": q10_diff_higher,
        "q11_bit_index_correlates_with_quality": bit_corr["bit_index_correlations"],
        "q12_permutation_after_constant_current": {
            "mean_core": constant_perm_mean,
            "delta_vs_original": constant_perm_gap,
        },
        "q13_permutation_after_train_global": {
            "mean_core": train_perm_mean,
            "delta_vs_original": train_perm_gap,
        },
        "q14_strong_result_likely_source": (
            "constant/shuffled/random gains are more consistent with rank-fusion tie/index bias plus selector-side search effect than with semantic reliability alone"
        ),
        "q15_next_step": "RankFusion-Fix + Reliability-Redesign before any new Deploy-Refine push",
    }
    return key_findings, decision_flags, recommendation


def group_summary(rows: list[dict[str, Any]], group_name: str) -> dict[str, Any]:
    return summarize_config(config_rows(rows, "base", group_name))


def group_large30_row(rows: list[dict[str, Any]], group_name: str) -> dict[str, Any] | None:
    return group_summary(rows, group_name)["large30_row"]


def build_selected_analysis_fixed(
    rows: list[dict[str, Any]],
    bundles: dict[str, dict[str, Any]],
    profile_rows: list[dict[str, Any]],
    bit_corr: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    specs = [
        ("A_best", "OLD_S2_A_best"),
        ("old_constant_current", "OLD_S4_constant_current"),
        ("constant_fixed_pure_chaos_when_constant", "G4_constant_fixed_pure_chaos_when_constant"),
        ("constant_fixed_average_tie", "G5_constant_fixed_average_tie"),
        ("constant_fixed_stable_fixed_rank", "G6_constant_fixed_stable_fixed_rank"),
        ("train_global_current", "OLD_S3_train_global_current"),
        ("train_global_fixed", "G8_train_global_fixed_eta0p08"),
        ("shuffled_train_fixed_seed20", "G10_shuffled_train_fixed_seed20_eta0p08"),
        ("random_fixed_seed5", "G11_random_reliability_fixed_seed5_eta0p05"),
        ("random_fixed_seed20260504", "G11_random_reliability_fixed_seed20260504_eta0p05"),
        ("inverted_train_fixed", "G12_inverted_train_fixed_eta0p08"),
    ]
    selected_rows: list[dict[str, Any]] = []
    block_rows_out: list[dict[str, Any]] = []
    selector_corr: dict[str, Any] = {}

    for selector_name, group_name in specs:
        bundle = bundle_for_row_uid(rows, bundles, "base", group_name, "large_30")
        row_ref = group_large30_row(rows, group_name)
        if bundle is None or row_ref is None:
            continue
        counts = np.asarray(bundle["counts_original"], dtype=np.float64)
        frequencies = np.asarray(bundle["frequencies_original"], dtype=np.float64)
        row = {
            "selector_name": selector_name,
            "group_name": group_name,
            "selected_index_mean": bundle["original_stats"]["selected_index_mean"],
            "selected_index_std": bundle["original_stats"]["selected_index_std"],
            "selected_index_min": bundle["original_stats"]["selected_index_min"],
            "selected_index_max": bundle["original_stats"]["selected_index_max"],
            "selected_overlap_with_A_best": row_ref["selected_overlap_with_A_best"],
            "selected_overlap_with_constant_current": row_ref["selected_overlap_with_constant_current"],
            "selected_overlap_with_train_global_current": row_ref["selected_overlap_with_train_global_current"],
            "selected_overlap_with_train_global_fixed": row_ref["selected_overlap_with_train_global_fixed"],
        }
        row.update(block_ratio_stats(counts))
        row.update(selected_quality_summary(profile_rows, counts))
        selected_rows.append(row)
        block_rows_out.extend(block_rows(selector_name, counts, profile_rows))
        selector_corr[selector_name] = selected_frequency_correlations(frequencies, profile_rows)

    bit_corr["selector_frequency_correlations"] = selector_corr
    return selected_rows, block_rows_out


def apply_pass_flags(rows: list[dict[str, Any]]) -> None:
    row_lookup = rows_by_key(rows)
    for row in rows:
        a_best_row = row_lookup.get((row["source_tag"], "OLD_S2_A_best", row["setting_key"]))
        train_fixed_row = row_lookup.get((row["source_tag"], "G8_train_global_fixed_eta0p08", row["setting_key"]))

        if row["is_constant_control"] and row["is_fixed_rank"]:
            if a_best_row is not None:
                row["pass_constant_fixed_returns_to_A_best"] = bool(
                    abs(float(row["stolen_key_eer"]) - float(a_best_row["stolen_key_eer"])) <= REPRO_TOL
                )

        if row["is_deploy_recheck"] and row["reliability_source"] == "train_global":
            if a_best_row is not None:
                row["pass_train_fixed_improves_A_best"] = bool(
                    float(row["stolen_key_eer"]) < float(a_best_row["stolen_key_eer"])
                )
            row["pass_train_fixed_deploy_guardrail"] = bool(
                row["pass_train_fixed_improves_A_best"]
                and float(row["unknown_key_eer"]) <= 0.001
                and float(row["revocation_unlinkability"]) >= 0.396
                and bool(row["pass_full1024_unchanged"])
            )

        if row["is_shuffled_control"] and train_fixed_row is not None:
            row["pass_shuffled_not_stronger_than_train"] = bool(
                float(row["stolen_key_eer"]) >= float(train_fixed_row["stolen_key_eer"]) - 1e-12
            )

        if row["is_random_control"] and train_fixed_row is not None:
            row["pass_random_not_stronger_than_train"] = bool(
                float(row["stolen_key_eer"]) >= float(train_fixed_row["stolen_key_eer"]) - 1e-12
            )

        if row["is_inverted_control"] and train_fixed_row is not None:
            row["pass_inverted_degrades"] = bool(
                float(row["stolen_key_eer"]) >= float(train_fixed_row["stolen_key_eer"]) + 0.002
            )

        if row["is_constant_control"] and row["is_fixed_rank"]:
            row["pass_overall"] = bool(row["pass_full1024_unchanged"] and row["pass_constant_fixed_returns_to_A_best"])
        elif row["is_deploy_recheck"] and row["reliability_source"] == "train_global":
            row["pass_overall"] = bool(row["pass_full1024_unchanged"] and row["pass_train_fixed_improves_A_best"])
        elif row["is_shuffled_control"]:
            row["pass_overall"] = bool(row["pass_full1024_unchanged"] and row["pass_shuffled_not_stronger_than_train"])
        elif row["is_random_control"]:
            row["pass_overall"] = bool(row["pass_full1024_unchanged"] and row["pass_random_not_stronger_than_train"])
        elif row["is_inverted_control"]:
            row["pass_overall"] = bool(row["pass_full1024_unchanged"] and row["pass_inverted_degrades"])
        else:
            row["pass_overall"] = bool(row["pass_full1024_unchanged"])


def build_tie_fix_ablation_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    group_names = [
        "T0_constant_current_old_bias",
        "T1_constant_fixed_pure_chaos_when_constant",
        "T2_constant_fixed_average_tie",
        *[f"T3_constant_fixed_hash_tie_seed{seed}" for seed in TIE_SEEDS],
        "T4_constant_fixed_stable_fixed_rank",
    ]
    output: list[dict[str, Any]] = []
    for group_name in group_names:
        group_rows = config_rows(rows, "base", group_name)
        if not group_rows:
            continue
        summary = summarize_config(group_rows)
        detail = summary["large30_row"] or summary["core_rows"][0]
        output.append(
            {
                "group_name": group_name,
                "fix_mode": detail["fix_mode"],
                "tie_mode": detail["tie_mode"],
                "tie_seed": detail["tie_seed"],
                "eta": detail["eta"],
                "core_mean_stolen": summary["core_mean_stolen"],
                "large_30_stolen": summary["large_30_stolen"],
                "large_50_stolen": summary["large_50_stolen"],
                "unknown_key_eer": summary["unknown_key_eer"],
                "revocation_unlinkability": summary["revocation_unlinkability"],
                "full1024_eer": summary["full1024_eer"],
                "selected_index_mean": detail["selected_index_mean"],
                "selected_index_std": detail["selected_index_std"],
                "selected_low_0_255_ratio": detail["selected_low_0_255_ratio"],
                "selected_mid_256_767_ratio": detail["selected_mid_256_767_ratio"],
                "selected_high_768_1023_ratio": detail["selected_high_768_1023_ratio"],
                "selected_genuine_flip_mean": detail["selected_test_genuine_flip_mean"],
                "selected_impostor_diff_mean": detail["selected_test_impostor_diff_mean"],
                "selected_confidence_mean": detail["selected_test_confidence_mean"],
                "selected_variance_mean": detail["selected_test_bit_variance_mean"],
                "selected_overlap_with_A_best": detail["selected_overlap_with_A_best"],
                "selected_overlap_with_constant_current": detail["selected_overlap_with_constant_current"],
                "constant_fallback_triggered": detail["constant_fallback_triggered"],
                "num_reliability_ties": detail["num_reliability_ties"],
                "tie_handling_method": detail["tie_handling_method"],
                "uses_bit_index_tie_break": detail["uses_bit_index_tie_break"],
                "status": detail["status"],
                "notes": detail["notes"],
            }
        )
    return output


def build_aggregate_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for row in rows:
        key = (
            row["group_name"],
            row["reliability_source"],
            row["reliability_mode"],
            row["rank_mode"],
            row["fix_mode"],
            row["eta"],
            row["eval_scope_group"],
        )
        grouped.setdefault(key, []).append(row)

    output: list[dict[str, Any]] = []
    for key, subset in grouped.items():
        stolen = [float(row["stolen_key_eer"]) for row in subset]
        weighted = [float(row["ctm_weighted_eer"]) for row in subset]
        unknown = [float(row["unknown_key_eer"]) for row in subset]
        rev = [float(row["revocation_unlinkability"]) for row in subset]
        full = [float(row["full1024_eer"]) for row in subset]
        output.append(
            {
                "group_name": key[0],
                "reliability_source": key[1],
                "reliability_mode": key[2],
                "rank_mode": key[3],
                "fix_mode": key[4],
                "eta": key[5],
                "eval_scope_group": key[6],
                "n_runs": len(subset),
                "stolen_key_eer_mean": safe_mean(stolen),
                "stolen_key_eer_std": safe_std(stolen),
                "stolen_key_eer_min": float(min(stolen)),
                "stolen_key_eer_max": float(max(stolen)),
                "stolen_key_eer_median": float(np.median(np.asarray(stolen, dtype=np.float64))),
                "ctm_weighted_eer_mean": safe_mean(weighted),
                "ctm_weighted_eer_std": safe_std(weighted),
                "unknown_key_eer_mean": safe_mean(unknown),
                "unknown_key_eer_std": safe_std(unknown),
                "revocation_unlinkability_mean": safe_mean(rev),
                "revocation_unlinkability_std": safe_std(rev),
                "full1024_eer_mean": safe_mean(full),
                "full1024_eer_std": safe_std(full),
                "selected_index_mean": safe_mean([float(row["selected_index_mean"]) for row in subset]),
                "selected_low_0_255_ratio": safe_mean([float(row["selected_low_0_255_ratio"]) for row in subset]),
                "selected_high_768_1023_ratio": safe_mean([float(row["selected_high_768_1023_ratio"]) for row in subset]),
                "selected_overlap_with_A_best_mean": safe_mean([float(row["selected_overlap_with_A_best"]) for row in subset]),
                "pass_full1024_unchanged_rate": safe_mean([float(bool(row["pass_full1024_unchanged"])) for row in subset]),
                "pass_train_fixed_improves_A_best_rate": safe_mean([float(bool(row["pass_train_fixed_improves_A_best"])) for row in subset]),
                "pass_train_fixed_deploy_guardrail_rate": safe_mean([float(bool(row["pass_train_fixed_deploy_guardrail"])) for row in subset]),
                "pass_inverted_degrades_rate": safe_mean([float(bool(row["pass_inverted_degrades"])) for row in subset]),
                "pass_overall_rate": safe_mean([float(bool(row["pass_overall"])) for row in subset]),
            }
        )
    return output


def build_fixed_deploy_recheck_json(rows: list[dict[str, Any]]) -> dict[str, Any]:
    groups = [
        "OLD_S2_A_best",
        "OLD_S3_train_global_current",
        "G8_train_global_fixed_eta0p05",
        "G8_train_global_fixed_eta0p08",
        "G8_train_global_fixed_eta0p10",
        "G9_train_global_fixed_median_eta0p08",
        "G10_shuffled_train_fixed_seed20_eta0p08",
        "G11_random_reliability_fixed_seed5_eta0p05",
        "G11_random_reliability_fixed_seed20260504_eta0p05",
        "G12_inverted_train_fixed_eta0p08",
    ]
    payload: dict[str, Any] = {}
    for group_name in groups:
        summary = group_summary(rows, group_name)
        payload[group_name] = {
            "core_mean_stolen": summary["core_mean_stolen"],
            "large_30_stolen": summary["large_30_stolen"],
            "large_50_stolen": summary["large_50_stolen"],
            "unknown_key_eer": summary["unknown_key_eer"],
            "revocation_unlinkability": summary["revocation_unlinkability"],
            "full1024_eer": summary["full1024_eer"],
        }
    return payload


def build_rankfusion_fix_findings(
    rows: list[dict[str, Any]],
    tie_rows: list[dict[str, Any]],
    selected_rows: list[dict[str, Any]],
    bit_corr: dict[str, Any],
    baseline: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, bool], dict[str, Any]]:
    a_best = group_summary(rows, "OLD_S2_A_best")
    train_current = group_summary(rows, "OLD_S3_train_global_current")
    constant_current = group_summary(rows, "OLD_S4_constant_current")
    constant_pure = group_summary(rows, "G4_constant_fixed_pure_chaos_when_constant")
    constant_avg = group_summary(rows, "G5_constant_fixed_average_tie")
    constant_stable = group_summary(rows, "G6_constant_fixed_stable_fixed_rank")
    train_fixed = group_summary(rows, "G8_train_global_fixed_eta0p08")
    shuffled_fixed = group_summary(rows, "G10_shuffled_train_fixed_seed20_eta0p08")
    random_seed5 = group_summary(rows, "G11_random_reliability_fixed_seed5_eta0p05")
    random_seed20260504 = group_summary(rows, "G11_random_reliability_fixed_seed20260504_eta0p05")
    inverted_fixed = group_summary(rows, "G12_inverted_train_fixed_eta0p08")

    selected_lookup = {row["selector_name"]: row for row in selected_rows}
    constant_fixed_selected = selected_lookup.get("constant_fixed_stable_fixed_rank", {})
    train_fixed_selected = selected_lookup.get("train_global_fixed", {})

    train_fixed_strong = bool(
        train_fixed["core_mean_stolen"] <= 0.0755
        and (train_fixed["large_30_stolen"] or math.inf) <= 0.0755
        and (train_fixed["unknown_key_eer"] or math.inf) <= 0.001
        and (train_fixed["revocation_unlinkability"] or -math.inf) >= 0.396
    )
    train_fixed_improves = bool(train_fixed["core_mean_stolen"] < a_best["core_mean_stolen"] and (train_fixed["large_30_stolen"] or math.inf) < (a_best["large_30_stolen"] or math.inf))
    train_fixed_acceptable = bool(train_fixed_improves and train_fixed["core_mean_stolen"] <= 0.0762)
    reliability_direction_signal = bool(inverted_fixed["core_mean_stolen"] >= train_fixed["core_mean_stolen"] + 0.002)
    shuffled_problematic = bool(shuffled_fixed["core_mean_stolen"] < train_fixed["core_mean_stolen"] - 1e-12)
    random_problematic = bool(min(random_seed5["core_mean_stolen"], random_seed20260504["core_mean_stolen"]) < train_fixed["core_mean_stolen"] - 1e-12)
    constant_bias_removed = bool(
        abs(float(constant_fixed_selected.get("selected_low_0_255_ratio", math.nan)) - 0.25) <= 0.02
        and abs(float(constant_fixed_selected.get("selected_high_768_1023_ratio", math.nan)) - 0.25) <= 0.02
    )
    constant_returns = bool(abs(float(constant_stable["core_mean_stolen"]) - float(a_best["core_mean_stolen"])) <= REPRO_TOL)
    rankfusion_fix_success = bool(constant_returns and constant_bias_removed)

    if train_fixed_strong and not shuffled_problematic and not random_problematic:
        recommendation = {
            "primary": "Deploy-Refine",
            "reason": "fixed train-global still improves A-best and clears the strong deploy guardrail.",
        }
    elif train_fixed_acceptable and reliability_direction_signal:
        recommendation = {
            "primary": "Reliability-Redesign",
            "secondary": "Deploy-Refine later",
            "reason": "fixed train-global still carries signal, but the margin is not strong enough to skip redesign.",
        }
    else:
        recommendation = {
            "primary": "Reliability-Redesign",
            "secondary": "Structural-Prior" if (shuffled_problematic or random_problematic) else "Deploy-Refine not yet",
            "reason": "after removing index bias, the remaining reliability gain is weak or still confounded by selector-side effects.",
        }

    decision_flags = {
        "baseline_reproduced": bool(baseline["baseline_reproduced"]),
        "old_constant_bias_reproduced": bool(baseline["OLD_S4_constant_current"]["core_mean_reproduced"]),
        "rankfusion_fix_success": rankfusion_fix_success,
        "constant_fixed_returns_to_A_best": constant_returns,
        "constant_fixed_low_index_bias_removed": constant_bias_removed,
        "train_global_fixed_improves_A_best": train_fixed_improves,
        "train_global_fixed_strong_deploy": train_fixed_strong,
        "train_global_fixed_acceptable_signal": train_fixed_acceptable,
        "reliability_direction_signal": reliability_direction_signal,
        "shuffled_fixed_problematic": shuffled_problematic,
        "random_fixed_problematic": random_problematic,
        "recommend_reliability_redesign": recommendation["primary"] == "Reliability-Redesign",
        "recommend_deploy_refine": recommendation["primary"] == "Deploy-Refine",
        "recommend_structural_prior": bool(recommendation.get("secondary") == "Structural-Prior"),
        "final_deploy_candidate_available": bool(train_fixed_acceptable or train_fixed_strong),
    }

    key_findings = {
        "q1_old_constant_current_reproduced": baseline["OLD_S4_constant_current"],
        "q2_stable_fixed_rank_returns_constant_to_A_best": {
            "stable_fixed_rank_core": constant_stable["core_mean_stolen"],
            "A_best_core": a_best["core_mean_stolen"],
            "pass": constant_returns,
        },
        "q3_fixed_constant_selected_bits_low_index_bias_removed": {
            "selected_low_0_255_ratio": constant_fixed_selected.get("selected_low_0_255_ratio"),
            "selected_high_768_1023_ratio": constant_fixed_selected.get("selected_high_768_1023_ratio"),
            "pass": constant_bias_removed,
        },
        "q4_train_global_fixed_still_beats_A_best": {
            "train_global_fixed_core": train_fixed["core_mean_stolen"],
            "A_best_core": a_best["core_mean_stolen"],
            "pass": train_fixed_improves,
        },
        "q5_train_global_fixed_delta_vs_old_train_global_current": float(train_fixed["core_mean_stolen"] - train_current["core_mean_stolen"]),
        "q6_train_global_fixed_reaches_strong_deploy": train_fixed_strong,
        "q7_shuffled_fixed_still_anomalously_strong": {
            "core_mean": shuffled_fixed["core_mean_stolen"],
            "stronger_than_train_global_fixed": shuffled_problematic,
        },
        "q8_random_seed5_and_20260504_fixed": {
            "seed5_core": random_seed5["core_mean_stolen"],
            "seed20260504_core": random_seed20260504["core_mean_stolen"],
            "problematic": random_problematic,
        },
        "q9_inverted_fixed_degrades": {
            "inverted_core": inverted_fixed["core_mean_stolen"],
            "train_global_fixed_core": train_fixed["core_mean_stolen"],
            "pass": reliability_direction_signal,
        },
        "q10_remaining_true_reliability_gain_after_fix": float(a_best["core_mean_stolen"] - train_fixed["core_mean_stolen"]),
        "q11_next_step": recommendation,
        "q12_fixed_train_global_allowed_as_deploy_candidate": bool(train_fixed_acceptable or train_fixed_strong),
        "notes": {
            "constant_average_tie_core": constant_avg["core_mean_stolen"],
            "constant_current_core": constant_current["core_mean_stolen"],
            "bit_index_correlations": bit_corr["bit_index_correlations"],
            "train_global_fixed_selected_low_high": {
                "low": train_fixed_selected.get("selected_low_0_255_ratio"),
                "high": train_fixed_selected.get("selected_high_768_1023_ratio"),
            },
        },
    }
    return key_findings, decision_flags, recommendation


def collect_file_list() -> list[str]:
    return [str(path) for path in sorted(ROOT.rglob("*")) if path.is_file() and "__pycache__" not in path.parts]


def print_final_report_fix(
    rows: list[dict[str, Any]],
    selected_rows: list[dict[str, Any]],
    bit_corr: dict[str, Any],
    decision_flags: dict[str, bool],
    recommendation: dict[str, Any],
) -> None:
    selected_lookup = {row["selector_name"]: row for row in selected_rows}

    print("\n新增文件列表:", flush=True)
    for path in collect_file_list():
        print(f"  {path}", flush=True)

    print("\nbaseline reproduction:", flush=True)
    for group in [
        "OLD_S0_random",
        "OLD_S1_PRNG",
        "OLD_S2_A_best",
        "OLD_S3_train_global_current",
        "OLD_S4_constant_current",
    ]:
        summary = group_summary(rows, group)
        print(f"  {group}: core={summary['core_mean_stolen']:.6f} large_30={summary['large_30_stolen']:.6f}", flush=True)

    print("\nconstant fixed 结果:", flush=True)
    for group in [
        "G4_constant_fixed_pure_chaos_when_constant",
        "G5_constant_fixed_average_tie",
        "G6_constant_fixed_stable_fixed_rank",
    ]:
        summary = group_summary(rows, group)
        print(f"  {group}: core={summary['core_mean_stolen']:.6f} large_30={summary['large_30_stolen']:.6f}", flush=True)

    print("\ntrain-global fixed 结果:", flush=True)
    for group in [
        "G8_train_global_fixed_eta0p05",
        "G8_train_global_fixed_eta0p08",
        "G8_train_global_fixed_eta0p10",
        "G9_train_global_fixed_median_eta0p08",
    ]:
        summary = group_summary(rows, group)
        print(f"  {group}: core={summary['core_mean_stolen']:.6f} large_30={summary['large_30_stolen']:.6f}", flush=True)

    print("\nshuffled fixed 结果:", flush=True)
    summary = group_summary(rows, "G10_shuffled_train_fixed_seed20_eta0p08")
    print(f"  G10_shuffled_train_fixed_seed20_eta0p08: core={summary['core_mean_stolen']:.6f} large_30={summary['large_30_stolen']:.6f}", flush=True)

    print("\nrandom fixed seed5 / seed20260504 结果:", flush=True)
    for group in [
        "G11_random_reliability_fixed_seed5_eta0p05",
        "G11_random_reliability_fixed_seed20260504_eta0p05",
    ]:
        summary = group_summary(rows, group)
        print(f"  {group}: core={summary['core_mean_stolen']:.6f} large_30={summary['large_30_stolen']:.6f}", flush=True)

    print("\ninverted fixed 结果:", flush=True)
    summary = group_summary(rows, "G12_inverted_train_fixed_eta0p08")
    print(f"  G12_inverted_train_fixed_eta0p08: core={summary['core_mean_stolen']:.6f} large_30={summary['large_30_stolen']:.6f}", flush=True)

    print("\nselected bit low/high ratio 对比:", flush=True)
    for selector_name in [
        "A_best",
        "old_constant_current",
        "constant_fixed_stable_fixed_rank",
        "train_global_fixed",
    ]:
        row = selected_lookup.get(selector_name)
        if row is None:
            continue
        print(
            f"  {selector_name}: low={row['selected_low_0_255_ratio']:.3f} "
            f"high={row['selected_high_768_1023_ratio']:.3f} mean={row['selected_index_mean']:.2f}",
            flush=True,
        )

    print("\nbit quality correlation 关键结果:", flush=True)
    for key, value in bit_corr["bit_index_correlations"].items():
        print(f"  {key} = {value:.4f}", flush=True)

    print("\nRankFusion-Fix 是否成功:", flush=True)
    print(f"  {decision_flags['rankfusion_fix_success']}", flush=True)
    print("\ntrain-global fixed 是否仍优于 A-best:", flush=True)
    print(f"  {decision_flags['train_global_fixed_improves_A_best']}", flush=True)
    print("\n是否达到 strong deploy:", flush=True)
    print(f"  {decision_flags['train_global_fixed_strong_deploy']}", flush=True)

    print("\n下一步建议:", flush=True)
    print(f"  {recommendation}", flush=True)

    print("\n一句话结论:", flush=True)
    if decision_flags["train_global_fixed_strong_deploy"]:
        print("  去掉 index bias 以后 train-global 仍然站得住，可以把 fixed train-global 作为新的 deploy 主候选。", flush=True)
    elif decision_flags["train_global_fixed_acceptable_signal"]:
        print("  去掉 index bias 以后 train-global 还剩下可用信号，但还不够强，下一步更像 Reliability-Redesign 再接 Deploy-Refine。", flush=True)
    else:
        print("  去掉 index bias 以后主要剩下很弱的 reliability 收益，这轮更应该先做 Reliability-Redesign。", flush=True)


def write_readme() -> None:
    text = """# RankFusion Fix

本实验是 `RankFusion-Sanity` 之后的修正实验。

上一轮已经确认旧 `current rank_fusion` 存在 tie/index bias，因此 `constant-current` 的强结果只能当 diagnostic bias，不能当 deploy 方案。

本轮的核心目标是：

1. 修掉旧 current rank fusion 的隐式 bit-index tie-breaking；
2. 在 reliability 无信息时，让 selector 明确退回 pure chaos / A-best；
3. 重新检查 `train-global / shuffled / random / inverted` 在 fixed rank fusion 下是否仍有意义。

稳定版 `stable_fixed_rank` 的设计原则：

1. reliability 全相等时，直接退回 pure chaos；
2. reliability 存在 tie 时，使用 average rank；
3. 不允许使用 bit index 作为 tie-break；
4. 不训练模型；
5. 不修改 raw embedding；
6. 不修改 raw binary；
7. 不做 confidence gate；
8. 不把旧 constant-current 当 deploy 主方案。

最终结论必须区分：

1. old biased result；
2. fixed neutral behavior；
3. true deploy reliability signal；
4. 下一步更像 `Reliability-Redesign` 还是 `Deploy-Refine`。
"""
    README_PATH.write_text(text, encoding="utf-8")


def main() -> None:
    print(MODE_LINE, flush=True)
    ensure_dirs()
    write_readme()

    test_path = resolve_test_path()
    train_path = resolve_train_path()
    test_source = B.load_embedding_source(BASE_NAME, test_path)
    train_source = B.load_embedding_source("train_embedding", train_path)

    train_rel = confidence_mean_reliability(train_source.embeddings)
    test_rel = confidence_mean_reliability(test_source.embeddings)

    train_quality_rows, train_quality_meta = compute_bit_quality_profile(
        train_source,
        dataset_name="train",
        max_genuine_pairs_per_user=None,
        max_impostor_pairs=100000,
        sample_seed=20260504,
    )
    test_quality_rows, test_quality_meta = compute_bit_quality_profile(
        test_source,
        dataset_name="test",
        max_genuine_pairs_per_user=None,
        max_impostor_pairs=100000,
        sample_seed=20260504,
    )
    profile_rows = merge_train_test_profiles(train_quality_rows, test_quality_rows)

    configs = build_base_configs(train_rel, dim=test_source.dim)
    settings = build_settings()
    config_payload = {
        "mode_line": MODE_LINE,
        "input_embeddings": {
            "test_embedding_path": str(test_path),
            "train_embedding_path": str(train_path),
        },
        "run_budget": {
            "minimal_run": MINIMAL_RUN,
            "core_window_offsets": CORE_WINDOW_OFFSETS,
            "large_30": True,
            "large_50": "key groups only",
            "tie_seeds_run": TIE_SEEDS,
            "skipped_due_budget": [
                "most shuffled_train seeds beyond seed20",
                "random_reliability seeds 50 and 100",
                "train_global fixed average_tie/pure_chaos eta sweeps",
                "optional stable_discriminative probe",
            ],
        },
        "train_reliability_stats": vector_stats(train_rel),
        "test_reliability_stats": vector_stats(test_rel),
        "train_quality_meta": train_quality_meta,
        "test_quality_meta": test_quality_meta,
        "configs": [{k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in config.items() if k != "reliability_array"} for config in configs],
        "settings": settings,
    }
    write_json(CONFIG_JSON, config_payload)

    base_cache = load_pickle_cache(BASE_CACHE_PATH)
    if base_cache is not None:
        base_rows = base_cache["rows"]
        base_bundles = base_cache["bundles"]
        print(f"loaded base cache: {BASE_CACHE_PATH}", flush=True)
    else:
        base_rows, base_bundles = evaluate_suite(test_source, "base", configs, settings, profile_rows)
        save_pickle_cache(BASE_CACHE_PATH, {"rows": base_rows, "bundles": base_bundles})
        print(f"saved base cache: {BASE_CACHE_PATH}", flush=True)

    attach_reference_metrics(base_rows, base_bundles)
    apply_pass_flags(base_rows)

    baseline = build_baseline_reproduction(base_rows)
    bit_corr = build_bit_quality_correlation(profile_rows)
    tie_rows = build_tie_fix_ablation_rows(base_rows)
    selected_analysis_rows, block_analysis_rows = build_selected_analysis_fixed(base_rows, base_bundles, profile_rows, bit_corr)
    aggregate_rows = build_aggregate_rows(base_rows)
    deploy_groups = {
        "OLD_S2_A_best",
        "OLD_S3_train_global_current",
        "G8_train_global_fixed_eta0p05",
        "G8_train_global_fixed_eta0p08",
        "G8_train_global_fixed_eta0p10",
        "G9_train_global_fixed_median_eta0p08",
        "G10_shuffled_train_fixed_seed20_eta0p08",
        "G11_random_reliability_fixed_seed5_eta0p05",
        "G11_random_reliability_fixed_seed20260504_eta0p05",
        "G12_inverted_train_fixed_eta0p08",
    }
    deploy_rows = [row for row in base_rows if row["group_name"] in deploy_groups]
    deploy_json = build_fixed_deploy_recheck_json(base_rows)
    key_findings, decision_flags, recommendation = build_rankfusion_fix_findings(
        base_rows,
        tie_rows,
        selected_analysis_rows,
        bit_corr,
        baseline,
    )

    summary_json = {
        "config": {
            "mode_line": MODE_LINE,
            "training": False,
            "raw_embedding_modified": False,
            "raw_binary_modified": False,
            "kc_nct": False,
            "key_encoder": False,
            "neural_chaos_block": False,
            "confidence_gate": False,
            "trainable_chaos_block": False,
            "G": G_BITS,
            "map_type": MAP_TYPE,
            "order": ORDER,
            "burn_in": BURN_IN,
            "combine_mode": COMBINE_MODE,
            "confidence_power": CONFIDENCE_POWER,
            "minimal_run": MINIMAL_RUN,
        },
        "input_embeddings": {
            "test_embedding_path": str(test_path),
            "train_embedding_path": str(train_path),
        },
        "baseline_reproduction": baseline,
        "old_bias_reproduction": {
            "old_constant_current": group_summary(base_rows, "OLD_S4_constant_current"),
            "old_train_global_current": group_summary(base_rows, "OLD_S3_train_global_current"),
            "index_prior_diagnostic": {
                "index_ascending": group_summary(base_rows, "G13_index_ascending_eta0p05"),
                "index_descending": group_summary(base_rows, "G13_index_descending_eta0p05"),
                "block_descending": group_summary(base_rows, "G13_block_descending_eta0p05"),
                "block_ascending": group_summary(base_rows, "G13_block_ascending_eta0p05"),
            },
        },
        "fix_modes": {
            "current": "legacy biased current rank_fusion",
            "pure_chaos_when_constant": "fallback to pure chaos when reliability is constant; average rank otherwise",
            "average_tie": "average rank for ties without bit-index tie-break",
            "hash_tie": "deterministic hash tie-break without bit-index order",
            "stable_fixed_rank": "pure chaos on constant; average rank on ties; neutral default fixed mode",
        },
        "tie_fix_ablation": tie_rows,
        "fixed_deploy_recheck": deploy_json,
        "selected_bit_analysis": selected_analysis_rows,
        "aggregate": aggregate_rows,
        "key_findings": key_findings,
        "decision_flags": decision_flags,
        "recommendation": recommendation,
        "new_files": sorted(
            set(
                collect_file_list()
                + [
                    str(SUMMARY_CSV),
                    str(SUMMARY_JSON),
                    str(AGG_CSV),
                    str(AGG_JSON),
                    str(DEPLOY_CSV),
                    str(DEPLOY_JSON),
                    str(TIE_BREAK_CSV),
                    str(SELECTED_ANALYSIS_CSV),
                    str(CONFIG_JSON),
                    str(README_PATH),
                ]
            )
        ),
    }

    write_csv(SUMMARY_CSV, base_rows, SUMMARY_FIELDS)
    write_json(SUMMARY_JSON, summary_json)
    write_csv(AGG_CSV, aggregate_rows, AGG_FIELDS)
    write_json(AGG_JSON, aggregate_rows)
    write_csv(DEPLOY_CSV, deploy_rows, SUMMARY_FIELDS)
    write_json(DEPLOY_JSON, deploy_json)
    write_csv(TIE_BREAK_CSV, tie_rows, TIE_BREAK_FIELDS)
    selected_fieldnames = list(selected_analysis_rows[0].keys()) if selected_analysis_rows else ["selector_name"]
    write_csv(SELECTED_ANALYSIS_CSV, selected_analysis_rows, selected_fieldnames)
    write_csv(BIT_QUALITY_CSV, profile_rows, BIT_QUALITY_FIELDS)
    write_json(BIT_QUALITY_CORR_JSON, bit_corr)
    write_csv(BLOCK_ANALYSIS_CSV, block_analysis_rows, BLOCK_ANALYSIS_FIELDS)

    print_final_report_fix(base_rows, selected_analysis_rows, bit_corr, decision_flags, recommendation)


if __name__ == "__main__":
    main()

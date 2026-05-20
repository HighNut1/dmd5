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
from confidence_selector_utils import select_confidence_only_bits
from fixed_rankfusion_utils import (
    FIX_MODE_STABLE_FIXED_RANK,
    fixed_rankfusion_diagnostics,
    rank_mode_to_tie_mode,
    select_confidence_chaos_bits,
)
from reliability_metrics_utils import (
    arrays_from_profile,
    build_reliability_vector,
    normalize_reliability,
    tag_float,
)
from reliability_selector_utils import build_primary_reliability_configs, make_config
from selector_analysis_utils import (
    block_ratio_stats,
    block_rows,
    mean_overlap,
    overlap_mean,
    seed_ids_to_string,
    selected_index_stats,
    selected_quality_summary,
    selection_frequency,
)


ROOT = LOCAL_ROOT
CONFIG_DIR = ROOT / "configs"
CACHE_DIR = ROOT / "cache"
RESULT_DIR = ROOT / "results"

SUMMARY_CSV = RESULT_DIR / "reliability_redesign_summary.csv"
SUMMARY_JSON = RESULT_DIR / "reliability_redesign_summary.json"
AGG_CSV = RESULT_DIR / "reliability_redesign_aggregate.csv"
AGG_JSON = RESULT_DIR / "reliability_redesign_aggregate.json"
PROFILE_CSV = RESULT_DIR / "bit_reliability_profile.csv"
CORR_JSON = RESULT_DIR / "reliability_correlation.json"
CONTROL_AUDIT_CSV = RESULT_DIR / "reliability_control_audit.csv"
CONTROL_AUDIT_JSON = RESULT_DIR / "reliability_control_audit.json"
BEST_JSON = RESULT_DIR / "best_reliability_candidate.json"
README_PATH = ROOT / "README_Reliability_Redesign.md"
CONFIG_JSON = CONFIG_DIR / "reliability_redesign_config.json"
BASE_CACHE_PATH = CACHE_DIR / "reliability_redesign_base_eval_cache.pkl"
CACHE_VERSION = "reliability_redesign_v1"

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
    "CTM-CHAOTIC-RELIABILITY-REDESIGN MODE: train-only bit reliability redesign; "
    "fixed rank fusion only; no training; raw embedding and raw binary will not be modified."
)

BASE_NAME = "iter2_mix_embedding"
MAP_TYPE = "chebyshev"
ORDER = 5
BURN_IN = 100
G_BITS = 768
COMBINE_MODE = "rank_fusion"
CONFIDENCE_POWER = 2.0
SEED_PREFIX = "stability"

FULL1024_REFERENCE = 0.07816091954022988
FULL1024_TOL = 1e-12
REPRO_TOL = 5e-4
STRONG_DEPLOY = 0.0755
VERY_STRONG_DEPLOY = 0.0730
UNKNOWN_GUARDRAIL = 0.001
REVOCATION_GUARDRAIL = 0.396

CORE_WINDOW_OFFSETS = [0, 10, 20, 30]
MINIMAL_RUN = True

MAX_GENUINE_PAIRS_PER_USER = None
MAX_IMPOSTOR_PAIRS = 200000
PAIR_SAMPLE_SEED = 20260504
SHUFFLE_SEEDS = [0, 20, 50]
RANDOM_CONTROL_SEEDS = [5, 20260504]

A_BEST_GROUP = "B2_A_best_pure_chaos"
CONSTANT_FIXED_GROUP = "B3_constant_fixed_eta0p05"
CONFIDENCE_MEAN_GROUP = "B4_train_confidence_mean_reference_eta0p08"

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
    "fix_mode",
    "reliability_source",
    "reliability_mode",
    "reliability_formula",
    "normalize_method",
    "lambda_flip",
    "alpha_balance",
    "hybrid_weights",
    "random_reliability_seed",
    "shuffle_seed",
    "inverted",
    "eta",
    "combine_mode",
    "map_type",
    "order",
    "burn_in",
    "G",
    "is_baseline",
    "is_reliability_redesign",
    "is_control",
    "is_random_control",
    "is_shuffled_control",
    "is_inverted_control",
    "is_block_prior",
    "deploy_allowed",
    "diagnostic_only",
    "uses_test_global_reliability",
    "uses_bit_index_tie_break",
    "hidden_index_bias_allowed",
    "num_train_samples",
    "num_train_users",
    "num_genuine_pairs_used",
    "num_impostor_pairs_used",
    "pair_sampling_seed",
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
    "genuine_p90",
    "genuine_p95",
    "impostor_p1",
    "impostor_p5",
    "impostor_p10",
    "selected_index_mean",
    "selected_index_std",
    "selected_low_0_255_ratio",
    "selected_mid_256_767_ratio",
    "selected_high_768_1023_ratio",
    "selected_train_confidence_mean",
    "selected_test_confidence_mean",
    "selected_train_genuine_flip_mean",
    "selected_test_genuine_flip_mean",
    "selected_train_impostor_diff_mean",
    "selected_test_impostor_diff_mean",
    "selected_train_bit_variance_mean",
    "selected_test_bit_variance_mean",
    "selected_train_bit_balance_mean",
    "selected_stable_discriminative_score_mean",
    "selected_overlap_with_A_best",
    "selected_overlap_with_train_confidence_mean",
    "selected_overlap_with_best_candidate",
    "delta_stolen_vs_A_best",
    "delta_stolen_vs_train_confidence_mean",
    "delta_stolen_vs_best_random_control",
    "delta_stolen_vs_best_shuffled_control",
    "pass_full1024_unchanged",
    "pass_improves_A_best",
    "pass_improves_train_confidence_mean",
    "pass_unknown_guardrail",
    "pass_revocation_guardrail",
    "pass_strong_deploy",
    "pass_inverted_degrades",
    "pass_shuffled_not_stronger",
    "pass_random_not_stronger",
    "pass_overall",
    "status",
    "notes",
    "source_tag",
    "config_uid",
    "setting_key",
    "control_target_group",
]

AGG_FIELDS = [
    "reliability_source",
    "reliability_mode",
    "reliability_formula",
    "normalize_method",
    "lambda_flip",
    "alpha_balance",
    "hybrid_weights",
    "eta",
    "fix_mode",
    "eval_scope_group",
    "control_type",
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
    "selected_train_genuine_flip_mean",
    "selected_train_impostor_diff_mean",
    "selected_stable_discriminative_score_mean",
    "selected_test_genuine_flip_mean",
    "selected_test_impostor_diff_mean",
    "pass_improves_A_best_rate",
    "pass_improves_train_confidence_mean_rate",
    "pass_strong_deploy_rate",
    "pass_overall_rate",
]

CONTROL_AUDIT_FIELDS = [
    "candidate_group_name",
    "candidate_source",
    "candidate_core_mean",
    "candidate_large30",
    "control_type",
    "control_group_name",
    "control_core_mean",
    "control_large30",
    "delta_control_minus_candidate",
    "pass",
]


def import_b_core() -> Any:
    spec = importlib.util.spec_from_file_location("_ctm_chaotic_b_core_readonly_reliability_redesign", B_CORE_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import B core from {B_CORE_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[str(spec.name)] = module
    spec.loader.exec_module(module)
    return module


B = import_b_core()

_INDEX_CACHE: dict[tuple[Any, ...], np.ndarray] = {}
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


def random_reliability(dim: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(int(seed))
    values = rng.random(int(dim), dtype=np.float32)
    return normalize_reliability(values, method="rank_percentile").astype(np.float32, copy=False)


def shuffled_reliability(base: np.ndarray, seed: int) -> np.ndarray:
    arr = np.asarray(base, dtype=np.float32)
    rng = np.random.default_rng(int(seed))
    return arr[rng.permutation(arr.size)].astype(np.float32, copy=False)


def constant_reliability(dim: int) -> np.ndarray:
    return np.ones(int(dim), dtype=np.float32)


def inverted_reliability(base: np.ndarray) -> np.ndarray:
    arr = np.asarray(base, dtype=np.float32)
    return (1.0 - normalize_reliability(arr, method="rank_percentile")).astype(np.float32, copy=False)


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


def make_setting(eval_scope: str, scope_label: str, eval_scope_group: str, seed_ids: list[int]) -> dict[str, Any]:
    return {
        "eval_scope": str(eval_scope),
        "scope_label": str(scope_label),
        "eval_scope_group": str(eval_scope_group),
        "seed_prefix": SEED_PREFIX,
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


def config_signature(config: dict[str, Any]) -> tuple[Any, ...]:
    params = tuple(sorted((str(key), value) for key, value in dict(config.get("params", {})).items()))
    return (
        str(config["group_name"]),
        str(config["selector_type"]),
        str(config.get("fix_mode") or ""),
        str(config.get("reliability_source") or ""),
        str(config.get("reliability_mode") or ""),
        str(config.get("reliability_formula") or ""),
        str(config.get("normalize_method") or ""),
        None if config.get("lambda_flip") is None else float(config["lambda_flip"]),
        None if config.get("alpha_balance") is None else float(config["alpha_balance"]),
        str(config.get("hybrid_weights") or ""),
        None if config.get("random_reliability_seed") is None else int(config["random_reliability_seed"]),
        None if config.get("shuffle_seed") is None else int(config["shuffle_seed"]),
        bool(config.get("inverted")),
        None if config.get("eta") is None else float(config["eta"]),
        str(config.get("combine_mode") or ""),
        str(config.get("map_type") or ""),
        params,
    )


def get_selected_indices_local(
    config: dict[str, Any],
    user_id: str,
    version_id: str,
    ctm_key: str,
    dim: int,
) -> np.ndarray:
    key = (
        config_signature(config),
        str(user_id),
        str(version_id),
        str(ctm_key),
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
        selected = B.get_chaos_permutation(user_id, f"{ctm_key}::{version_id}", dim, MAP_TYPE, {"order": ORDER, "burn_in": BURN_IN})[:G]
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
            fix_mode=str(config.get("fix_mode") or FIX_MODE_STABLE_FIXED_RANK),
            seed_prefix=SEED_PREFIX,
        )
    else:
        raise ValueError(f"unknown selector_type: {selector_type}")
    _INDEX_CACHE[key] = np.asarray(selected, dtype=np.int64)
    return _INDEX_CACHE[key]


def evaluate_seed_local(source: Any, config: dict[str, Any], seed_index: int, source_tag: str) -> dict[str, float]:
    cache_key = ("eval", source_tag, config_signature(config), int(seed_index))
    if cache_key in _EVAL_CACHE:
        return _EVAL_CACHE[cache_key]

    key = B.ctm_master_key(seed_index, SEED_PREFIX)
    unknown_key = B.ctm_master_key(seed_index, SEED_PREFIX, unknown=True)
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

        selected = get_selected_indices_local(config, target_user, B.VERSION_ID, key, source.dim)
        enroll_bits = source.binary[enroll_index, selected]
        enroll_conf = source.powered_confidence[enroll_index, selected]

        if tail.size:
            tail_bits = source.binary[tail][:, selected]
            tail_conf = source.powered_confidence[tail][:, selected]
            weighted_genuine_dist = B.weighted_distances(enroll_bits, enroll_conf, tail_bits, tail_conf)
            unweighted_genuine.append(B.unweighted_distances(enroll_bits, tail_bits))
            weighted_genuine.append(weighted_genuine_dist)

            rev_selected = get_selected_indices_local(config, target_user, B.REVOCATION_VERSION_ID, key, source.dim)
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
            weighted_attack_dist = B.weighted_distances(enroll_bits, enroll_conf, attack_bits, attack_conf)
            unweighted_impostor.append(B.unweighted_distances(enroll_bits, attack_bits))
            weighted_impostor.append(weighted_attack_dist)

            unknown_selected = get_selected_indices_local(config, target_user, f"{B.VERSION_ID}::unknown", unknown_key, source.dim)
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
        "genuine_p90": float(np.quantile(wg, 0.90)),
        "genuine_p95": float(np.quantile(wg, 0.95)),
        "impostor_p1": float(np.quantile(wi, 0.01)),
        "impostor_p5": float(np.quantile(wi, 0.05)),
        "impostor_p10": float(np.quantile(wi, 0.10)),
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
    for seed_index in setting["ctm_seed_ids"]:
        key = B.ctm_master_key(int(seed_index), SEED_PREFIX)
        for user_id in source.users:
            selected = get_selected_indices_local(config, user_id, B.VERSION_ID, key, source.dim)
            selected_lists.append(selected)
    counts, frequencies = selection_frequency(selected_lists, dim=source.dim)
    stats = selected_index_stats(selected_lists, dim=source.dim)
    stats.update(selected_quality_summary(profile_rows, counts))
    return {
        "selected_lists": selected_lists,
        "counts": counts,
        "frequencies": frequencies,
        "stats": stats,
    }


def evaluate_config_setting(
    source: Any,
    source_tag: str,
    full_metrics: dict[str, float],
    config: dict[str, Any],
    setting: dict[str, Any],
    profile_rows: list[dict[str, Any]],
    pair_audit: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    seed_rows = [evaluate_seed_local(source, config, int(seed_index), source_tag) for seed_index in setting["ctm_seed_ids"]]
    aggregate = B.aggregate_seed_rows(seed_rows)
    bundle = collect_selection_bundle(source, config, setting, profile_rows)
    if config["selector_type"] == "confidence_chaos":
        diagnostics = fixed_rankfusion_diagnostics(np.asarray(config["reliability_array"], dtype=np.float32), fix_mode=FIX_MODE_STABLE_FIXED_RANK)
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
        "seed_prefix": SEED_PREFIX,
        "ctm_seed_offset": int(setting["ctm_seed_offset"]),
        "num_ctm_seeds": int(len(setting["ctm_seed_ids"])),
        "ctm_seed_ids": seed_ids_to_string([int(item) for item in setting["ctm_seed_ids"]]),
        "base_embedding_name": BASE_NAME,
        "selector_type": str(config["selector_type"]),
        "fix_mode": str(config.get("fix_mode") or ""),
        "reliability_source": str(config.get("reliability_source") or ""),
        "reliability_mode": str(config.get("reliability_mode") or ""),
        "reliability_formula": str(config.get("reliability_formula") or ""),
        "normalize_method": str(config.get("normalize_method") or ""),
        "lambda_flip": config.get("lambda_flip"),
        "alpha_balance": config.get("alpha_balance"),
        "hybrid_weights": str(config.get("hybrid_weights") or ""),
        "random_reliability_seed": config.get("random_reliability_seed"),
        "shuffle_seed": config.get("shuffle_seed"),
        "inverted": bool(config.get("inverted")),
        "eta": config.get("eta"),
        "combine_mode": str(config.get("combine_mode") or ""),
        "map_type": str(config.get("map_type") or ""),
        "order": config.get("params", {}).get("order"),
        "burn_in": config.get("params", {}).get("burn_in"),
        "G": int(config.get("G", G_BITS)),
        "is_baseline": bool(config.get("is_baseline")),
        "is_reliability_redesign": bool(config.get("is_reliability_redesign")),
        "is_control": bool(config.get("is_control")),
        "is_random_control": bool(config.get("is_random_control")),
        "is_shuffled_control": bool(config.get("is_shuffled_control")),
        "is_inverted_control": bool(config.get("is_inverted_control")),
        "is_block_prior": bool(config.get("is_block_prior")),
        "deploy_allowed": bool(config.get("deploy_allowed")),
        "diagnostic_only": bool(config.get("diagnostic_only")),
        "uses_test_global_reliability": False,
        "uses_bit_index_tie_break": bool(diagnostics["uses_bit_index_tie_break"]),
        "hidden_index_bias_allowed": bool(diagnostics["hidden_index_bias_allowed"]),
        "num_train_samples": int(pair_audit["num_train_samples"]),
        "num_train_users": int(pair_audit["num_train_users"]),
        "num_genuine_pairs_used": int(pair_audit["num_genuine_pairs_used"]),
        "num_impostor_pairs_used": int(pair_audit["num_impostor_pairs_used"]),
        "pair_sampling_seed": int(pair_audit["pair_sampling_seed"]),
        "pass_full1024_unchanged": bool(abs(float(full_metrics["full1024_eer"]) - FULL1024_REFERENCE) <= FULL1024_TOL),
        "pass_improves_A_best": False,
        "pass_improves_train_confidence_mean": False,
        "pass_unknown_guardrail": False,
        "pass_revocation_guardrail": False,
        "pass_strong_deploy": False,
        "pass_inverted_degrades": False,
        "pass_shuffled_not_stronger": False,
        "pass_random_not_stronger": False,
        "pass_overall": False,
        "status": "ok",
        "notes": str(config.get("notes") or ""),
        "source_tag": str(source_tag),
        "control_target_group": str(config.get("control_target_group") or ""),
    }
    for key, value in full_metrics.items():
        if key in SUMMARY_FIELDS:
            row[key] = value
    row.update({key: aggregate[key] for key in aggregate if key in SUMMARY_FIELDS})
    row.update(bundle["stats"])
    row["config_uid"] = f"{source_tag}::{row['group_name']}::{row['scope_label']}"
    row["setting_key"] = f"{row['eval_scope_group']}::{row['scope_label']}"
    return row, bundle


def evaluate_suite(
    source: Any,
    source_tag: str,
    configs: list[dict[str, Any]],
    settings: list[dict[str, Any]],
    profile_rows: list[dict[str, Any]],
    pair_audit: dict[str, Any],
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
            row, bundle = evaluate_config_setting(source, source_tag, full_metrics, config, setting, profile_rows, pair_audit)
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


def group_summary(rows: list[dict[str, Any]], group_name: str) -> dict[str, Any]:
    return summarize_config(config_rows(rows, "base", group_name))


def ensure_full1024_fields(rows: list[dict[str, Any]], source: Any) -> None:
    full_metrics = B.compute_full1024_metrics(source)
    for row in rows:
        for key, value in full_metrics.items():
            if key in SUMMARY_FIELDS and key not in row:
                row[key] = value


def build_baseline_reproduction(rows: list[dict[str, Any]]) -> dict[str, Any]:
    references = {
        "B0_random_baseline": 0.079351,
        "B1_PRNG_control": 0.078937,
        "B2_A_best_pure_chaos": 0.077533,
        "B3_constant_fixed_eta0p05": 0.077533,
        "B4_train_confidence_mean_reference_eta0p08": 0.075850,
    }
    large30_refs = {
        "B2_A_best_pure_chaos": 0.077367,
        "B3_constant_fixed_eta0p05": 0.077367,
        "B4_train_confidence_mean_reference_eta0p08": 0.075939,
    }
    payload: dict[str, Any] = {"full1024_reference": FULL1024_REFERENCE}
    for group_name, target in references.items():
        summary = group_summary(rows, group_name)
        actual = summary["core_mean_stolen"]
        payload[group_name] = {
            "core_mean_actual": actual,
            "core_mean_target": target,
            "core_mean_delta": None if actual is None else float(actual - target),
            "core_mean_reproduced": bool(actual is not None and abs(float(actual) - float(target)) <= REPRO_TOL),
        }
        if group_name in large30_refs:
            target_large = large30_refs[group_name]
            actual_large = summary["large_30_stolen"]
            payload[group_name]["large_30_actual"] = actual_large
            payload[group_name]["large_30_target"] = target_large
            payload[group_name]["large_30_delta"] = None if actual_large is None else float(actual_large - target_large)
            payload[group_name]["large_30_reproduced"] = bool(
                actual_large is not None and abs(float(actual_large) - float(target_large)) <= REPRO_TOL
            )
    payload["baseline_reproduced"] = bool(
        abs(float(config_rows(rows, "base", "B0_random_baseline")[0]["full1024_eer"]) - FULL1024_REFERENCE) <= FULL1024_TOL
        and all(payload[group]["core_mean_reproduced"] for group in references)
        and all(payload[group].get("large_30_reproduced", True) for group in references)
    )
    return payload


def collect_file_list() -> list[str]:
    paths: list[str] = []
    for item in sorted(ROOT.rglob("*")):
        if item.is_dir() or "__pycache__" in item.parts:
            continue
        paths.append(str(item))
    return paths


def build_primary_configs(train_arrays: dict[str, np.ndarray], dim: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    configs: list[dict[str, Any]] = [
        make_config("B0_random_baseline", "baseline", "random", "random baseline.", is_baseline=True),
        make_config("B1_PRNG_control", "baseline", "prng_control", "PRNG control.", is_baseline=True),
        make_config(
            "B2_A_best_pure_chaos",
            "baseline",
            "chaos",
            "A-best pure chaos.",
            map_type=MAP_TYPE,
            combine_mode="",
            order=ORDER,
            burn_in=BURN_IN,
            G=G_BITS,
            is_baseline=True,
        ),
        make_config(
            "B3_constant_fixed_eta0p05",
            "baseline",
            "confidence_chaos",
            "constant reliability under stable fixed rank; should return A-best.",
            reliability_source="constant_reliability",
            reliability_mode="constant_reliability",
            reliability_formula="constant ones",
            reliability_array=constant_reliability(dim),
            eta=0.05,
            map_type=MAP_TYPE,
            combine_mode=COMBINE_MODE,
            order=ORDER,
            burn_in=BURN_IN,
            G=G_BITS,
            is_baseline=True,
            deploy_allowed=False,
            diagnostic_only=False,
        ),
    ]

    confidence_mean_array = build_reliability_vector(
        train_arrays,
        reliability_source="R0_confidence_mean",
        normalize_method="rank_percentile",
    )
    configs.append(
        make_config(
            CONFIDENCE_MEAN_GROUP,
            "baseline",
            "confidence_chaos",
            "train-only confidence_mean fixed reference.",
            reliability_source="R0_confidence_mean",
            reliability_mode="confidence_mean",
            reliability_formula="train_confidence_mean",
            normalize_method="rank_percentile",
            reliability_array=confidence_mean_array,
            eta=0.08,
            map_type=MAP_TYPE,
            combine_mode=COMBINE_MODE,
            order=ORDER,
            burn_in=BURN_IN,
            G=G_BITS,
            is_baseline=True,
            deploy_allowed=True,
            diagnostic_only=False,
        )
    )

    candidate_configs = build_primary_reliability_configs(
        train_arrays,
        map_type=MAP_TYPE,
        combine_mode=COMBINE_MODE,
        order=ORDER,
        burn_in=BURN_IN,
        G=G_BITS,
    )
    configs.extend(candidate_configs)
    score_map = {config["group_name"]: np.asarray(config["reliability_array"], dtype=np.float32) for config in configs if config.get("reliability_array") is not None}
    return configs, score_map


def find_best_group(rows: list[dict[str, Any]], predicate: Any) -> tuple[str, dict[str, Any]]:
    candidates: list[tuple[str, dict[str, Any]]] = []
    for row in rows:
        if row["source_tag"] != "base" or row["eval_scope_group"] != "core_window":
            continue
        if not predicate(row["group_name"]):
            continue
        summary = group_summary(rows, row["group_name"])
        if any(name == row["group_name"] for name, _ in candidates):
            continue
        candidates.append((row["group_name"], summary))
    candidates.sort(key=lambda item: (float(item[1]["core_mean_stolen"]), float(item[1]["large_30_stolen"] or 99.0)))
    return candidates[0]


def summary_passes_guardrails(summary: dict[str, Any]) -> bool:
    return bool(
        summary["unknown_key_eer"] is not None
        and summary["revocation_unlinkability"] is not None
        and float(summary["unknown_key_eer"]) <= UNKNOWN_GUARDRAIL
        and float(summary["revocation_unlinkability"]) >= REVOCATION_GUARDRAIL
    )


def find_best_group_guarded(rows: list[dict[str, Any]], predicate: Any) -> tuple[str, dict[str, Any]]:
    candidates: list[tuple[str, dict[str, Any]]] = []
    for row in rows:
        if row["source_tag"] != "base" or row["eval_scope_group"] != "core_window":
            continue
        if not predicate(row["group_name"]):
            continue
        summary = group_summary(rows, row["group_name"])
        if not summary_passes_guardrails(summary):
            continue
        if any(name == row["group_name"] for name, _ in candidates):
            continue
        candidates.append((row["group_name"], summary))
    if not candidates:
        return find_best_group(rows, predicate)
    candidates.sort(key=lambda item: (float(item[1]["core_mean_stolen"]), float(item[1]["large_30_stolen"] or 99.0)))
    return candidates[0]


def build_control_configs(
    primary_configs: list[dict[str, Any]],
    *,
    best_candidate_group: str,
    best_r4_group: str,
    best_r8_group: str,
    best_r9_group: str,
    dim: int,
) -> list[dict[str, Any]]:
    config_map = {config["group_name"]: config for config in primary_configs}
    targets = [CONFIDENCE_MEAN_GROUP, best_candidate_group, best_r4_group, best_r8_group, best_r9_group]
    targets = list(dict.fromkeys(targets))
    controls: list[dict[str, Any]] = []

    for group_name in targets:
        base = config_map[group_name]
        base_array = np.asarray(base["reliability_array"], dtype=np.float32)
        eta_tag = tag_float(float(base["eta"]))
        controls.append(
            make_config(
                f"{group_name}_inverted",
                "inverted_control",
                "confidence_chaos",
                f"inverted control for {group_name}.",
                reliability_source=str(base["reliability_source"]),
                reliability_mode=f"{base['reliability_mode']}_inverted",
                reliability_formula=f"inverted({base['reliability_formula']})",
                normalize_method=str(base["normalize_method"]),
                lambda_flip=base.get("lambda_flip"),
                alpha_balance=base.get("alpha_balance"),
                hybrid_weights=base.get("hybrid_weights_tuple"),
                reliability_array=inverted_reliability(base_array),
                eta=float(base["eta"]),
                map_type=MAP_TYPE,
                combine_mode=COMBINE_MODE,
                order=ORDER,
                burn_in=BURN_IN,
                G=G_BITS,
                is_control=True,
                is_inverted_control=True,
                deploy_allowed=False,
                diagnostic_only=False,
            )
        )
        controls[-1]["control_target_group"] = group_name

        for shuffle_seed in SHUFFLE_SEEDS:
            controls.append(
                make_config(
                    f"{group_name}_shuffled_seed{shuffle_seed}_eta{eta_tag}",
                    "shuffled_control",
                    "confidence_chaos",
                    f"shuffled control for {group_name} with seed={shuffle_seed}.",
                    reliability_source=str(base["reliability_source"]),
                    reliability_mode=f"{base['reliability_mode']}_shuffled",
                    reliability_formula=f"shuffle({base['reliability_formula']})",
                    normalize_method=str(base["normalize_method"]),
                    lambda_flip=base.get("lambda_flip"),
                    alpha_balance=base.get("alpha_balance"),
                    hybrid_weights=base.get("hybrid_weights_tuple"),
                    reliability_array=shuffled_reliability(base_array, shuffle_seed),
                    shuffle_seed=shuffle_seed,
                    eta=float(base["eta"]),
                    map_type=MAP_TYPE,
                    combine_mode=COMBINE_MODE,
                    order=ORDER,
                    burn_in=BURN_IN,
                    G=G_BITS,
                    is_control=True,
                    is_shuffled_control=True,
                    deploy_allowed=False,
                    diagnostic_only=False,
                )
            )
            controls[-1]["control_target_group"] = group_name

    for random_seed in RANDOM_CONTROL_SEEDS:
        controls.append(
            make_config(
                f"B8_random_control_seed{random_seed}_eta0p05",
                "random_control",
                "confidence_chaos",
                f"random reliability control seed={random_seed}.",
                reliability_source="random_reliability",
                reliability_mode="random_reliability",
                reliability_formula="rng.uniform(0,1)",
                reliability_array=random_reliability(dim, random_seed),
                random_reliability_seed=random_seed,
                eta=0.05,
                map_type=MAP_TYPE,
                combine_mode=COMBINE_MODE,
                order=ORDER,
                burn_in=BURN_IN,
                G=G_BITS,
                is_control=True,
                is_random_control=True,
                deploy_allowed=False,
                diagnostic_only=False,
            )
        )
    return controls


def build_profile_with_scores(profile_rows: list[dict[str, Any]], score_map: dict[str, np.ndarray]) -> list[dict[str, Any]]:
    output = [dict(row) for row in profile_rows]
    for group_name, score in score_map.items():
        values = np.asarray(score, dtype=np.float64)
        for bit_index, row in enumerate(output):
            row[f"score__{group_name}"] = float(values[bit_index])
    return output


def build_reliability_correlations(profile_rows: list[dict[str, Any]], score_map: dict[str, np.ndarray]) -> dict[str, Any]:
    arrays = arrays_from_profile(profile_rows)
    output: dict[str, Any] = {
        "bit_index_correlations": bit_index_correlations(profile_rows),
        "score_correlations": {},
    }
    for group_name, score in score_map.items():
        vec = np.asarray(score, dtype=np.float64)
        output["score_correlations"][group_name] = {
            "corr(score, train_genuine_flip_rate)": float(np.corrcoef(vec, arrays["train_genuine_flip_rate"])[0, 1]),
            "corr(score, train_impostor_diff_rate)": float(np.corrcoef(vec, arrays["train_impostor_diff_rate"])[0, 1]),
            "corr(score, train_confidence_mean)": float(np.corrcoef(vec, arrays["train_confidence_mean"])[0, 1]),
            "corr(score, train_bit_balance_score)": float(np.corrcoef(vec, arrays["train_bit_balance_score"])[0, 1]),
            "corr(score, test_genuine_flip_rate)": float(np.corrcoef(vec, arrays["test_genuine_flip_rate"])[0, 1]),
            "corr(score, test_impostor_diff_rate)": float(np.corrcoef(vec, arrays["test_impostor_diff_rate"])[0, 1]),
        }
    return output


def attach_reference_metrics(
    rows: list[dict[str, Any]],
    bundles: dict[str, dict[str, Any]],
    *,
    best_candidate_group: str,
    best_random_group: str | None,
    best_shuffled_group: str | None,
) -> None:
    lookup = rows_by_key(rows)
    for row in rows:
        references = {
            "selected_overlap_with_A_best": A_BEST_GROUP,
            "selected_overlap_with_train_confidence_mean": CONFIDENCE_MEAN_GROUP,
            "selected_overlap_with_best_candidate": best_candidate_group,
        }
        for field, group_name in references.items():
            ref_row = lookup.get((row["source_tag"], group_name, row["setting_key"]))
            if ref_row is None:
                continue
            row[field] = overlap_mean(
                bundles[row["config_uid"]]["selected_lists"],
                bundles[ref_row["config_uid"]]["selected_lists"],
                G_BITS,
            )

        delta_refs = {
            "delta_stolen_vs_A_best": A_BEST_GROUP,
            "delta_stolen_vs_train_confidence_mean": CONFIDENCE_MEAN_GROUP,
            "delta_stolen_vs_best_candidate": best_candidate_group,
        }
        for field, group_name in delta_refs.items():
            ref_row = lookup.get((row["source_tag"], group_name, row["setting_key"]))
            if ref_row is None:
                continue
            row[field] = float(row["stolen_key_eer"] - ref_row["stolen_key_eer"])

        if best_random_group is not None:
            ref_row = lookup.get((row["source_tag"], best_random_group, row["setting_key"]))
            if ref_row is not None:
                row["delta_stolen_vs_best_random_control"] = float(row["stolen_key_eer"] - ref_row["stolen_key_eer"])
        if best_shuffled_group is not None:
            ref_row = lookup.get((row["source_tag"], best_shuffled_group, row["setting_key"]))
            if ref_row is not None:
                row["delta_stolen_vs_best_shuffled_control"] = float(row["stolen_key_eer"] - ref_row["stolen_key_eer"])


def apply_pass_flags(rows: list[dict[str, Any]], *, best_candidate_group: str) -> None:
    lookup = rows_by_key(rows)
    for row in rows:
        a_best_row = lookup.get((row["source_tag"], A_BEST_GROUP, row["setting_key"]))
        ref_row = lookup.get((row["source_tag"], CONFIDENCE_MEAN_GROUP, row["setting_key"]))
        large30_row = lookup.get((row["source_tag"], row["group_name"], "large_30::large_30"))
        target_row = None
        if row["control_target_group"]:
            target_row = lookup.get((row["source_tag"], row["control_target_group"], row["setting_key"]))

        row["pass_unknown_guardrail"] = bool(float(row["unknown_key_eer"]) <= UNKNOWN_GUARDRAIL)
        row["pass_revocation_guardrail"] = bool(float(row["revocation_unlinkability"]) >= REVOCATION_GUARDRAIL)

        if a_best_row is not None:
            row["pass_improves_A_best"] = bool(float(row["stolen_key_eer"]) < float(a_best_row["stolen_key_eer"]))
        if ref_row is not None:
            row["pass_improves_train_confidence_mean"] = bool(float(row["stolen_key_eer"]) < float(ref_row["stolen_key_eer"]))

        large30_eer = float(large30_row["stolen_key_eer"]) if large30_row is not None else float(row["stolen_key_eer"])
        row["pass_strong_deploy"] = bool(
            row["deploy_allowed"]
            and float(row["stolen_key_eer"]) <= STRONG_DEPLOY
            and large30_eer <= STRONG_DEPLOY
            and row["pass_unknown_guardrail"]
            and row["pass_revocation_guardrail"]
            and row["pass_full1024_unchanged"]
        )

        if row["is_inverted_control"] and target_row is not None:
            row["pass_inverted_degrades"] = bool(float(row["stolen_key_eer"]) >= float(target_row["stolen_key_eer"]) + 0.002)
        if row["is_shuffled_control"] and target_row is not None:
            row["pass_shuffled_not_stronger"] = bool(float(row["stolen_key_eer"]) >= float(target_row["stolen_key_eer"]) - 1e-12)
        if row["is_random_control"]:
            best_candidate_row = lookup.get((row["source_tag"], best_candidate_group, row["setting_key"]))
            if best_candidate_row is not None:
                row["pass_random_not_stronger"] = bool(
                    float(row["stolen_key_eer"]) >= float(best_candidate_row["stolen_key_eer"]) - 1e-12
                )

        if row["deploy_allowed"]:
            row["pass_overall"] = bool(
                row["pass_full1024_unchanged"]
                and row["pass_improves_A_best"]
                and row["pass_unknown_guardrail"]
                and row["pass_revocation_guardrail"]
            )
        elif row["is_inverted_control"]:
            row["pass_overall"] = bool(row["pass_full1024_unchanged"] and row["pass_inverted_degrades"])
        elif row["is_shuffled_control"]:
            row["pass_overall"] = bool(row["pass_full1024_unchanged"] and row["pass_shuffled_not_stronger"])
        elif row["is_random_control"]:
            row["pass_overall"] = bool(row["pass_full1024_unchanged"] and row["pass_random_not_stronger"])
        else:
            row["pass_overall"] = bool(row["pass_full1024_unchanged"])


def build_aggregate_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for row in rows:
        key = (
            row["reliability_source"],
            row["reliability_mode"],
            row["reliability_formula"],
            row["normalize_method"],
            row["lambda_flip"],
            row["alpha_balance"],
            row["hybrid_weights"],
            row["eta"],
            row["fix_mode"],
            row["eval_scope_group"],
            "random" if row["is_random_control"] else "shuffled" if row["is_shuffled_control"] else "inverted" if row["is_inverted_control"] else "none",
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
                "reliability_source": key[0],
                "reliability_mode": key[1],
                "reliability_formula": key[2],
                "normalize_method": key[3],
                "lambda_flip": key[4],
                "alpha_balance": key[5],
                "hybrid_weights": key[6],
                "eta": key[7],
                "fix_mode": key[8],
                "eval_scope_group": key[9],
                "control_type": key[10],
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
                "selected_train_genuine_flip_mean": safe_mean([float(row["selected_train_genuine_flip_mean"]) for row in subset]),
                "selected_train_impostor_diff_mean": safe_mean([float(row["selected_train_impostor_diff_mean"]) for row in subset]),
                "selected_stable_discriminative_score_mean": safe_mean([float(row["selected_stable_discriminative_score_mean"]) for row in subset]),
                "selected_test_genuine_flip_mean": safe_mean([float(row["selected_test_genuine_flip_mean"]) for row in subset]),
                "selected_test_impostor_diff_mean": safe_mean([float(row["selected_test_impostor_diff_mean"]) for row in subset]),
                "pass_improves_A_best_rate": safe_mean([float(bool(row["pass_improves_A_best"])) for row in subset]),
                "pass_improves_train_confidence_mean_rate": safe_mean([float(bool(row["pass_improves_train_confidence_mean"])) for row in subset]),
                "pass_strong_deploy_rate": safe_mean([float(bool(row["pass_strong_deploy"])) for row in subset]),
                "pass_overall_rate": safe_mean([float(bool(row["pass_overall"])) for row in subset]),
            }
        )
    return output


def build_control_audit_rows(
    rows: list[dict[str, Any]],
    *,
    best_r4_group: str,
    best_r8_group: str,
    best_r9_group: str,
    best_candidate_group: str,
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    targets = [CONFIDENCE_MEAN_GROUP, best_r4_group, best_r8_group, best_r9_group, best_candidate_group]
    targets = list(dict.fromkeys(targets))

    for target in targets:
        base_summary = group_summary(rows, target)
        base_core = base_summary["core_mean_stolen"]
        base_large = base_summary["large_30_stolen"]

        inv_group = f"{target}_inverted"
        if config_rows(rows, "base", inv_group):
            inv = group_summary(rows, inv_group)
            output.append(
                {
                    "candidate_group_name": target,
                    "candidate_source": target,
                    "candidate_core_mean": base_core,
                    "candidate_large30": base_large,
                    "control_type": "inverted",
                    "control_group_name": inv_group,
                    "control_core_mean": inv["core_mean_stolen"],
                    "control_large30": inv["large_30_stolen"],
                    "delta_control_minus_candidate": float(inv["core_mean_stolen"] - base_core),
                    "pass": bool(inv["core_mean_stolen"] >= base_core + 0.002),
                }
            )

        shuffled_groups = [f"{target}_shuffled_seed{seed}_eta{tag_float(group_summary(rows, target)['large30_row']['eta'])}" for seed in SHUFFLE_SEEDS]
        shuffled_values = [group_summary(rows, group)["core_mean_stolen"] for group in shuffled_groups if config_rows(rows, "base", group)]
        if shuffled_values:
            output.append(
                {
                    "candidate_group_name": target,
                    "candidate_source": target,
                    "candidate_core_mean": base_core,
                    "candidate_large30": base_large,
                    "control_type": "shuffled_mean",
                    "control_group_name": ",".join(group for group in shuffled_groups if config_rows(rows, "base", group)),
                    "control_core_mean": float(np.mean(np.asarray(shuffled_values, dtype=np.float64))),
                    "control_large30": math.nan,
                    "delta_control_minus_candidate": float(np.mean(np.asarray(shuffled_values, dtype=np.float64)) - base_core),
                    "pass": bool(np.mean(np.asarray(shuffled_values, dtype=np.float64)) >= base_core - 1e-12),
                }
            )
    return output


def build_best_candidate_json(rows: list[dict[str, Any]], group_name: str) -> dict[str, Any]:
    summary = group_summary(rows, group_name)
    return {
        "group_name": group_name,
        "core_mean_stolen": summary["core_mean_stolen"],
        "core_std_stolen": summary["core_std_stolen"],
        "large_30_stolen": summary["large_30_stolen"],
        "large_50_stolen": summary["large_50_stolen"],
        "unknown_key_eer": summary["unknown_key_eer"],
        "revocation_unlinkability": summary["revocation_unlinkability"],
        "full1024_eer": summary["full1024_eer"],
    }


def build_key_findings(
    rows: list[dict[str, Any]],
    *,
    baseline: dict[str, Any],
    best_r4_group: str,
    best_r8_group: str,
    best_r9_group: str,
    best_candidate_group: str,
    best_random_group: str,
    best_shuffled_group: str,
) -> tuple[dict[str, Any], dict[str, bool], dict[str, Any]]:
    a_best = group_summary(rows, A_BEST_GROUP)
    constant_fixed = group_summary(rows, CONSTANT_FIXED_GROUP)
    confidence_ref = group_summary(rows, CONFIDENCE_MEAN_GROUP)
    best_r4 = group_summary(rows, best_r4_group)
    best_r8 = group_summary(rows, best_r8_group)
    best_r9 = group_summary(rows, best_r9_group)
    best_candidate = group_summary(rows, best_candidate_group)
    best_random = group_summary(rows, best_random_group)
    best_shuffled = group_summary(rows, best_shuffled_group)

    best_candidate_large30 = best_candidate["large_30_stolen"]
    semantics_supported = bool(
        best_candidate["core_mean_stolen"] < best_shuffled["core_mean_stolen"]
        and best_candidate["core_mean_stolen"] < best_random["core_mean_stolen"]
    )

    inverted_group = f"{best_candidate_group}_inverted"
    inverted_summary = group_summary(rows, inverted_group)
    inverted_degrades = bool(inverted_summary["core_mean_stolen"] >= best_candidate["core_mean_stolen"] + 0.002)

    best_detail = group_summary(rows, best_candidate_group)["large30_row"]
    a_best_detail = group_summary(rows, A_BEST_GROUP)["large30_row"]
    conf_detail = group_summary(rows, CONFIDENCE_MEAN_GROUP)["large30_row"]

    best_candidate_improves_conf = bool(best_candidate["core_mean_stolen"] < confidence_ref["core_mean_stolen"])
    best_candidate_strong = bool(
        best_candidate["core_mean_stolen"] <= STRONG_DEPLOY
        and float(best_candidate_large30) <= STRONG_DEPLOY
        and float(best_candidate["unknown_key_eer"]) <= UNKNOWN_GUARDRAIL
        and float(best_candidate["revocation_unlinkability"]) >= REVOCATION_GUARDRAIL
    )
    best_candidate_close_to_073 = bool(
        best_candidate["core_mean_stolen"] <= VERY_STRONG_DEPLOY
        and float(best_candidate_large30) <= VERY_STRONG_DEPLOY
        and float(best_candidate["unknown_key_eer"]) <= UNKNOWN_GUARDRAIL
        and float(best_candidate["revocation_unlinkability"]) >= REVOCATION_GUARDRAIL
    )

    random_problematic = bool(best_random["core_mean_stolen"] < best_candidate["core_mean_stolen"] - 1e-12)
    shuffled_problematic = bool(best_shuffled["core_mean_stolen"] < best_candidate["core_mean_stolen"] - 1e-12)

    if best_candidate_strong and semantics_supported and inverted_degrades and not random_problematic and not shuffled_problematic:
        recommendation = {
            "primary": "Deploy-Refine",
            "secondary": "Structural-Prior later",
            "reason": "a train-only reliability candidate beat both A-best and confidence_mean while keeping guardrails.",
        }
    elif semantics_supported and best_candidate_improves_conf:
        recommendation = {
            "primary": "Structural-Prior",
            "secondary": "RawBinary-TailImprove later",
            "reason": "the redesigned reliability has signal, but margins and controls are not clean enough for direct deploy refine.",
        }
    else:
        recommendation = {
            "primary": "RawBinary-TailImprove",
            "secondary": "Structural-Prior",
            "reason": "reliability redesign is still not cleanly stronger than controls, so selector-side redesign alone is not enough.",
        }

    decision_flags = {
        "baseline_reproduced": bool(baseline["baseline_reproduced"]),
        "constant_fixed_returns_to_A_best": bool(abs(constant_fixed["core_mean_stolen"] - a_best["core_mean_stolen"]) <= REPRO_TOL),
        "train_confidence_mean_reproduced": bool(abs(confidence_ref["core_mean_stolen"] - 0.075850) <= REPRO_TOL),
        "best_candidate_improves_A_best": bool(best_candidate["core_mean_stolen"] < a_best["core_mean_stolen"]),
        "best_candidate_improves_confidence_mean": best_candidate_improves_conf,
        "best_candidate_strong_deploy": best_candidate_strong,
        "best_candidate_close_to_073": best_candidate_close_to_073,
        "unknown_guardrail_passed": bool(best_candidate["unknown_key_eer"] <= UNKNOWN_GUARDRAIL),
        "revocation_guardrail_passed": bool(best_candidate["revocation_unlinkability"] >= REVOCATION_GUARDRAIL),
        "reliability_semantics_supported": semantics_supported,
        "random_controls_problematic": random_problematic,
        "shuffled_controls_problematic": shuffled_problematic,
        "inverted_degrades": inverted_degrades,
        "recommend_deploy_refine": recommendation["primary"] == "Deploy-Refine",
        "recommend_structural_prior": recommendation["primary"] == "Structural-Prior",
        "recommend_raw_binary_tail_improve": recommendation["primary"] == "RawBinary-TailImprove",
        "final_deploy_candidate_available": bool(best_candidate["core_mean_stolen"] < a_best["core_mean_stolen"]),
    }

    key_findings = {
        "q1_baseline_reproduced": baseline["baseline_reproduced"],
        "q2_constant_fixed_returns_to_A_best": {
            "constant_core": constant_fixed["core_mean_stolen"],
            "a_best_core": a_best["core_mean_stolen"],
            "constant_large30": constant_fixed["large_30_stolen"],
            "a_best_large30": a_best["large_30_stolen"],
        },
        "q3_train_confidence_mean_reproduced": {
            "core": confidence_ref["core_mean_stolen"],
            "large30": confidence_ref["large_30_stolen"],
        },
        "q4_best_reliability": build_best_candidate_json(rows, best_candidate_group),
        "q5_stable_discriminative_vs_confidence_mean": {
            "best_group": best_r4_group,
            "core": best_r4["core_mean_stolen"],
            "delta_vs_confidence_mean": float(best_r4["core_mean_stolen"] - confidence_ref["core_mean_stolen"]),
        },
        "q6_hybrid_vs_confidence_mean": {
            "best_r8_group": best_r8_group,
            "best_r8_core": best_r8["core_mean_stolen"],
            "best_r9_group": best_r9_group,
            "best_r9_core": best_r9["core_mean_stolen"],
            "delta_r8_vs_conf": float(best_r8["core_mean_stolen"] - confidence_ref["core_mean_stolen"]),
            "delta_r9_vs_conf": float(best_r9["core_mean_stolen"] - confidence_ref["core_mean_stolen"]),
        },
        "q7_any_strong_deploy_candidate": best_candidate_strong,
        "q8_any_candidate_close_to_073": best_candidate_close_to_073,
        "q9_best_candidate_guardrails": {
            "unknown_key_eer": best_candidate["unknown_key_eer"],
            "revocation_unlinkability": best_candidate["revocation_unlinkability"],
        },
        "q10_best_vs_shuffled_mean": {
            "best_candidate_core": best_candidate["core_mean_stolen"],
            "best_shuffled_group": best_shuffled_group,
            "best_shuffled_core": best_shuffled["core_mean_stolen"],
        },
        "q11_best_vs_random_mean": {
            "best_candidate_core": best_candidate["core_mean_stolen"],
            "best_random_group": best_random_group,
            "best_random_core": best_random["core_mean_stolen"],
        },
        "q12_inverted_degrades": {
            "inverted_group": inverted_group,
            "inverted_core": inverted_summary["core_mean_stolen"],
            "delta_vs_original": float(inverted_summary["core_mean_stolen"] - best_candidate["core_mean_stolen"]),
        },
        "q13_selected_bits_genuine_flip": {
            "best_candidate": best_detail["selected_train_genuine_flip_mean"],
            "A_best": a_best_detail["selected_train_genuine_flip_mean"],
            "confidence_mean": conf_detail["selected_train_genuine_flip_mean"],
        },
        "q14_selected_bits_impostor_diff": {
            "best_candidate": best_detail["selected_train_impostor_diff_mean"],
            "A_best": a_best_detail["selected_train_impostor_diff_mean"],
            "confidence_mean": conf_detail["selected_train_impostor_diff_mean"],
        },
        "q15_reliability_semantics_supported": semantics_supported,
        "q16_next_step": recommendation["primary"],
    }
    return key_findings, decision_flags, recommendation


def print_final_report(
    rows: list[dict[str, Any]],
    pair_audit: dict[str, Any],
    *,
    best_r4_group: str,
    best_r8_group: str,
    best_r9_group: str,
    best_candidate_group: str,
    best_random_group: str,
    best_shuffled_group: str,
    decision_flags: dict[str, bool],
    recommendation: dict[str, Any],
) -> None:
    print("\n新增文件列表:", flush=True)
    for path in collect_file_list():
        if "__pycache__" not in path:
            print(f"  {path}", flush=True)

    print("\nbaseline reproduction:", flush=True)
    for group_name in (
        "B0_random_baseline",
        "B1_PRNG_control",
        "B2_A_best_pure_chaos",
        "B3_constant_fixed_eta0p05",
        "B4_train_confidence_mean_reference_eta0p08",
    ):
        summary = group_summary(rows, group_name)
        print(f"  {group_name}: core={summary['core_mean_stolen']:.6f} large_30={summary['large_30_stolen']:.6f}", flush=True)

    print("\nbit quality audit:", flush=True)
    print(
        f"  train_samples={pair_audit['num_train_samples']} users={pair_audit['num_train_users']} "
        f"genuine_pairs={pair_audit['num_genuine_pairs_used']} impostor_pairs={pair_audit['num_impostor_pairs_used']}",
        flush=True,
    )

    print("\ntop reliability candidates:", flush=True)
    for group_name in (best_candidate_group, best_r4_group, best_r8_group, best_r9_group):
        summary = group_summary(rows, group_name)
        print(f"  {group_name}: core={summary['core_mean_stolen']:.6f} large_30={summary['large_30_stolen']:.6f}", flush=True)

    print("\nbest stable_discriminative 结果:", flush=True)
    summary = group_summary(rows, best_r4_group)
    print(f"  {best_r4_group}: core={summary['core_mean_stolen']:.6f} large_30={summary['large_30_stolen']:.6f}", flush=True)

    print("\nbest hybrid 结果:", flush=True)
    hybrid_candidates = [best_r8_group, best_r9_group]
    for group_name in hybrid_candidates:
        summary = group_summary(rows, group_name)
        print(f"  {group_name}: core={summary['core_mean_stolen']:.6f} large_30={summary['large_30_stolen']:.6f}", flush=True)

    a_best = group_summary(rows, A_BEST_GROUP)
    confidence_ref = group_summary(rows, CONFIDENCE_MEAN_GROUP)
    best_candidate = group_summary(rows, best_candidate_group)
    print("\nbest candidate vs A-best:", flush=True)
    print(
        f"  {best_candidate_group}: {best_candidate['core_mean_stolen']:.6f} vs A-best {a_best['core_mean_stolen']:.6f} "
        f"(delta={best_candidate['core_mean_stolen'] - a_best['core_mean_stolen']:+.6f})",
        flush=True,
    )

    print("\nbest candidate vs train confidence_mean:", flush=True)
    print(
        f"  {best_candidate_group}: {best_candidate['core_mean_stolen']:.6f} vs confidence_mean {confidence_ref['core_mean_stolen']:.6f} "
        f"(delta={best_candidate['core_mean_stolen'] - confidence_ref['core_mean_stolen']:+.6f})",
        flush=True,
    )

    random_summary = group_summary(rows, best_random_group)
    shuffled_summary = group_summary(rows, best_shuffled_group)
    print("\nbest candidate vs random/shuffled controls:", flush=True)
    print(f"  best_random={best_random_group}: core={random_summary['core_mean_stolen']:.6f}", flush=True)
    print(f"  best_shuffled={best_shuffled_group}: core={shuffled_summary['core_mean_stolen']:.6f}", flush=True)

    inverted_group = f"{best_candidate_group}_inverted"
    inverted_summary = group_summary(rows, inverted_group)
    print("\ninverted control 是否明显变差:", flush=True)
    print(f"  {inverted_group}: core={inverted_summary['core_mean_stolen']:.6f}", flush=True)

    print("\nunknown / revocation 是否通过:", flush=True)
    print(
        f"  unknown={best_candidate['unknown_key_eer']:.6f} revocation={best_candidate['revocation_unlinkability']:.6f}",
        flush=True,
    )

    print("\n是否存在 strong deploy candidate:", flush=True)
    print(f"  {decision_flags['best_candidate_strong_deploy']}", flush=True)

    print("\n下一步建议:", flush=True)
    print(f"  {recommendation['primary']}", flush=True)

    print("\n一句话结论:", flush=True)
    print(
        f"  best={best_candidate_group} core={best_candidate['core_mean_stolen']:.6f}, "
        f"deploy_refine={decision_flags['recommend_deploy_refine']}, next={recommendation['primary']}",
        flush=True,
    )


def write_readme() -> None:
    README_PATH.write_text(
        """# Reliability-Redesign

本实验是 `RankFusion-Fix` 之后的 train-only reliability 重设计实验。

核心原则：

1. `old current rank_fusion` 不再作为 deploy 方案。
2. 本轮固定使用 `stable_fixed_rank`，不允许 hidden bit-index tie-break。
3. reliability 只能从 `train embedding` 统计得到，不能把 `test-global reliability` 当 deploy candidate。
4. 不训练模型、不改 raw embedding、不改 raw binary、不做 confidence gate。
5. 目标是找到真正可解释的：
   - 类内 genuine bit 更稳定；
   - 类间 impostor bit 更可分；
   - 在 fixed rank fusion 下稳定优于 `A-best` 和 `confidence_mean` baseline。
6. `random / shuffled / inverted` 只是 control，不是 deploy。
7. 最终结论必须区分：
   - performance best
   - deploy allowed
   - reliability semantic supported
   - whether next step is `Deploy-Refine` or `Structural-Prior` or `RawBinary-TailImprove`
""",
        encoding="utf-8",
    )


def main() -> None:
    ensure_dirs()
    write_readme()
    print(MODE_LINE, flush=True)

    test_path = resolve_test_path()
    train_path = resolve_train_path()
    test_source = B.load_embedding_source(BASE_NAME, test_path)
    train_source = B.load_embedding_source("train_embedding", train_path)

    train_rows, train_meta = compute_bit_quality_profile(
        train_source,
        "train",
        max_genuine_pairs_per_user=MAX_GENUINE_PAIRS_PER_USER,
        max_impostor_pairs=MAX_IMPOSTOR_PAIRS,
        sample_seed=PAIR_SAMPLE_SEED,
    )
    test_rows, _ = compute_bit_quality_profile(
        test_source,
        "test",
        max_genuine_pairs_per_user=MAX_GENUINE_PAIRS_PER_USER,
        max_impostor_pairs=MAX_IMPOSTOR_PAIRS,
        sample_seed=PAIR_SAMPLE_SEED,
    )
    profile_rows = merge_train_test_profiles(train_rows, test_rows)
    train_arrays = arrays_from_profile(profile_rows)
    pair_audit = {
        "num_train_samples": int(train_meta["num_samples"]),
        "num_train_users": int(train_meta["num_users"]),
        "num_genuine_pairs_used": int(train_meta["genuine_pair_count"]),
        "num_impostor_pairs_used": int(train_meta["impostor_pair_count"]),
        "pair_sampling_seed": int(train_meta["sample_seed"]),
        "pair_sampling_strategy": str(train_meta["pair_sampling_strategy"]),
    }

    primary_configs, score_map = build_primary_configs(train_arrays, dim=test_source.dim)
    settings = build_settings()

    cache_payload = load_pickle_cache(BASE_CACHE_PATH)
    if cache_payload is not None:
        base_rows = list(cache_payload["rows"])
        base_bundles = dict(cache_payload["bundles"])
        ensure_full1024_fields(base_rows, test_source)
        print(f"loaded base cache: {BASE_CACHE_PATH}", flush=True)
    else:
        base_rows, base_bundles = evaluate_suite(test_source, "base", primary_configs, settings, profile_rows, pair_audit)
        ensure_full1024_fields(base_rows, test_source)
        save_pickle_cache(BASE_CACHE_PATH, {"rows": base_rows, "bundles": base_bundles})
        print(f"saved base cache: {BASE_CACHE_PATH}", flush=True)

    best_r4_group, _ = find_best_group_guarded(base_rows, lambda name: str(name).startswith("R4_stable_discriminative"))
    best_r8_group, _ = find_best_group_guarded(base_rows, lambda name: str(name).startswith("R8_confidence_discriminative_hybrid"))
    best_r9_group, _ = find_best_group_guarded(base_rows, lambda name: str(name).startswith("R9_full_hybrid"))
    best_candidate_group, _ = find_best_group_guarded(
        base_rows,
        lambda name: str(name).startswith(("R1_", "R2_", "R3_", "R4_", "R5_", "R6_", "R7_", "R8_", "R9_")),
    )

    control_configs = build_control_configs(
        primary_configs,
        best_candidate_group=best_candidate_group,
        best_r4_group=best_r4_group,
        best_r8_group=best_r8_group,
        best_r9_group=best_r9_group,
        dim=test_source.dim,
    )
    control_rows, control_bundles = evaluate_suite(test_source, "base", control_configs, settings, profile_rows, pair_audit)

    all_rows = base_rows + control_rows
    all_bundles = {**base_bundles, **control_bundles}

    best_random_group, _ = find_best_group(all_rows, lambda name: str(name).startswith("B8_random_control_seed"))
    best_shuffled_group, _ = find_best_group(all_rows, lambda name: str(name).startswith(f"{best_candidate_group}_shuffled"))

    attach_reference_metrics(
        all_rows,
        all_bundles,
        best_candidate_group=best_candidate_group,
        best_random_group=best_random_group,
        best_shuffled_group=best_shuffled_group,
    )
    apply_pass_flags(all_rows, best_candidate_group=best_candidate_group)

    baseline = build_baseline_reproduction(all_rows)
    profile_with_scores = build_profile_with_scores(profile_rows, score_map)
    correlations = build_reliability_correlations(profile_rows, score_map)
    aggregate_rows = build_aggregate_rows(all_rows)
    control_audit_rows = build_control_audit_rows(
        all_rows,
        best_r4_group=best_r4_group,
        best_r8_group=best_r8_group,
        best_r9_group=best_r9_group,
        best_candidate_group=best_candidate_group,
    )
    key_findings, decision_flags, recommendation = build_key_findings(
        all_rows,
        baseline=baseline,
        best_r4_group=best_r4_group,
        best_r8_group=best_r8_group,
        best_r9_group=best_r9_group,
        best_candidate_group=best_candidate_group,
        best_random_group=best_random_group,
        best_shuffled_group=best_shuffled_group,
    )

    best_candidate_payload = build_best_candidate_json(all_rows, best_candidate_group)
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
            "uses_test_global_reliability": False,
            "uses_old_current_rank_fusion": False,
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
        "pair_sampling_audit": pair_audit,
        "bit_reliability_profile": {
            "num_bits": len(profile_rows),
            "profile_csv": str(PROFILE_CSV),
        },
        "baseline_reproduction": baseline,
        "reliability_candidates": [config["group_name"] for config in primary_configs if config["is_reliability_redesign"]],
        "controls": [config["group_name"] for config in control_configs],
        "reliability_control_audit": control_audit_rows,
        "aggregate": aggregate_rows,
        "best_candidate": best_candidate_payload,
        "best_strong_deploy_candidate": best_candidate_payload if decision_flags["best_candidate_strong_deploy"] else None,
        "best_stable_discriminative": build_best_candidate_json(all_rows, best_r4_group),
        "best_hybrid": {
            "R8": build_best_candidate_json(all_rows, best_r8_group),
            "R9": build_best_candidate_json(all_rows, best_r9_group),
        },
        "random_control_summary": {
            "best_random_group": best_random_group,
            "best_random_summary": build_best_candidate_json(all_rows, best_random_group),
        },
        "shuffled_control_summary": {
            "best_shuffled_group": best_shuffled_group,
            "best_shuffled_summary": build_best_candidate_json(all_rows, best_shuffled_group),
        },
        "inverted_control_summary": {
            "group_name": f"{best_candidate_group}_inverted",
            "summary": build_best_candidate_json(all_rows, f"{best_candidate_group}_inverted"),
        },
        "decision_flags": decision_flags,
        "key_findings": key_findings,
        "recommendation": recommendation,
        "new_files": sorted(
            set(
                collect_file_list()
                + [
                    str(SUMMARY_CSV),
                    str(SUMMARY_JSON),
                    str(AGG_CSV),
                    str(AGG_JSON),
                    str(PROFILE_CSV),
                    str(CORR_JSON),
                    str(CONTROL_AUDIT_CSV),
                    str(CONTROL_AUDIT_JSON),
                    str(BEST_JSON),
                    str(CONFIG_JSON),
                    str(README_PATH),
                ]
            )
        ),
        "skipped_experiments": {
            "large_50_for_most_candidates": True,
            "random_control_extra_seeds": [0, 1, 2, 3, 4, 10, 50, 100],
            "shuffled_control_extra_seeds": [1, 2, 3, 4, 5, 10, 30, 40],
            "eta_grid_skipped": [0.04, 0.10],
        },
    }

    config_payload = {
        "primary_configs": [
            {key: (value.tolist() if isinstance(value, np.ndarray) else value) for key, value in config.items() if key != "reliability_array"}
            for config in primary_configs
        ],
        "control_configs": [
            {key: (value.tolist() if isinstance(value, np.ndarray) else value) for key, value in config.items() if key != "reliability_array"}
            for config in control_configs
        ],
    }

    write_csv(SUMMARY_CSV, all_rows, SUMMARY_FIELDS)
    write_json(SUMMARY_JSON, summary_json)
    write_csv(AGG_CSV, aggregate_rows, AGG_FIELDS)
    write_json(AGG_JSON, aggregate_rows)
    write_csv(PROFILE_CSV, profile_with_scores, list(profile_with_scores[0].keys()))
    write_json(CORR_JSON, correlations)
    write_csv(CONTROL_AUDIT_CSV, control_audit_rows, CONTROL_AUDIT_FIELDS)
    write_json(CONTROL_AUDIT_JSON, control_audit_rows)
    write_json(BEST_JSON, best_candidate_payload)
    write_json(CONFIG_JSON, config_payload)

    print_final_report(
        all_rows,
        pair_audit,
        best_r4_group=best_r4_group,
        best_r8_group=best_r8_group,
        best_r9_group=best_r9_group,
        best_candidate_group=best_candidate_group,
        best_random_group=best_random_group,
        best_shuffled_group=best_shuffled_group,
        decision_flags=decision_flags,
        recommendation=recommendation,
    )


if __name__ == "__main__":
    main()

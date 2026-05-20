from __future__ import annotations

import importlib.util
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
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

from bit_quality_utils import compute_bit_quality_profile, merge_train_test_profiles
from confidence_selector_utils import select_confidence_only_bits
from fixed_rankfusion_utils import (
    FIX_MODE_STABLE_FIXED_RANK,
    fixed_rankfusion_diagnostics,
    select_confidence_chaos_bits,
)
from reliability_metrics_utils import arrays_from_profile, build_reliability_vector, normalize_reliability, tag_float
from reliability_selector_utils import make_config
from reliability_validation_utils import (
    ensure_dirs,
    json_safe,
    list_files,
    load_pickle,
    percentile_against_controls,
    save_pickle,
    safe_mean,
    safe_quantile,
    safe_std,
    summarize_distribution,
    write_csv,
    write_json,
    write_text,
)
from selector_analysis_utils import (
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
GROUP_CACHE_DIR = CACHE_DIR / "group_cache"

SUMMARY_CSV = RESULT_DIR / "reliability_validation_summary.csv"
SUMMARY_JSON = RESULT_DIR / "reliability_validation_summary.json"
AGG_CSV = RESULT_DIR / "reliability_validation_aggregate.csv"
AGG_JSON = RESULT_DIR / "reliability_validation_aggregate.json"
CONTROL_AUDIT_CSV = RESULT_DIR / "control_distribution_audit.csv"
CONTROL_AUDIT_JSON = RESULT_DIR / "control_distribution_audit.json"
PREFIX_REPORT_CSV = RESULT_DIR / "prefix_stability_report.csv"
PREFIX_REPORT_JSON = RESULT_DIR / "prefix_stability_report.json"
BEST_JSON = RESULT_DIR / "best_validated_candidate.json"
CONFIG_JSON = CONFIG_DIR / "reliability_validation_stability_config.json"
README_PATH = ROOT / "README_Reliability_Validation_Stability.md"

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
    "CTM-CHAOTIC-RELIABILITY-VALIDATION-STABILITY MODE: validate R7 deploy candidate stability; "
    "fixed rank fusion only; no training; raw embedding and raw binary will not be modified."
)

BASE_NAME = "iter2_mix_embedding"
MAP_TYPE = "chebyshev"
ORDER = 5
BURN_IN = 100
G_BITS = 768
COMBINE_MODE = "rank_fusion"
CONFIDENCE_POWER = 2.0

SEED_PREFIXES = ["stability", "stability_alt1", "stability_alt2", "stability_alt3"]
CORE_WINDOW_OFFSETS = [0, 10, 20, 30]

FULL1024_REFERENCE = 0.07816091954022988
FULL1024_TOL = 1e-12
REPRO_TOL = 5e-4
STRONG_DEPLOY = 0.0755
VERY_STRONG_DEPLOY = 0.0730
UNSTABLE_PREFIX_THRESHOLD = 0.0765
UNKNOWN_GUARDRAIL = 0.001
REVOCATION_GUARDRAIL = 0.396

MAX_GENUINE_PAIRS_PER_USER = None
MAX_IMPOSTOR_PAIRS = 200000
PAIR_SAMPLE_SEED = 20260504

A_GROUP = "B2_A_best_pure_chaos"
CONST_GROUP = "B3_constant_fixed"
CONF_GROUP = "B4_train_confidence_mean_reference"
R7_GROUP = "V0_R7_candidate_reference"
R7_INVERTED_GROUP = "V3_R7_inverted"
B0_GROUP = "B0_random_baseline"
B1_GROUP = "B1_PRNG_control"

RANDOM_CONTROL_SEEDS = list(range(51)) + [20260504]
RANDOM_CONTROL_ETAS = (0.08,)
RANDOM_EXTRA_ETA05_SEEDS = [5, 20260504]
SHUFFLE_CONTROL_SEEDS = list(range(51))
OPTIONAL_SKIPPED = [
    "V6_optional_R7_small_weight_sensitivity",
    "V4/V5 large_50 control sweeps skipped for speed; kept core_window + large_30.",
    "V5 eta=0.05 full sweep skipped; kept special seeds 5 and 20260504.",
]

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
    "hybrid_weights",
    "eta",
    "random_reliability_seed",
    "shuffle_seed",
    "inverted",
    "combine_mode",
    "map_type",
    "order",
    "burn_in",
    "G",
    "is_baseline",
    "is_candidate",
    "is_control",
    "is_random_control",
    "is_shuffled_control",
    "is_inverted_control",
    "deploy_allowed",
    "diagnostic_only",
    "uses_test_global_reliability",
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
    "selected_train_genuine_flip_mean",
    "selected_train_impostor_diff_mean",
    "selected_train_bit_variance_mean",
    "selected_stable_discriminative_score_mean",
    "selected_overlap_with_A_best",
    "selected_overlap_with_train_confidence_mean",
    "selected_overlap_with_R7",
    "delta_stolen_vs_A_best",
    "delta_stolen_vs_train_confidence_mean",
    "delta_stolen_vs_R7_reference",
    "delta_unknown_vs_R7_reference",
    "delta_revocation_vs_R7_reference",
    "pass_full1024_unchanged",
    "pass_improves_A_best",
    "pass_improves_train_confidence_mean",
    "pass_unknown_guardrail",
    "pass_revocation_guardrail",
    "pass_strong_deploy",
    "pass_overall",
    "status",
    "notes",
]

AGG_FIELDS = [
    "group_name",
    "reliability_source",
    "hybrid_weights",
    "eta",
    "fix_mode",
    "seed_prefix",
    "eval_scope_group",
    "control_type",
    "n_runs",
    "stolen_key_eer_mean",
    "stolen_key_eer_std",
    "stolen_key_eer_min",
    "stolen_key_eer_max",
    "stolen_key_eer_median",
    "stolen_key_eer_p10",
    "stolen_key_eer_p25",
    "stolen_key_eer_p75",
    "stolen_key_eer_p90",
    "ctm_weighted_eer_mean",
    "ctm_weighted_eer_std",
    "unknown_key_eer_mean",
    "unknown_key_eer_std",
    "revocation_unlinkability_mean",
    "revocation_unlinkability_std",
    "full1024_eer_mean",
    "full1024_eer_std",
    "pass_improves_A_best_rate",
    "pass_improves_train_confidence_mean_rate",
    "pass_strong_deploy_rate",
    "pass_overall_rate",
]

CONTROL_AUDIT_FIELDS = [
    "control_type",
    "eta",
    "seed_prefix",
    "eval_scope_group",
    "num_seeds",
    "mean",
    "std",
    "min",
    "max",
    "median",
    "p10",
    "p25",
    "p75",
    "p90",
    "num_better_than_R7",
    "rate_better_than_R7",
    "num_strong_deploy",
    "rate_strong_deploy",
    "num_below_073",
    "rate_below_073",
    "best_seed",
    "best_seed_score",
    "worst_seed",
    "worst_seed_score",
    "R7_score_same_scope",
    "R7_percentile_among_controls",
]

PREFIX_REPORT_FIELDS = [
    "method",
    "seed_prefix",
    "large_30",
    "large_50",
    "large_100",
    "unknown_key_eer",
    "revocation",
    "delta_vs_stability_prefix",
    "pass_strong_deploy",
    "status",
]


def import_b_core() -> Any:
    spec = importlib.util.spec_from_file_location("_ctm_chaotic_b_core_validation_stability", B_CORE_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import B core from {B_CORE_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[str(spec.name)] = module
    spec.loader.exec_module(module)
    return module


B = import_b_core()


@dataclass
class ConfigRuntime:
    selected_cache: dict[tuple[str, str, str], np.ndarray]
    seed_metric_cache: dict[tuple[str, int], dict[str, float]]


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


def constant_reliability(dim: int) -> np.ndarray:
    return np.ones(int(dim), dtype=np.float32)


def random_reliability(dim: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(int(seed))
    values = rng.random(int(dim), dtype=np.float32)
    return normalize_reliability(values, method="rank_percentile").astype(np.float32, copy=False)


def shuffled_reliability(base: np.ndarray, seed: int) -> np.ndarray:
    arr = np.asarray(base, dtype=np.float32)
    rng = np.random.default_rng(int(seed))
    return arr[rng.permutation(arr.size)].astype(np.float32, copy=False)


def inverted_reliability(base: np.ndarray) -> np.ndarray:
    arr = np.asarray(base, dtype=np.float32)
    return (1.0 - normalize_reliability(arr, method="rank_percentile")).astype(np.float32, copy=False)


def make_setting(eval_scope: str, scope_label: str, eval_scope_group: str, seed_prefix: str, seed_ids: list[int]) -> dict[str, Any]:
    return {
        "eval_scope": str(eval_scope),
        "scope_label": str(scope_label),
        "eval_scope_group": str(eval_scope_group),
        "seed_prefix": str(seed_prefix),
        "ctm_seed_offset": int(seed_ids[0]) if seed_ids else 0,
        "ctm_seed_ids": list(seed_ids),
    }


def build_settings() -> list[dict[str, Any]]:
    settings: list[dict[str, Any]] = []
    for offset in CORE_WINDOW_OFFSETS:
        settings.append(
            make_setting(
                "core_window",
                f"window_{offset}_{offset + 9}",
                "core_window",
                "stability",
                list(range(offset, offset + 10)),
            )
        )
    for prefix in SEED_PREFIXES:
        settings.append(make_setting("large_seed", "large_30", "large_30", prefix, list(range(30))))
        settings.append(make_setting("large_seed", "large_50", "large_50", prefix, list(range(50))))
        settings.append(make_setting("large_seed", "large_100", "large_100", prefix, list(range(100))))
    return settings


def setting_key(setting: dict[str, Any]) -> str:
    return f"{setting['seed_prefix']}::{setting['eval_scope_group']}::{setting['scope_label']}"


def row_setting_key(row: dict[str, Any]) -> str:
    return f"{row['seed_prefix']}::{row['eval_scope_group']}::{row['scope_label']}"


def group_cache_path(group_name: str) -> Path:
    safe_name = str(group_name).replace("/", "_")
    return GROUP_CACHE_DIR / f"{safe_name}.pkl"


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
        str(config.get("hybrid_weights") or ""),
        None if config.get("random_reliability_seed") is None else int(config["random_reliability_seed"]),
        None if config.get("shuffle_seed") is None else int(config["shuffle_seed"]),
        bool(config.get("inverted")),
        None if config.get("eta") is None else float(config["eta"]),
        str(config.get("combine_mode") or ""),
        str(config.get("map_type") or ""),
        params,
    )


def should_eval(config: dict[str, Any], setting: dict[str, Any]) -> bool:
    if setting["eval_scope_group"] == "core_window":
        return setting["seed_prefix"] in set(config.get("core_prefixes", ()))
    return (
        setting["seed_prefix"] in set(config.get("large_prefixes", ()))
        and setting["eval_scope_group"] in set(config.get("large_scope_groups", ()))
    )


def default_diagnostics() -> dict[str, Any]:
    return {
        "uses_bit_index_tie_break": False,
        "hidden_index_bias_allowed": False,
    }


def control_type_for_config(config: dict[str, Any]) -> str:
    if config.get("is_random_control"):
        return "random"
    if config.get("is_shuffled_control"):
        return "shuffled"
    if config.get("is_inverted_control"):
        return "inverted"
    if config.get("is_candidate"):
        return "candidate"
    if config.get("is_baseline"):
        return "baseline"
    return "other"


def get_selected_indices(
    source: Any,
    config: dict[str, Any],
    runtime: ConfigRuntime,
    *,
    user_id: str,
    version_id: str,
    ctm_key: str,
    seed_prefix: str,
) -> np.ndarray:
    cache_key = (str(user_id), str(version_id), str(ctm_key))
    cached = runtime.selected_cache.get(cache_key)
    if cached is not None:
        return cached

    dim = int(source.dim)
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
            seed_prefix=seed_prefix,
        )
    else:
        raise ValueError(f"unsupported selector_type: {selector_type}")

    selected_arr = np.asarray(selected, dtype=np.int16)
    runtime.selected_cache[cache_key] = selected_arr
    return selected_arr


def evaluate_seed(
    source: Any,
    config: dict[str, Any],
    runtime: ConfigRuntime,
    *,
    seed_index: int,
    seed_prefix: str,
) -> dict[str, float]:
    cache_key = (str(seed_prefix), int(seed_index))
    cached = runtime.seed_metric_cache.get(cache_key)
    if cached is not None:
        return cached

    key = B.ctm_master_key(int(seed_index), str(seed_prefix))
    unknown_key = B.ctm_master_key(int(seed_index), str(seed_prefix), unknown=True)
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

        selected = get_selected_indices(
            source,
            config,
            runtime,
            user_id=target_user,
            version_id=B.VERSION_ID,
            ctm_key=key,
            seed_prefix=seed_prefix,
        )
        enroll_bits = source.binary[enroll_index, selected]
        enroll_conf = source.powered_confidence[enroll_index, selected]

        if tail.size:
            tail_bits = source.binary[tail][:, selected]
            tail_conf = source.powered_confidence[tail][:, selected]
            weighted_genuine_dist = B.weighted_distances(enroll_bits, enroll_conf, tail_bits, tail_conf)
            unweighted_genuine.append(B.unweighted_distances(enroll_bits, tail_bits))
            weighted_genuine.append(weighted_genuine_dist)

            rev_selected = get_selected_indices(
                source,
                config,
                runtime,
                user_id=target_user,
                version_id=B.REVOCATION_VERSION_ID,
                ctm_key=key,
                seed_prefix=seed_prefix,
            )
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

            unknown_selected = get_selected_indices(
                source,
                config,
                runtime,
                user_id=target_user,
                version_id=f"{B.VERSION_ID}::unknown",
                ctm_key=unknown_key,
                seed_prefix=seed_prefix,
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
    metrics = {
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
    runtime.seed_metric_cache[cache_key] = metrics
    return metrics


def collect_selection_bundle(
    source: Any,
    config: dict[str, Any],
    runtime: ConfigRuntime,
    setting: dict[str, Any],
    profile_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    selected_lists: list[np.ndarray] = []
    for seed_index in setting["ctm_seed_ids"]:
        ctm_key = B.ctm_master_key(int(seed_index), str(setting["seed_prefix"]))
        for user_id in source.users:
            selected_lists.append(
                get_selected_indices(
                    source,
                    config,
                    runtime,
                    user_id=user_id,
                    version_id=B.VERSION_ID,
                    ctm_key=ctm_key,
                    seed_prefix=str(setting["seed_prefix"]),
                )
            )
    counts, frequencies = selection_frequency(selected_lists, dim=source.dim)
    stats = selected_index_stats(selected_lists, dim=source.dim)
    stats.update(selected_quality_summary(profile_rows, counts))
    return {
        "selected_lists": selected_lists,
        "counts": counts,
        "frequencies": frequencies,
        "stats": stats,
    }


def make_row(
    config: dict[str, Any],
    setting: dict[str, Any],
    full_metrics: dict[str, float],
    aggregate: dict[str, float],
    bundle: dict[str, Any],
    pair_audit: dict[str, Any],
) -> dict[str, Any]:
    if config["selector_type"] == "confidence_chaos":
        diagnostics = fixed_rankfusion_diagnostics(
            np.asarray(config["reliability_array"], dtype=np.float32),
            fix_mode=FIX_MODE_STABLE_FIXED_RANK,
        )
    else:
        diagnostics = default_diagnostics()

    row: dict[str, Any] = {
        "group_name": str(config["group_name"]),
        "experiment_family": str(config["experiment_family"]),
        "eval_scope": str(setting["eval_scope"]),
        "scope_label": str(setting["scope_label"]),
        "eval_scope_group": str(setting["eval_scope_group"]),
        "seed_prefix": str(setting["seed_prefix"]),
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
        "hybrid_weights": str(config.get("hybrid_weights") or ""),
        "eta": config.get("eta"),
        "random_reliability_seed": config.get("random_reliability_seed"),
        "shuffle_seed": config.get("shuffle_seed"),
        "inverted": bool(config.get("inverted")),
        "combine_mode": str(config.get("combine_mode") or ""),
        "map_type": str(config.get("map_type") or ""),
        "order": config.get("params", {}).get("order"),
        "burn_in": config.get("params", {}).get("burn_in"),
        "G": int(config.get("G", G_BITS)),
        "is_baseline": bool(config.get("is_baseline")),
        "is_candidate": bool(config.get("is_candidate")),
        "is_control": bool(config.get("is_control")),
        "is_random_control": bool(config.get("is_random_control")),
        "is_shuffled_control": bool(config.get("is_shuffled_control")),
        "is_inverted_control": bool(config.get("is_inverted_control")),
        "deploy_allowed": bool(config.get("deploy_allowed")),
        "diagnostic_only": bool(config.get("diagnostic_only")),
        "uses_test_global_reliability": False,
        "uses_bit_index_tie_break": bool(diagnostics["uses_bit_index_tie_break"]),
        "hidden_index_bias_allowed": bool(diagnostics["hidden_index_bias_allowed"]),
        "full1024_genuine_mean": float(full_metrics["full1024_genuine_mean"]),
        "full1024_impostor_mean": float(full_metrics["full1024_impostor_mean"]),
        "full1024_gap": float(full_metrics["full1024_gap"]),
        "full1024_eer": float(full_metrics["full1024_eer"]),
        "selected_overlap_with_A_best": math.nan,
        "selected_overlap_with_train_confidence_mean": math.nan,
        "selected_overlap_with_R7": math.nan,
        "delta_stolen_vs_A_best": math.nan,
        "delta_stolen_vs_train_confidence_mean": math.nan,
        "delta_stolen_vs_R7_reference": math.nan,
        "delta_unknown_vs_R7_reference": math.nan,
        "delta_revocation_vs_R7_reference": math.nan,
        "pass_full1024_unchanged": bool(abs(float(full_metrics["full1024_eer"]) - FULL1024_REFERENCE) <= FULL1024_TOL),
        "pass_improves_A_best": False,
        "pass_improves_train_confidence_mean": False,
        "pass_unknown_guardrail": False,
        "pass_revocation_guardrail": False,
        "pass_strong_deploy": False,
        "pass_overall": False,
        "status": "ok",
        "notes": str(config.get("notes") or ""),
        "control_type": control_type_for_config(config),
        "setting_key": setting_key(setting),
    }
    row.update({key: value for key, value in aggregate.items() if key in SUMMARY_FIELDS})
    row.update({key: value for key, value in bundle["stats"].items() if key in SUMMARY_FIELDS})
    row["num_train_samples"] = int(pair_audit["num_train_samples"])
    row["num_train_users"] = int(pair_audit["num_train_users"])
    row["num_genuine_pairs_used"] = int(pair_audit["num_genuine_pairs_used"])
    row["num_impostor_pairs_used"] = int(pair_audit["num_impostor_pairs_used"])
    row["pair_sampling_seed"] = int(pair_audit["pair_sampling_seed"])
    return row


def attach_reference_fields(
    row: dict[str, Any],
    bundle: dict[str, Any],
    reference_rows: dict[tuple[str, str], dict[str, Any]],
    reference_bundles: dict[tuple[str, str], dict[str, Any]],
) -> None:
    setting_key_value = row_setting_key(row)

    refs = {
        "selected_overlap_with_A_best": A_GROUP,
        "selected_overlap_with_train_confidence_mean": CONF_GROUP,
        "selected_overlap_with_R7": R7_GROUP,
    }
    for field, group_name in refs.items():
        ref_bundle = reference_bundles.get((group_name, setting_key_value))
        if ref_bundle is not None:
            row[field] = overlap_mean(bundle["selected_lists"], ref_bundle["selected_lists"], G_BITS)

    delta_pairs = {
        "delta_stolen_vs_A_best": (A_GROUP, "stolen_key_eer"),
        "delta_stolen_vs_train_confidence_mean": (CONF_GROUP, "stolen_key_eer"),
        "delta_stolen_vs_R7_reference": (R7_GROUP, "stolen_key_eer"),
        "delta_unknown_vs_R7_reference": (R7_GROUP, "unknown_key_eer"),
        "delta_revocation_vs_R7_reference": (R7_GROUP, "revocation_unlinkability"),
    }
    for field, (group_name, metric) in delta_pairs.items():
        ref_row = reference_rows.get((group_name, setting_key_value))
        if ref_row is not None:
            row[field] = float(row[metric] - ref_row[metric])


def summarize_group(rows: list[dict[str, Any]], group_name: str, seed_prefix: str = "stability") -> dict[str, Any]:
    subset = [row for row in rows if row["group_name"] == group_name and row["seed_prefix"] == seed_prefix]
    core_rows = sorted(
        [row for row in subset if row["eval_scope_group"] == "core_window"],
        key=lambda row: int(row["ctm_seed_offset"]),
    )
    large30_rows = [row for row in subset if row["eval_scope_group"] == "large_30"]
    large50_rows = [row for row in subset if row["eval_scope_group"] == "large_50"]
    large100_rows = [row for row in subset if row["eval_scope_group"] == "large_100"]
    return {
        "group_name": group_name,
        "seed_prefix": seed_prefix,
        "core_rows": core_rows,
        "core_values": [float(row["stolen_key_eer"]) for row in core_rows],
        "core_mean_stolen": safe_mean([float(row["stolen_key_eer"]) for row in core_rows]),
        "core_std_stolen": safe_std([float(row["stolen_key_eer"]) for row in core_rows]),
        "large_30_row": None if not large30_rows else large30_rows[0],
        "large_50_row": None if not large50_rows else large50_rows[0],
        "large_100_row": None if not large100_rows else large100_rows[0],
        "large_30_stolen": None if not large30_rows else float(large30_rows[0]["stolen_key_eer"]),
        "large_50_stolen": None if not large50_rows else float(large50_rows[0]["stolen_key_eer"]),
        "large_100_stolen": None if not large100_rows else float(large100_rows[0]["stolen_key_eer"]),
        "unknown_key_eer": None if not large100_rows else float(large100_rows[0]["unknown_key_eer"]),
        "revocation_unlinkability": None if not large100_rows else float(large100_rows[0]["revocation_unlinkability"]),
        "full1024_eer": None if not subset else float(subset[0]["full1024_eer"]),
    }


def summarize_control_scope(rows: list[dict[str, Any]], group_name: str, seed_prefix: str, eval_scope_group: str) -> float | None:
    summary = summarize_group(rows, group_name, seed_prefix=seed_prefix)
    if eval_scope_group == "core_window":
        return summary["core_mean_stolen"]
    if eval_scope_group == "large_30":
        return summary["large_30_stolen"]
    if eval_scope_group == "large_50":
        return summary["large_50_stolen"]
    if eval_scope_group == "large_100":
        return summary["large_100_stolen"]
    return None


def evaluate_config_rows(
    source: Any,
    full_metrics: dict[str, float],
    config: dict[str, Any],
    settings: list[dict[str, Any]],
    profile_rows: list[dict[str, Any]],
    pair_audit: dict[str, Any],
    *,
    reference_rows: dict[tuple[str, str], dict[str, Any]],
    reference_bundles: dict[tuple[str, str], dict[str, Any]],
    store_reference_bundle: bool,
) -> tuple[list[dict[str, Any]], dict[tuple[str, str], dict[str, Any]]]:
    runtime = ConfigRuntime(selected_cache={}, seed_metric_cache={})
    rows: list[dict[str, Any]] = []
    stored: dict[tuple[str, str], dict[str, Any]] = {}

    relevant_settings = [setting for setting in settings if should_eval(config, setting)]
    total = len(relevant_settings)
    for index, setting in enumerate(relevant_settings, start=1):
        seed_rows = [
            evaluate_seed(source, config, runtime, seed_index=int(seed_id), seed_prefix=str(setting["seed_prefix"]))
            for seed_id in setting["ctm_seed_ids"]
        ]
        aggregate = B.aggregate_seed_rows(seed_rows)
        bundle = collect_selection_bundle(source, config, runtime, setting, profile_rows)
        row = make_row(config, setting, full_metrics, aggregate, bundle, pair_audit)
        if reference_rows and reference_bundles:
            attach_reference_fields(row, bundle, reference_rows, reference_bundles)
        if store_reference_bundle:
            stored[(row["group_name"], row["setting_key"])] = bundle
        rows.append(row)
        print(
            f"[{config['group_name']}] {index:02d}/{total:02d} {row['seed_prefix']} {row['scope_label']} "
            f"stolen={row['stolen_key_eer']:.6f} unknown={row['unknown_key_eer']:.6f} rev={row['revocation_unlinkability']:.6f}",
            flush=True,
        )
    return rows, stored


def build_configs(train_arrays: dict[str, np.ndarray], dim: int) -> tuple[list[dict[str, Any]], np.ndarray]:
    r7_array = build_reliability_vector(
        train_arrays,
        reliability_source="R7_confidence_stability_hybrid",
        normalize_method="rank_percentile",
        hybrid_weights=(0.3, 0.7),
    )
    confidence_mean_array = build_reliability_vector(
        train_arrays,
        reliability_source="R0_confidence_mean",
        normalize_method="rank_percentile",
    )

    configs: list[dict[str, Any]] = []

    def plan(
        config: dict[str, Any],
        *,
        is_candidate: bool = False,
        core_prefixes: tuple[str, ...] = (),
        large_prefixes: tuple[str, ...] = (),
        large_scope_groups: tuple[str, ...] = (),
    ) -> dict[str, Any]:
        config["is_candidate"] = bool(is_candidate)
        config["core_prefixes"] = tuple(core_prefixes)
        config["large_prefixes"] = tuple(large_prefixes)
        config["large_scope_groups"] = tuple(large_scope_groups)
        return config

    configs.append(
        plan(
            make_config(
                A_GROUP,
                "baseline",
                "chaos",
                "A-best pure chaos reference.",
                map_type=MAP_TYPE,
                combine_mode="",
                order=ORDER,
                burn_in=BURN_IN,
                G=G_BITS,
                is_baseline=True,
                deploy_allowed=False,
                diagnostic_only=False,
            ),
            core_prefixes=("stability",),
            large_prefixes=tuple(SEED_PREFIXES),
            large_scope_groups=("large_30", "large_50", "large_100"),
        )
    )
    configs.append(
        plan(
            make_config(
                CONF_GROUP,
                "baseline",
                "confidence_chaos",
                "train confidence_mean fixed reference.",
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
            ),
            core_prefixes=("stability",),
            large_prefixes=tuple(SEED_PREFIXES),
            large_scope_groups=("large_30", "large_50", "large_100"),
        )
    )
    configs.append(
        plan(
            make_config(
                R7_GROUP,
                "candidate_reference",
                "confidence_chaos",
                "R7 confidence + genuine stability hybrid candidate.",
                reliability_source="R7_confidence_stability_hybrid",
                reliability_mode="confidence_stability_hybrid",
                reliability_formula="0.3 * normalize(train_confidence_mean) + 0.7 * normalize(train_genuine_stability)",
                normalize_method="rank_percentile",
                hybrid_weights=(0.3, 0.7),
                reliability_array=r7_array,
                eta=0.08,
                map_type=MAP_TYPE,
                combine_mode=COMBINE_MODE,
                order=ORDER,
                burn_in=BURN_IN,
                G=G_BITS,
                deploy_allowed=True,
                diagnostic_only=False,
            ),
            is_candidate=True,
            core_prefixes=("stability",),
            large_prefixes=tuple(SEED_PREFIXES),
            large_scope_groups=("large_30", "large_50", "large_100"),
        )
    )
    configs.append(
        plan(
            make_config(
                B0_GROUP,
                "baseline",
                "random",
                "random baseline.",
                is_baseline=True,
                deploy_allowed=False,
                diagnostic_only=False,
            ),
            core_prefixes=("stability",),
            large_prefixes=tuple(SEED_PREFIXES),
            large_scope_groups=("large_30", "large_50", "large_100"),
        )
    )
    configs.append(
        plan(
            make_config(
                B1_GROUP,
                "baseline",
                "prng_control",
                "PRNG control baseline.",
                is_baseline=True,
                deploy_allowed=False,
                diagnostic_only=False,
            ),
            core_prefixes=("stability",),
            large_prefixes=("stability",),
            large_scope_groups=("large_30",),
        )
    )
    configs.append(
        plan(
            make_config(
                CONST_GROUP,
                "baseline",
                "confidence_chaos",
                "constant fixed reliability; should collapse to A-best under stable_fixed_rank.",
                reliability_source="constant_reliability",
                reliability_mode="constant_reliability",
                reliability_formula="constant ones",
                normalize_method="rank_percentile",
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
            core_prefixes=("stability",),
            large_prefixes=("stability",),
            large_scope_groups=("large_30", "large_50", "large_100"),
        )
    )
    configs.append(
        plan(
            make_config(
                R7_INVERTED_GROUP,
                "inverted_control",
                "confidence_chaos",
                "inverted R7 control.",
                reliability_source="R7_confidence_stability_hybrid",
                reliability_mode="confidence_stability_hybrid_inverted",
                reliability_formula="inverted(R7)",
                normalize_method="rank_percentile",
                hybrid_weights=(0.3, 0.7),
                reliability_array=inverted_reliability(r7_array),
                eta=0.08,
                map_type=MAP_TYPE,
                combine_mode=COMBINE_MODE,
                order=ORDER,
                burn_in=BURN_IN,
                G=G_BITS,
                is_control=True,
                is_inverted_control=True,
                deploy_allowed=False,
                diagnostic_only=True,
            ),
            core_prefixes=("stability",),
            large_prefixes=("stability",),
            large_scope_groups=("large_30", "large_50"),
        )
    )

    for shuffle_seed in SHUFFLE_CONTROL_SEEDS:
        large_scopes = ["large_30"]
        configs.append(
            plan(
                make_config(
                    f"V4_R7_shuffled_seed{shuffle_seed}",
                    "shuffled_control",
                    "confidence_chaos",
                    f"shuffled R7 reliability control seed={shuffle_seed}.",
                    reliability_source="R7_confidence_stability_hybrid",
                    reliability_mode="confidence_stability_hybrid_shuffled",
                    reliability_formula="shuffle(R7)",
                    normalize_method="rank_percentile",
                    hybrid_weights=(0.3, 0.7),
                    reliability_array=shuffled_reliability(r7_array, shuffle_seed),
                    shuffle_seed=shuffle_seed,
                    eta=0.08,
                    map_type=MAP_TYPE,
                    combine_mode=COMBINE_MODE,
                    order=ORDER,
                    burn_in=BURN_IN,
                    G=G_BITS,
                    is_control=True,
                    is_shuffled_control=True,
                    deploy_allowed=False,
                    diagnostic_only=True,
                ),
                core_prefixes=("stability",),
                large_prefixes=("stability",),
                large_scope_groups=tuple(large_scopes),
            )
        )

    for eta in RANDOM_CONTROL_ETAS:
        eta_tag = tag_float(eta)
        for random_seed in RANDOM_CONTROL_SEEDS:
            configs.append(
                plan(
                    make_config(
                        f"V5_random_reliability_seed{random_seed}_eta{eta_tag}",
                        "random_control",
                        "confidence_chaos",
                        f"random reliability control seed={random_seed}, eta={eta}.",
                        reliability_source="random_reliability",
                        reliability_mode="random_reliability",
                        reliability_formula="uniform[0,1]",
                        normalize_method="rank_percentile",
                        reliability_array=random_reliability(dim, random_seed),
                        random_reliability_seed=random_seed,
                        eta=eta,
                        map_type=MAP_TYPE,
                        combine_mode=COMBINE_MODE,
                        order=ORDER,
                        burn_in=BURN_IN,
                        G=G_BITS,
                        is_control=True,
                        is_random_control=True,
                        deploy_allowed=False,
                        diagnostic_only=True,
                    ),
                    core_prefixes=("stability",),
                    large_prefixes=("stability",),
                    large_scope_groups=("large_30",),
                )
            )

    for random_seed in RANDOM_EXTRA_ETA05_SEEDS:
        configs.append(
            plan(
                make_config(
                    f"V5_random_reliability_seed{random_seed}_eta0p05",
                    "random_control",
                    "confidence_chaos",
                    f"random reliability control seed={random_seed}, eta=0.05.",
                    reliability_source="random_reliability",
                    reliability_mode="random_reliability",
                    reliability_formula="uniform[0,1]",
                    normalize_method="rank_percentile",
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
                    diagnostic_only=True,
                ),
                core_prefixes=("stability",),
                large_prefixes=("stability",),
                large_scope_groups=("large_30",),
            )
        )

    return configs, r7_array


def build_baseline_reproduction(rows: list[dict[str, Any]]) -> dict[str, Any]:
    targets = {
        B0_GROUP: {"core": 0.079351},
        B1_GROUP: {"core": 0.078937},
        A_GROUP: {"core": 0.077533, "large_30": 0.077367},
        CONST_GROUP: {"core": 0.077533, "large_30": 0.077367},
        CONF_GROUP: {"core": 0.075850, "large_30": 0.075939},
        R7_GROUP: {"core": 0.074011, "large_30": 0.074083},
    }
    payload: dict[str, Any] = {"full1024_reference": FULL1024_REFERENCE}
    all_ok = True
    for group_name, expected in targets.items():
        summary = summarize_group(rows, group_name, seed_prefix="stability")
        item = {
            "core_actual": summary["core_mean_stolen"],
            "core_target": expected["core"],
            "core_delta": None if summary["core_mean_stolen"] is None else float(summary["core_mean_stolen"] - expected["core"]),
            "core_reproduced": bool(
                summary["core_mean_stolen"] is not None and abs(float(summary["core_mean_stolen"]) - float(expected["core"])) <= REPRO_TOL
            ),
        }
        if "large_30" in expected:
            item["large_30_actual"] = summary["large_30_stolen"]
            item["large_30_target"] = expected["large_30"]
            item["large_30_delta"] = (
                None if summary["large_30_stolen"] is None else float(summary["large_30_stolen"] - expected["large_30"])
            )
            item["large_30_reproduced"] = bool(
                summary["large_30_stolen"] is not None
                and abs(float(summary["large_30_stolen"]) - float(expected["large_30"])) <= REPRO_TOL
            )
        payload[group_name] = item
        all_ok = all_ok and bool(item["core_reproduced"]) and bool(item.get("large_30_reproduced", True))
    payload["full1024_eer"] = summarize_group(rows, R7_GROUP, seed_prefix="stability")["full1024_eer"]
    payload["full1024_reproduced"] = bool(abs(float(payload["full1024_eer"]) - FULL1024_REFERENCE) <= FULL1024_TOL)
    payload["baseline_reproduced"] = bool(all_ok and payload["full1024_reproduced"])
    return payload


def apply_pass_flags(rows: list[dict[str, Any]]) -> None:
    lookup = {(row["group_name"], row_setting_key(row)): row for row in rows}
    for row in rows:
        a_best_row = lookup.get((A_GROUP, row_setting_key(row)))
        conf_row = lookup.get((CONF_GROUP, row_setting_key(row)))

        row["pass_unknown_guardrail"] = bool(float(row["unknown_key_eer"]) <= UNKNOWN_GUARDRAIL)
        row["pass_revocation_guardrail"] = bool(float(row["revocation_unlinkability"]) >= REVOCATION_GUARDRAIL)
        row["pass_improves_A_best"] = bool(
            a_best_row is not None and float(row["stolen_key_eer"]) < float(a_best_row["stolen_key_eer"]) - 1e-12
        )
        row["pass_improves_train_confidence_mean"] = bool(
            conf_row is not None and float(row["stolen_key_eer"]) < float(conf_row["stolen_key_eer"]) - 1e-12
        )
        row["pass_strong_deploy"] = bool(
            float(row["stolen_key_eer"]) <= STRONG_DEPLOY
            and row["pass_unknown_guardrail"]
            and row["pass_revocation_guardrail"]
            and row["pass_full1024_unchanged"]
        )
        row["pass_overall"] = bool(
            row["pass_strong_deploy"]
            and row["pass_improves_A_best"]
            and row["pass_improves_train_confidence_mean"]
        )


def build_aggregate_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for row in rows:
        key = (
            row["group_name"],
            row["reliability_source"],
            row["hybrid_weights"],
            row["eta"],
            row["fix_mode"],
            row["seed_prefix"],
            row["eval_scope_group"],
            row["control_type"],
        )
        grouped.setdefault(key, []).append(row)

    output: list[dict[str, Any]] = []
    for key, subset in sorted(grouped.items()):
        stolen = [float(row["stolen_key_eer"]) for row in subset]
        weighted = [float(row["ctm_weighted_eer"]) for row in subset]
        unknown = [float(row["unknown_key_eer"]) for row in subset]
        revocation = [float(row["revocation_unlinkability"]) for row in subset]
        full = [float(row["full1024_eer"]) for row in subset]
        output.append(
            {
                "group_name": key[0],
                "reliability_source": key[1],
                "hybrid_weights": key[2],
                "eta": key[3],
                "fix_mode": key[4],
                "seed_prefix": key[5],
                "eval_scope_group": key[6],
                "control_type": key[7],
                "n_runs": len(subset),
                "stolen_key_eer_mean": safe_mean(stolen),
                "stolen_key_eer_std": safe_std(stolen),
                "stolen_key_eer_min": float(min(stolen)),
                "stolen_key_eer_max": float(max(stolen)),
                "stolen_key_eer_median": float(np.median(np.asarray(stolen, dtype=np.float64))),
                "stolen_key_eer_p10": safe_quantile(stolen, 0.10),
                "stolen_key_eer_p25": safe_quantile(stolen, 0.25),
                "stolen_key_eer_p75": safe_quantile(stolen, 0.75),
                "stolen_key_eer_p90": safe_quantile(stolen, 0.90),
                "ctm_weighted_eer_mean": safe_mean(weighted),
                "ctm_weighted_eer_std": safe_std(weighted),
                "unknown_key_eer_mean": safe_mean(unknown),
                "unknown_key_eer_std": safe_std(unknown),
                "revocation_unlinkability_mean": safe_mean(revocation),
                "revocation_unlinkability_std": safe_std(revocation),
                "full1024_eer_mean": safe_mean(full),
                "full1024_eer_std": safe_std(full),
                "pass_improves_A_best_rate": safe_mean([float(bool(row["pass_improves_A_best"])) for row in subset]),
                "pass_improves_train_confidence_mean_rate": safe_mean(
                    [float(bool(row["pass_improves_train_confidence_mean"])) for row in subset]
                ),
                "pass_strong_deploy_rate": safe_mean([float(bool(row["pass_strong_deploy"])) for row in subset]),
                "pass_overall_rate": safe_mean([float(bool(row["pass_overall"])) for row in subset]),
            }
        )
    return output


def build_control_distribution_audit(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for control_type in ("random", "shuffled"):
        control_rows = [
            row
            for row in rows
            if (control_type == "random" and row["is_random_control"]) or (control_type == "shuffled" and row["is_shuffled_control"])
        ]
        etas = sorted({row["eta"] for row in control_rows})
        for eta in etas:
            for seed_prefix in sorted({row["seed_prefix"] for row in control_rows if row["eta"] == eta}):
                for eval_scope_group in ("core_window", "large_30", "large_50"):
                    subset = [
                        row
                        for row in control_rows
                        if row["eta"] == eta and row["seed_prefix"] == seed_prefix and row["eval_scope_group"] == eval_scope_group
                    ]
                    if not subset:
                        continue
                    grouped: dict[str, dict[str, Any]] = {}
                    for row in subset:
                        grouped.setdefault(row["group_name"], row)
                    items: list[dict[str, Any]] = []
                    for group_name, row in sorted(grouped.items()):
                        if eval_scope_group == "core_window":
                            score = summarize_group(rows, group_name, seed_prefix=seed_prefix)["core_mean_stolen"]
                        else:
                            score = float(row["stolen_key_eer"])
                        if score is None:
                            continue
                        seed_value = row["random_reliability_seed"] if control_type == "random" else row["shuffle_seed"]
                        items.append(
                            {
                                "seed": seed_value,
                                "score": float(score),
                                "unknown_key_eer": float(row["unknown_key_eer"]),
                                "revocation": float(row["revocation_unlinkability"]),
                                "pass_full1024_unchanged": bool(row["pass_full1024_unchanged"]),
                            }
                        )
                    if not items:
                        continue

                    r7_score = summarize_control_scope(rows, R7_GROUP, seed_prefix=seed_prefix, eval_scope_group=eval_scope_group)
                    scores = [item["score"] for item in items]
                    dist = summarize_distribution(scores)
                    better_than_r7 = [item for item in items if r7_score is not None and item["score"] < float(r7_score) - 1e-12]
                    strong_deploy = [
                        item
                        for item in items
                        if item["score"] <= STRONG_DEPLOY
                        and item["unknown_key_eer"] <= UNKNOWN_GUARDRAIL
                        and item["revocation"] >= REVOCATION_GUARDRAIL
                        and item["pass_full1024_unchanged"]
                    ]
                    below_073 = [item for item in items if item["score"] <= VERY_STRONG_DEPLOY]
                    best_item = min(items, key=lambda item: item["score"])
                    worst_item = max(items, key=lambda item: item["score"])
                    output.append(
                        {
                            "control_type": control_type,
                            "eta": eta,
                            "seed_prefix": seed_prefix,
                            "eval_scope_group": eval_scope_group,
                            "num_seeds": len(items),
                            **dist,
                            "num_better_than_R7": len(better_than_r7),
                            "rate_better_than_R7": float(len(better_than_r7) / float(len(items))),
                            "num_strong_deploy": len(strong_deploy),
                            "rate_strong_deploy": float(len(strong_deploy) / float(len(items))),
                            "num_below_073": len(below_073),
                            "rate_below_073": float(len(below_073) / float(len(items))),
                            "best_seed": best_item["seed"],
                            "best_seed_score": best_item["score"],
                            "worst_seed": worst_item["seed"],
                            "worst_seed_score": worst_item["score"],
                            "R7_score_same_scope": r7_score,
                            "R7_percentile_among_controls": None
                            if r7_score is None
                            else percentile_against_controls(float(r7_score), scores),
                        }
                    )
    return output


def build_prefix_stability_report(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    methods = [
        (R7_GROUP, "R7_confidence_stability_hybrid"),
        (A_GROUP, "A_best"),
        (CONF_GROUP, "train_confidence_mean"),
        (B0_GROUP, "random_baseline"),
    ]
    output: list[dict[str, Any]] = []
    for group_name, label in methods:
        stability_ref = summarize_group(rows, group_name, seed_prefix="stability")
        stability_large100 = stability_ref["large_100_stolen"]
        for seed_prefix in SEED_PREFIXES:
            summary = summarize_group(rows, group_name, seed_prefix=seed_prefix)
            large100 = summary["large_100_stolen"]
            delta = None
            if large100 is not None and stability_large100 is not None:
                delta = float(large100 - stability_large100)
            pass_strong = bool(
                large100 is not None
                and large100 <= STRONG_DEPLOY
                and summary["unknown_key_eer"] is not None
                and summary["revocation_unlinkability"] is not None
                and float(summary["unknown_key_eer"]) <= UNKNOWN_GUARDRAIL
                and float(summary["revocation_unlinkability"]) >= REVOCATION_GUARDRAIL
            )
            if group_name == R7_GROUP:
                if large100 is None:
                    status = "missing"
                elif float(large100) <= STRONG_DEPLOY:
                    status = "stable"
                elif float(large100) <= UNSTABLE_PREFIX_THRESHOLD:
                    status = "acceptable but prefix-sensitive"
                else:
                    status = "unstable"
            else:
                status = "reference"
            output.append(
                {
                    "method": label,
                    "seed_prefix": seed_prefix,
                    "large_30": summary["large_30_stolen"],
                    "large_50": summary["large_50_stolen"],
                    "large_100": summary["large_100_stolen"],
                    "unknown_key_eer": summary["unknown_key_eer"],
                    "revocation": summary["revocation_unlinkability"],
                    "delta_vs_stability_prefix": delta,
                    "pass_strong_deploy": pass_strong,
                    "status": status,
                }
            )
    return output


def main_findings(
    rows: list[dict[str, Any]],
    baseline: dict[str, Any],
    control_audit_rows: list[dict[str, Any]],
    prefix_report_rows: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, bool], dict[str, Any]]:
    r7_stability = summarize_group(rows, R7_GROUP, seed_prefix="stability")
    a_best = summarize_group(rows, A_GROUP, seed_prefix="stability")
    conf = summarize_group(rows, CONF_GROUP, seed_prefix="stability")
    inverted = summarize_group(rows, R7_INVERTED_GROUP, seed_prefix="stability")

    def audit_entry(control_type: str, eta: float, scope: str) -> dict[str, Any] | None:
        for row in control_audit_rows:
            if row["control_type"] == control_type and row["eta"] == eta and row["seed_prefix"] == "stability" and row["eval_scope_group"] == scope:
                return row
        return None

    random_audit = audit_entry("random", 0.08, "large_30")
    shuffled_audit = audit_entry("shuffled", 0.08, "large_30")
    random_core_audit = audit_entry("random", 0.08, "core_window")
    shuffled_core_audit = audit_entry("shuffled", 0.08, "core_window")

    r7_prefix_rows = [row for row in prefix_report_rows if row["method"] == "R7_confidence_stability_hybrid"]
    r7_large_scores = [
        value
        for row in r7_prefix_rows
        for value in (row["large_30"], row["large_50"], row["large_100"])
        if value is not None
    ]
    average_large_across_prefixes = safe_mean([float(value) for value in r7_large_scores])
    r7_prefix_stable = bool(
        all(row["large_100"] is not None and float(row["large_100"]) <= STRONG_DEPLOY for row in r7_prefix_rows)
        and average_large_across_prefixes <= STRONG_DEPLOY
    )
    r7_large100_strong = bool(
        r7_stability["large_100_stolen"] is not None
        and float(r7_stability["large_100_stolen"]) <= STRONG_DEPLOY
        and float(r7_stability["unknown_key_eer"]) <= UNKNOWN_GUARDRAIL
        and float(r7_stability["revocation_unlinkability"]) >= REVOCATION_GUARDRAIL
    )
    inverted_degrades = bool(
        inverted["large_30_stolen"] is not None
        and r7_stability["large_30_stolen"] is not None
        and float(inverted["large_30_stolen"]) >= float(r7_stability["large_30_stolen"]) + 0.002
        and inverted["core_mean_stolen"] is not None
        and r7_stability["core_mean_stolen"] is not None
        and float(inverted["core_mean_stolen"]) >= float(r7_stability["core_mean_stolen"]) + 0.002
    )

    selected_large30 = r7_stability["large_30_row"]
    a_large30 = a_best["large_30_row"]
    semantics_supported = bool(
        random_audit is not None
        and shuffled_audit is not None
        and random_core_audit is not None
        and shuffled_core_audit is not None
        and r7_stability["core_std_stolen"] is not None
        and float(r7_stability["core_std_stolen"]) < float(random_core_audit["std"])
        and float(r7_stability["core_std_stolen"]) < float(shuffled_core_audit["std"])
        and float(r7_stability["large_30_stolen"]) < float(random_audit["mean"])
        and float(r7_stability["large_30_stolen"]) < float(random_audit["median"])
        and float(r7_stability["large_30_stolen"]) < float(shuffled_audit["mean"])
        and float(r7_stability["large_30_stolen"]) < float(shuffled_audit["median"])
        and inverted_degrades
        and selected_large30 is not None
        and a_large30 is not None
        and float(selected_large30["selected_train_genuine_flip_mean"]) < float(a_large30["selected_train_genuine_flip_mean"])
        and float(selected_large30["selected_train_confidence_mean"]) >= float(a_large30["selected_train_confidence_mean"])
    )

    random_good_tail = bool(
        random_audit is not None
        and float(random_audit["mean"]) > float(r7_stability["large_30_stolen"])
        and float(random_audit["median"]) > float(r7_stability["large_30_stolen"])
        and int(random_audit["num_better_than_R7"]) > 0
        and float(random_audit["rate_better_than_R7"]) <= 0.10
    )
    shuffled_good_tail = bool(
        shuffled_audit is not None
        and float(shuffled_audit["mean"]) > float(r7_stability["large_30_stolen"])
        and float(shuffled_audit["median"]) > float(r7_stability["large_30_stolen"])
        and int(shuffled_audit["num_better_than_R7"]) > 0
        and float(shuffled_audit["rate_better_than_R7"]) <= 0.10
    )

    final_validated = bool(
        baseline["baseline_reproduced"]
        and r7_large100_strong
        and r7_prefix_stable
        and random_audit is not None
        and shuffled_audit is not None
        and float(r7_stability["large_30_stolen"]) < float(random_audit["mean"])
        and float(r7_stability["large_30_stolen"]) < float(random_audit["median"])
        and float(r7_stability["large_30_stolen"]) < float(shuffled_audit["mean"])
        and float(r7_stability["large_30_stolen"]) < float(shuffled_audit["median"])
        and inverted_degrades
    )

    if final_validated:
        recommendation = {
            "primary": "Deploy-Refine",
            "reason": "R7 passed large_100 and prefix stability while beating random/shuffled mean and median.",
        }
    elif r7_large100_strong and not semantics_supported:
        recommendation = {
            "primary": "Structural-Prior",
            "reason": "R7 is deploy-strong on metrics, but control semantics still need to be cleaner.",
        }
    else:
        recommendation = {
            "primary": "RawBinary-TailImprove",
            "reason": "R7 is not stable enough across prefixes or still loses too much to control-side good tails.",
        }

    decision_flags = {
        "baseline_reproduced": bool(baseline["baseline_reproduced"]),
        "R7_reproduced": bool(
            baseline[R7_GROUP]["core_reproduced"] and baseline[R7_GROUP].get("large_30_reproduced", False)
        ),
        "R7_large100_strong_deploy": r7_large100_strong,
        "R7_prefix_stable": r7_prefix_stable,
        "R7_unknown_guardrail_passed": bool(float(r7_stability["unknown_key_eer"]) <= UNKNOWN_GUARDRAIL),
        "R7_revocation_guardrail_passed": bool(float(r7_stability["revocation_unlinkability"]) >= REVOCATION_GUARDRAIL),
        "R7_better_than_random_control_mean": bool(
            random_audit is not None and float(r7_stability["large_30_stolen"]) < float(random_audit["mean"])
        ),
        "R7_better_than_random_control_median": bool(
            random_audit is not None and float(r7_stability["large_30_stolen"]) < float(random_audit["median"])
        ),
        "R7_better_than_shuffled_control_mean": bool(
            shuffled_audit is not None and float(r7_stability["large_30_stolen"]) < float(shuffled_audit["mean"])
        ),
        "R7_better_than_shuffled_control_median": bool(
            shuffled_audit is not None and float(r7_stability["large_30_stolen"]) < float(shuffled_audit["median"])
        ),
        "random_good_tail_detected": random_good_tail,
        "shuffled_good_tail_detected": shuffled_good_tail,
        "inverted_degrades": inverted_degrades,
        "reliability_semantics_supported": semantics_supported,
        "final_deploy_candidate_validated": final_validated,
        "recommend_deploy_refine": recommendation["primary"] == "Deploy-Refine",
        "recommend_structural_prior": recommendation["primary"] == "Structural-Prior",
        "recommend_raw_binary_tail_improve": recommendation["primary"] == "RawBinary-TailImprove",
    }

    key_findings = {
        "q1_baseline_reproduced": bool(baseline["baseline_reproduced"]),
        "q2_R7_reproduced": {
            "core_actual": baseline[R7_GROUP]["core_actual"],
            "core_target": baseline[R7_GROUP]["core_target"],
            "large_30_actual": baseline[R7_GROUP]["large_30_actual"],
            "large_30_target": baseline[R7_GROUP]["large_30_target"],
        },
        "q3_R7_large_50_large_100": {
            "large_50": r7_stability["large_50_stolen"],
            "large_100": r7_stability["large_100_stolen"],
        },
        "q4_R7_alt_prefix_stability": [
            row for row in prefix_report_rows if row["method"] == "R7_confidence_stability_hybrid"
        ],
        "q5_R7_still_strong_deploy": r7_large100_strong and r7_prefix_stable,
        "q6_random_controls_distribution_large30": random_audit,
        "q7_shuffled_controls_distribution_large30": shuffled_audit,
        "q8_R7_percentile_among_random_controls": None if random_audit is None else random_audit["R7_percentile_among_controls"],
        "q9_R7_percentile_among_shuffled_controls": None if shuffled_audit is None else shuffled_audit["R7_percentile_among_controls"],
        "q10_good_seed_tail_only": {
            "random_good_tail_detected": random_good_tail,
            "shuffled_good_tail_detected": shuffled_good_tail,
        },
        "q11_inverted_R7_degrades": {
            "core_mean": inverted["core_mean_stolen"],
            "large_30": inverted["large_30_stolen"],
            "delta_large_30": None
            if inverted["large_30_stolen"] is None or r7_stability["large_30_stolen"] is None
            else float(inverted["large_30_stolen"] - r7_stability["large_30_stolen"]),
        },
        "q12_R7_selected_bits_low_flip_high_stability": {
            "R7_selected_train_genuine_flip_mean": None if selected_large30 is None else selected_large30["selected_train_genuine_flip_mean"],
            "A_best_selected_train_genuine_flip_mean": None if a_large30 is None else a_large30["selected_train_genuine_flip_mean"],
            "R7_selected_train_confidence_mean": None if selected_large30 is None else selected_large30["selected_train_confidence_mean"],
            "A_best_selected_train_confidence_mean": None if a_large30 is None else a_large30["selected_train_confidence_mean"],
        },
        "q13_can_upgrade_R7_to_formal_deploy_candidate": final_validated,
        "q14_next_step": recommendation["primary"],
    }
    return key_findings, decision_flags, recommendation


def print_terminal_report(
    rows: list[dict[str, Any]],
    control_audit_rows: list[dict[str, Any]],
    prefix_report_rows: list[dict[str, Any]],
    decision_flags: dict[str, bool],
    recommendation: dict[str, Any],
) -> None:
    r7 = summarize_group(rows, R7_GROUP, seed_prefix="stability")
    baseline_names = [B0_GROUP, B1_GROUP, A_GROUP, CONST_GROUP, CONF_GROUP]
    print("\n新增文件列表:", flush=True)
    for path in list_files(ROOT):
        print(f"  {path}", flush=True)

    print("\nbaseline reproduction:", flush=True)
    for group_name in baseline_names:
        summary = summarize_group(rows, group_name, seed_prefix="stability")
        large30 = summary["large_30_stolen"]
        large_text = "n/a" if large30 is None else f"{large30:.6f}"
        print(f"  {group_name}: core={summary['core_mean_stolen']:.6f} large_30={large_text}", flush=True)

    print("\nR7 reference result:", flush=True)
    print(
        f"  core={r7['core_mean_stolen']:.6f} large_30={r7['large_30_stolen']:.6f} "
        f"unknown={r7['unknown_key_eer']:.6f} revocation={r7['revocation_unlinkability']:.6f}",
        flush=True,
    )

    print("\nR7 large_50 / large_100:", flush=True)
    print(f"  large_50={r7['large_50_stolen']:.6f} large_100={r7['large_100_stolen']:.6f}", flush=True)

    print("\nR7 prefix stability:", flush=True)
    for row in prefix_report_rows:
        if row["method"] != "R7_confidence_stability_hybrid":
            continue
        print(
            f"  {row['seed_prefix']}: large_30={row['large_30']:.6f} large_50={row['large_50']:.6f} "
            f"large_100={row['large_100']:.6f} status={row['status']}",
            flush=True,
        )

    print("\nrandom control distribution:", flush=True)
    for row in control_audit_rows:
        if row["control_type"] == "random" and row["eta"] == 0.08 and row["seed_prefix"] == "stability" and row["eval_scope_group"] == "large_30":
            print(
                f"  large_30 mean={row['mean']:.6f} median={row['median']:.6f} best={row['best_seed']}:{row['best_seed_score']:.6f}",
                flush=True,
            )

    print("\nshuffled control distribution:", flush=True)
    for row in control_audit_rows:
        if row["control_type"] == "shuffled" and row["eta"] == 0.08 and row["seed_prefix"] == "stability" and row["eval_scope_group"] == "large_30":
            print(
                f"  large_30 mean={row['mean']:.6f} median={row['median']:.6f} best={row['best_seed']}:{row['best_seed_score']:.6f}",
                flush=True,
            )

    inverted = summarize_group(rows, R7_INVERTED_GROUP, seed_prefix="stability")
    print("\ninverted control result:", flush=True)
    print(f"  core={inverted['core_mean_stolen']:.6f} large_30={inverted['large_30_stolen']:.6f}", flush=True)

    print("\nR7 percentile among random/shuffled controls:", flush=True)
    for row in control_audit_rows:
        if row["seed_prefix"] != "stability" or row["eval_scope_group"] != "large_30" or row["eta"] != 0.08:
            continue
        if row["control_type"] in {"random", "shuffled"}:
            print(f"  {row['control_type']}: percentile={row['R7_percentile_among_controls']:.4f}", flush=True)

    print("\nR7 是否 strong deploy:", flush=True)
    print(f"  {decision_flags['R7_large100_strong_deploy']}", flush=True)

    print("\nR7 是否 validated final deploy candidate:", flush=True)
    print(f"  {decision_flags['final_deploy_candidate_validated']}", flush=True)

    print("\n下一步建议:", flush=True)
    print(f"  {recommendation['primary']}", flush=True)

    print("\n一句话结论:", flush=True)
    print(
        f"  R7 large_100={r7['large_100_stolen']:.6f}, prefix_stable={decision_flags['R7_prefix_stable']}, "
        f"validated={decision_flags['final_deploy_candidate_validated']}, next={recommendation['primary']}",
        flush=True,
    )


def write_readme() -> None:
    write_text(
        ROOT,
        README_PATH,
        """# Reliability-Validation-Stability

本实验是 `Reliability-Redesign` 之后，对当前主候选 `R7 confidence + genuine stability hybrid` 的稳定性验证。

核心约束：

1. 当前主候选是 `R7_confidence_stability_hybrid_w0p3_0p7_eta0p08`。
2. 本轮固定使用 `stable_fixed_rank`。
3. reliability 必须只从 `train embedding` 统计。
4. `random / shuffled / inverted` 只是 control，不是 deploy 方案。
5. 本轮不训练、不改 raw embedding、不改 raw binary、不做 confidence gate。
6. 目标是判断 `R7` 是否可以升级为正式 deploy 主候选。
7. 最终结论必须区分：
   - performance best
   - deploy allowed
   - stability across seeds / prefixes
   - reliability semantic supported
   - next step: `Deploy-Refine` / `Structural-Prior` / `RawBinary-TailImprove`
""",
    )


def main() -> None:
    ensure_dirs(ROOT, CONFIG_DIR, CACHE_DIR, RESULT_DIR, GROUP_CACHE_DIR)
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
    }

    full_metrics = B.compute_full1024_metrics(test_source)
    if abs(float(full_metrics["full1024_eer"]) - FULL1024_REFERENCE) > FULL1024_TOL:
        raise RuntimeError(
            f"full1024 EER changed: {full_metrics['full1024_eer']} vs reference {FULL1024_REFERENCE}"
        )

    settings = build_settings()
    configs, r7_array = build_configs(train_arrays, dim=test_source.dim)
    reference_order = [A_GROUP, CONF_GROUP, R7_GROUP]
    config_map = {config["group_name"]: config for config in configs}

    rows: list[dict[str, Any]] = []
    reference_rows: dict[tuple[str, str], dict[str, Any]] = {}
    reference_bundles: dict[tuple[str, str], dict[str, Any]] = {}

    for group_name in reference_order:
        config = config_map[group_name]
        cache_path = group_cache_path(group_name)
        cached = load_pickle(ROOT, cache_path)
        if cached is not None:
            group_rows = list(cached["rows"])
            stored = dict(cached["bundles"])
            print(f"loaded cache for {group_name}: {cache_path}", flush=True)
        else:
            group_rows, stored = evaluate_config_rows(
                test_source,
                full_metrics,
                config,
                settings,
                profile_rows,
                pair_audit,
                reference_rows={},
                reference_bundles={},
                store_reference_bundle=True,
            )
            save_pickle(ROOT, cache_path, {"rows": group_rows, "bundles": stored})
            print(f"saved cache for {group_name}: {cache_path}", flush=True)
        rows.extend(group_rows)
        for row in group_rows:
            reference_rows[(row["group_name"], row["setting_key"])] = row
        reference_bundles.update(stored)

    for row in rows:
        bundle = reference_bundles[(row["group_name"], row["setting_key"])]
        attach_reference_fields(row, bundle, reference_rows, reference_bundles)

    for group_name, config in config_map.items():
        if group_name in set(reference_order):
            continue
        cache_path = group_cache_path(group_name)
        cached = load_pickle(ROOT, cache_path)
        if cached is not None:
            group_rows = list(cached["rows"])
            print(f"loaded cache for {group_name}: {cache_path}", flush=True)
        else:
            group_rows, _ = evaluate_config_rows(
                test_source,
                full_metrics,
                config,
                settings,
                profile_rows,
                pair_audit,
                reference_rows=reference_rows,
                reference_bundles=reference_bundles,
                store_reference_bundle=False,
            )
            save_pickle(ROOT, cache_path, {"rows": group_rows})
            print(f"saved cache for {group_name}: {cache_path}", flush=True)
        rows.extend(group_rows)

    apply_pass_flags(rows)
    aggregate_rows = build_aggregate_rows(rows)
    control_audit_rows = build_control_distribution_audit(rows)
    prefix_report_rows = build_prefix_stability_report(rows)
    baseline = build_baseline_reproduction(rows)
    key_findings, decision_flags, recommendation = main_findings(
        rows,
        baseline,
        control_audit_rows,
        prefix_report_rows,
    )

    r7_best_payload = {
        "group_name": R7_GROUP,
        "reliability_source": "R7_confidence_stability_hybrid",
        "hybrid_weights": "0p3_0p7",
        "eta": 0.08,
        "stability_prefix_summary": summarize_group(rows, R7_GROUP, seed_prefix="stability"),
        "decision_flags": decision_flags,
    }

    random_distribution = [
        row for row in control_audit_rows if row["control_type"] == "random" and row["eta"] == 0.08 and row["seed_prefix"] == "stability"
    ]
    shuffled_distribution = [
        row for row in control_audit_rows if row["control_type"] == "shuffled" and row["eta"] == 0.08 and row["seed_prefix"] == "stability"
    ]

    summary_payload = {
        "config": {
            "mode_line": MODE_LINE,
            "base_embedding_name": BASE_NAME,
            "map_type": MAP_TYPE,
            "order": ORDER,
            "burn_in": BURN_IN,
            "G": G_BITS,
            "combine_mode": COMBINE_MODE,
            "confidence_power": CONFIDENCE_POWER,
            "seed_prefixes": SEED_PREFIXES,
            "core_window_offsets": CORE_WINDOW_OFFSETS,
            "skipped_items": OPTIONAL_SKIPPED,
        },
        "input_embeddings": {
            "test_embeddings": str(test_path),
            "train_embeddings": str(train_path),
            "raw_binary_rule": "embedding >= 0",
            "raw_confidence_rule": "abs(embedding)",
        },
        "baseline_reproduction": baseline,
        "R7_candidate_reference": summarize_group(rows, R7_GROUP, seed_prefix="stability"),
        "R7_large_seed_stability": {
            "large_50": summarize_group(rows, R7_GROUP, seed_prefix="stability")["large_50_stolen"],
            "large_100": summarize_group(rows, R7_GROUP, seed_prefix="stability")["large_100_stolen"],
        },
        "R7_prefix_stability": [row for row in prefix_report_rows if row["method"] == "R7_confidence_stability_hybrid"],
        "random_control_distribution": random_distribution,
        "shuffled_control_distribution": shuffled_distribution,
        "inverted_control": summarize_group(rows, R7_INVERTED_GROUP, seed_prefix="stability"),
        "aggregate": aggregate_rows,
        "control_distribution_audit": control_audit_rows,
        "prefix_stability_report": prefix_report_rows,
        "decision_flags": decision_flags,
        "key_findings": key_findings,
        "recommendation": recommendation,
        "new_files": list_files(ROOT),
    }

    config_payload = {
        "mode_line": MODE_LINE,
        "full1024_reference": FULL1024_REFERENCE,
        "strong_deploy_threshold": STRONG_DEPLOY,
        "very_strong_threshold": VERY_STRONG_DEPLOY,
        "unknown_guardrail": UNKNOWN_GUARDRAIL,
        "revocation_guardrail": REVOCATION_GUARDRAIL,
        "pair_sampling_seed": PAIR_SAMPLE_SEED,
        "random_control_seed_count": len(RANDOM_CONTROL_SEEDS),
        "shuffle_control_seed_count": len(SHUFFLE_CONTROL_SEEDS),
        "optional_skipped": OPTIONAL_SKIPPED,
    }

    write_json(ROOT, CONFIG_JSON, config_payload)
    write_csv(ROOT, SUMMARY_CSV, rows, SUMMARY_FIELDS + ["control_type", "setting_key"])
    write_json(ROOT, SUMMARY_JSON, summary_payload)
    write_csv(ROOT, AGG_CSV, aggregate_rows, AGG_FIELDS)
    write_json(ROOT, AGG_JSON, {"rows": aggregate_rows})
    write_csv(ROOT, CONTROL_AUDIT_CSV, control_audit_rows, CONTROL_AUDIT_FIELDS)
    write_json(ROOT, CONTROL_AUDIT_JSON, {"rows": control_audit_rows})
    write_csv(ROOT, PREFIX_REPORT_CSV, prefix_report_rows, PREFIX_REPORT_FIELDS)
    write_json(ROOT, PREFIX_REPORT_JSON, {"rows": prefix_report_rows})
    write_json(ROOT, BEST_JSON, r7_best_payload)

    print_terminal_report(rows, control_audit_rows, prefix_report_rows, decision_flags, recommendation)


if __name__ == "__main__":
    main()

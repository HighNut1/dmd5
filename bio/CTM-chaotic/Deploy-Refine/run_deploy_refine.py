from __future__ import annotations

import json
import math
import os
import sys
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

from deploy_refine_utils import (
    apply_common_pass_flags,
    compute_bit_quality_profile,
    config_signature,
    constant_reliability,
    ensure_dirs,
    evaluate_config_rows,
    group_cache_path,
    import_b_core,
    inverted_reliability,
    json_safe,
    list_files,
    load_pickle,
    make_setting,
    merge_train_test_profiles,
    percentile_against_controls,
    random_reliability,
    read_csv_rows,
    row_setting_key,
    safe_mean,
    safe_quantile,
    safe_std,
    save_pickle,
    setting_key,
    shuffled_reliability,
    summarize_distribution,
    summarize_group,
    write_csv,
    write_json,
    write_text,
)
from reliability_metrics_utils import arrays_from_profile, build_reliability_vector, tag_float
from reliability_selector_utils import make_config


ROOT = LOCAL_ROOT
CONFIG_DIR = ROOT / "configs"
CACHE_DIR = ROOT / "cache"
RESULT_DIR = ROOT / "results"
GROUP_CACHE_DIR = CACHE_DIR / "group_cache"
PROFILE_CACHE = CACHE_DIR / "profile_cache.pkl"
CONFIG_JSON = CONFIG_DIR / "deploy_refine_config.json"
README_PATH = ROOT / "README_Deploy_Refine.md"

SUMMARY_CSV = RESULT_DIR / "deploy_refine_summary.csv"
SUMMARY_JSON = RESULT_DIR / "deploy_refine_summary.json"
AGG_CSV = RESULT_DIR / "deploy_refine_aggregate.csv"
AGG_JSON = RESULT_DIR / "deploy_refine_aggregate.json"
TOP_CSV = RESULT_DIR / "top_candidates.csv"
TOP_JSON = RESULT_DIR / "top_candidates.json"
FINAL_STABILITY_CSV = RESULT_DIR / "final_candidate_stability.csv"
FINAL_STABILITY_JSON = RESULT_DIR / "final_candidate_stability.json"
CONTROL_AUDIT_CSV = RESULT_DIR / "control_audit.csv"
CONTROL_AUDIT_JSON = RESULT_DIR / "control_audit.json"
BEST_JSON = RESULT_DIR / "best_deploy_refined_candidate.json"

BIO_ROOT = Path("/root/autodl-tmp/cui/bio")
V2_ROOT = BIO_ROOT / "chaotic_system_cui_3_v2_KC-NCT-improve"
V1_ROOT = BIO_ROOT / "chaotic_system_cui_3_v1_Protocol-aware-stolen-hard-mining"
B_CORE_PATH = BIO_ROOT / "CTM-chaotic" / "B" / "run_ctm_chaotic_B.py"
OLD_PREFIX_REPORT = BIO_ROOT / "CTM-chaotic" / "Reliability-Validation-Stability" / "results" / "prefix_stability_report.csv"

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
    "CTM-CHAOTIC-DEPLOY-REFINE MODE: R7-centered deploy refinement; fixed rank fusion only; "
    "no training; raw embedding and raw binary will not be modified."
)

BASE_NAME = "iter2_mix_embedding"
FIX_MODE = "stable_fixed_rank"
MAP_TYPE = "chebyshev"
ORDER = 5
BURN_IN = 100
G_BITS = 768
COMBINE_MODE = "rank_fusion"
CONFIDENCE_POWER = 2.0
NORMALIZE_METHOD = "rank_percentile"

SEED_PREFIXES = ["stability", "stability_alt1", "stability_alt2", "stability_alt3"]
CORE_WINDOW_OFFSETS = [0, 10, 20, 30]

FULL1024_REFERENCE = 0.07816091954022988
FULL1024_TOL = 1e-12
REPRO_TOL = 5e-4
STRONG_DEPLOY = 0.0755
VERY_STRONG_DEPLOY = 0.0730
EXCELLENT_DEPLOY = 0.0725
UNKNOWN_GUARDRAIL = 0.001
REVOCATION_GUARDRAIL = 0.396
R7_REFERENCE_LARGE100 = 0.07398357963875206

MAX_GENUINE_PAIRS_PER_USER = None
MAX_IMPOSTOR_PAIRS = 200000
PAIR_SAMPLE_SEED = 20260504

A_GROUP = "B2_A_best_pure_chaos"
CONST_GROUP = "B3_constant_fixed"
CONF_GROUP = "B4_train_confidence_mean_fixed"
R7_GROUP = "B5_R7_original"
RANDOM_GROUP = "B0_random_baseline"
PRNG_GROUP = "B1_PRNG_control"

WEIGHT_GRID = [(0.10, 0.90), (0.20, 0.80), (0.25, 0.75), (0.30, 0.70), (0.35, 0.65), (0.40, 0.60), (0.50, 0.50)]
ETA_GRID = [0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10, 0.12]
G_GRID = [512, 640, 704, 768, 832, 896, 1024]
ORDER_GRID = [4, 5, 6]
BURN_IN_GRID = [100, 200, 500]

SHUFFLE_CONTROL_SEEDS = [0, 1, 2, 3, 4, 5, 10, 20, 30, 40, 50]
RANDOM_CONTROL_SEEDS = [0, 1, 2, 3, 4, 5, 10, 20, 30, 37, 40, 50, 100, 20260504]

SUMMARY_FIELDS = [
    "group_name",
    "stage",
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
    "reliability_formula",
    "normalize_method",
    "w_conf",
    "w_stab",
    "eta",
    "G",
    "map_type",
    "order",
    "burn_in",
    "random_reliability_seed",
    "shuffle_seed",
    "inverted",
    "combine_mode",
    "is_reference",
    "is_weight_refine",
    "is_eta_refine",
    "is_G_refine",
    "is_chaos_refine",
    "is_final_candidate",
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
    "selected_overlap_with_R7_original",
    "selected_overlap_with_final_candidate",
    "delta_stolen_vs_A_best",
    "delta_stolen_vs_train_confidence_mean",
    "delta_stolen_vs_R7_original",
    "delta_stolen_vs_best_refined_candidate",
    "pass_full1024_unchanged",
    "pass_unknown_guardrail",
    "pass_revocation_guardrail",
    "pass_strong_deploy",
    "pass_improves_R7",
    "pass_final_stability",
    "pass_inverted_degrades",
    "pass_control_mean_guardrail",
    "pass_overall",
    "status",
    "notes",
    "control_type",
]

AGG_FIELDS = [
    "stage",
    "group_name",
    "w_conf",
    "w_stab",
    "eta",
    "G",
    "order",
    "burn_in",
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
    "selected_train_genuine_flip_mean",
    "selected_train_confidence_mean",
    "selected_stable_discriminative_score_mean",
    "pass_improves_R7_rate",
    "pass_strong_deploy_rate",
    "pass_overall_rate",
]

TOP_FIELDS = [
    "rank",
    "stage",
    "group_name",
    "w_conf",
    "w_stab",
    "eta",
    "G",
    "order",
    "burn_in",
    "core",
    "large_30",
    "large_50",
    "large_100",
    "unknown",
    "revocation",
    "full1024_eer",
    "delta_vs_R7_large100",
    "pass_guardrails",
    "reason_selected",
    "next_action",
]

FINAL_STABILITY_FIELDS = [
    "candidate_name",
    "seed_prefix",
    "large_30",
    "large_50",
    "large_100",
    "unknown_key_eer",
    "revocation",
    "full1024_eer",
    "delta_vs_R7_same_prefix",
    "delta_vs_train_confidence_mean_same_prefix",
    "delta_vs_A_best_same_prefix",
    "pass_strong_deploy",
    "pass_improves_R7",
    "status",
]

CONTROL_AUDIT_FIELDS = [
    "candidate_name",
    "control_type",
    "eval_scope_group",
    "num_controls",
    "mean",
    "std",
    "min",
    "max",
    "median",
    "p10",
    "p25",
    "p75",
    "p90",
    "num_better_than_candidate",
    "rate_better_than_candidate",
    "best_control_seed",
    "best_control_score",
    "candidate_score",
    "candidate_percentile",
    "interpretation",
]


def weights_tag(w_conf: float, w_stab: float) -> str:
    return f"{tag_float(w_conf)}_{tag_float(w_stab)}"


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


def build_settings(
    *,
    core_prefixes: tuple[str, ...] = (),
    large_prefixes: tuple[str, ...] = (),
    large_scope_groups: tuple[str, ...] = (),
) -> list[dict[str, Any]]:
    settings: list[dict[str, Any]] = []
    for prefix in core_prefixes:
        for offset in CORE_WINDOW_OFFSETS:
            settings.append(
                make_setting(
                    "core_window",
                    f"window_{offset}_{offset + 9}",
                    "core_window",
                    prefix,
                    list(range(offset, offset + 10)),
                )
            )
    for prefix in large_prefixes:
        if "large_30" in large_scope_groups:
            settings.append(make_setting("large_seed", "large_30", "large_30", prefix, list(range(30))))
        if "large_50" in large_scope_groups:
            settings.append(make_setting("large_seed", "large_50", "large_50", prefix, list(range(50))))
        if "large_100" in large_scope_groups:
            settings.append(make_setting("large_seed", "large_100", "large_100", prefix, list(range(100))))
    return settings


def make_eval_config(
    group_name: str,
    experiment_family: str,
    selector_type: str,
    notes: str,
    *,
    reliability_source: str = "",
    reliability_formula: str = "",
    reliability_array: np.ndarray | None = None,
    w_conf: float | None = None,
    w_stab: float | None = None,
    eta: float | None = None,
    G: int = G_BITS,
    map_type: str = MAP_TYPE,
    order: int = ORDER,
    burn_in: int = BURN_IN,
    random_reliability_seed: int | None = None,
    shuffle_seed: int | None = None,
    inverted: bool = False,
    stage: str = "",
    is_reference: bool = False,
    is_weight_refine: bool = False,
    is_eta_refine: bool = False,
    is_G_refine: bool = False,
    is_chaos_refine: bool = False,
    is_final_candidate: bool = False,
    is_control: bool = False,
    is_random_control: bool = False,
    is_shuffled_control: bool = False,
    is_inverted_control: bool = False,
    deploy_allowed: bool = False,
    diagnostic_only: bool = False,
    core_prefixes: tuple[str, ...] = (),
    large_prefixes: tuple[str, ...] = (),
    large_scope_groups: tuple[str, ...] = (),
) -> dict[str, Any]:
    config = make_config(
        group_name,
        experiment_family,
        selector_type,
        notes,
        reliability_source=reliability_source,
        reliability_mode=reliability_source,
        reliability_formula=reliability_formula,
        normalize_method=NORMALIZE_METHOD,
        hybrid_weights=None if w_conf is None or w_stab is None else (w_conf, w_stab),
        reliability_array=reliability_array,
        random_reliability_seed=random_reliability_seed,
        shuffle_seed=shuffle_seed,
        inverted=inverted,
        eta=eta,
        map_type=map_type,
        combine_mode=COMBINE_MODE if selector_type == "confidence_chaos" else "",
        order=order,
        burn_in=burn_in,
        G=G,
        is_baseline=False,
        is_reliability_redesign=False,
        is_control=is_control,
        is_random_control=is_random_control,
        is_shuffled_control=is_shuffled_control,
        is_inverted_control=is_inverted_control,
        deploy_allowed=deploy_allowed,
        diagnostic_only=diagnostic_only,
    )
    config.update(
        {
            "stage": stage,
            "w_conf": None if w_conf is None else float(w_conf),
            "w_stab": None if w_stab is None else float(w_stab),
            "is_reference": bool(is_reference),
            "is_weight_refine": bool(is_weight_refine),
            "is_eta_refine": bool(is_eta_refine),
            "is_G_refine": bool(is_G_refine),
            "is_chaos_refine": bool(is_chaos_refine),
            "is_final_candidate": bool(is_final_candidate),
            "core_prefixes": tuple(core_prefixes),
            "large_prefixes": tuple(large_prefixes),
            "large_scope_groups": tuple(large_scope_groups),
        }
    )
    return config


def upsert_rows(rows_by_key: dict[tuple[str, str], dict[str, Any]], rows: list[dict[str, Any]]) -> None:
    for row in rows:
        rows_by_key[(row["group_name"], row["setting_key"])] = row


def sorted_rows(rows_by_key: dict[tuple[str, str], dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(
        rows_by_key.values(),
        key=lambda row: (
            str(row["group_name"]),
            str(row["seed_prefix"]),
            0 if row["eval_scope_group"] == "core_window" else 1 if row["eval_scope_group"] == "large_30" else 2 if row["eval_scope_group"] == "large_50" else 3,
            int(row["ctm_seed_offset"]),
        ),
    )


def load_old_prefix_reference() -> dict[tuple[str, str], dict[str, Any]]:
    rows = read_csv_rows(OLD_PREFIX_REPORT)
    lookup: dict[tuple[str, str], dict[str, Any]] = {}
    for row in rows:
        key = (str(row["method"]), str(row["seed_prefix"]))
        lookup[key] = {
            "large_30": float(row["large_30"]),
            "large_50": float(row["large_50"]),
            "large_100": float(row["large_100"]),
            "unknown_key_eer": float(row["unknown_key_eer"]),
            "revocation": float(row["revocation"]),
        }
    return lookup


def refresh_group_flags(rows_by_key: dict[tuple[str, str], dict[str, Any]], group_names: list[str], field: str, value: bool) -> None:
    target = set(group_names)
    for (group_name, _), row in rows_by_key.items():
        if group_name in target:
            row[field] = bool(value)


def evaluate_or_load_group(
    B: Any,
    rows_by_key: dict[tuple[str, str], dict[str, Any]],
    reference_rows: dict[tuple[str, str], dict[str, Any]],
    reference_bundles: dict[tuple[str, str], dict[str, Any]],
    source: Any,
    full_metrics: dict[str, float],
    config: dict[str, Any],
    settings: list[dict[str, Any]],
    profile_rows: list[dict[str, Any]],
    pair_audit: dict[str, Any],
    *,
    store_bundles: bool,
) -> tuple[list[dict[str, Any]], dict[tuple[str, str], dict[str, Any]]]:
    cache_path = group_cache_path(GROUP_CACHE_DIR, config["group_name"])
    cached = load_pickle(ROOT, cache_path)
    cached_rows: list[dict[str, Any]] = []
    cached_bundles: dict[tuple[str, str], dict[str, Any]] = {}
    signature = config_signature(config)

    if cached is not None:
        cached_sig = tuple(cached.get("signature", ()))
        if cached_sig != signature:
            raise RuntimeError(
                f"cache signature mismatch for {config['group_name']}: {cached_sig} vs {signature}"
            )
        cached_rows = list(cached.get("rows", []))
        cached_bundles = dict(cached.get("bundles", {}))
        print(f"loaded cache for {config['group_name']}: {cache_path}", flush=True)

    relevant_settings = [setting for setting in settings if setting["seed_prefix"] in set(config.get("core_prefixes", ())) or setting["seed_prefix"] in set(config.get("large_prefixes", ()))]
    relevant_settings = [setting for setting in relevant_settings if (
        (setting["eval_scope_group"] == "core_window" and setting["seed_prefix"] in set(config.get("core_prefixes", ())))
        or (setting["eval_scope_group"] != "core_window" and setting["seed_prefix"] in set(config.get("large_prefixes", ())) and setting["eval_scope_group"] in set(config.get("large_scope_groups", ())))
    )]
    relevant_keys = {setting_key(setting) for setting in relevant_settings}
    existing_keys = {row["setting_key"] for row in cached_rows}
    missing_settings = [setting for setting in relevant_settings if setting_key(setting) not in existing_keys]

    if missing_settings:
        new_rows, new_bundles = evaluate_config_rows(
            B,
            SUMMARY_FIELDS,
            BASE_NAME,
            FULL1024_REFERENCE,
            FULL1024_TOL,
            source,
            full_metrics,
            config,
            missing_settings,
            profile_rows,
            pair_audit,
            reference_rows=reference_rows,
            reference_bundles=reference_bundles,
            store_reference_bundle=store_bundles,
            a_group=A_GROUP,
            conf_group=CONF_GROUP,
            r7_group=R7_GROUP,
        )
        merged = {(row["group_name"], row["setting_key"]): row for row in cached_rows}
        for row in new_rows:
            merged[(row["group_name"], row["setting_key"])] = row
        cached_rows = list(merged.values())
        if store_bundles:
            cached_bundles.update(new_bundles)
        payload = {"signature": signature, "rows": cached_rows}
        if cached_bundles:
            payload["bundles"] = cached_bundles
        save_pickle(ROOT, cache_path, payload)
        print(f"saved cache for {config['group_name']}: {cache_path}", flush=True)

    selected_rows = [row for row in cached_rows if row["setting_key"] in relevant_keys]
    selected_bundles = {
        key: bundle
        for key, bundle in cached_bundles.items()
        if key[0] == config["group_name"] and key[1] in relevant_keys
    }
    upsert_rows(rows_by_key, selected_rows)
    return selected_rows, selected_bundles


def build_candidate_snapshot(rows: list[dict[str, Any]], group_name: str, seed_prefix: str = "stability") -> dict[str, Any]:
    summary = summarize_group(rows, group_name, seed_prefix=seed_prefix)
    subset = [row for row in rows if row["group_name"] == group_name and row["seed_prefix"] == seed_prefix]
    if not subset:
        raise KeyError(group_name)
    meta = subset[0]
    large_ref = summary["large_100_row"] or summary["large_50_row"] or summary["large_30_row"] or summary["core_rows"][0]
    unknown = summary["unknown_key_eer"]
    revocation = summary["revocation_unlinkability"]
    pass_guardrails = bool(
        summary["full1024_eer"] is not None
        and abs(float(summary["full1024_eer"]) - FULL1024_REFERENCE) <= FULL1024_TOL
        and unknown is not None
        and revocation is not None
        and float(unknown) <= UNKNOWN_GUARDRAIL
        and float(revocation) >= REVOCATION_GUARDRAIL
    )
    return {
        "group_name": group_name,
        "stage": meta["stage"],
        "w_conf": meta.get("w_conf"),
        "w_stab": meta.get("w_stab"),
        "eta": meta.get("eta"),
        "G": meta.get("G"),
        "order": meta.get("order"),
        "burn_in": meta.get("burn_in"),
        "core": summary["core_mean_stolen"],
        "large_30": summary["large_30_stolen"],
        "large_50": summary["large_50_stolen"],
        "large_100": summary["large_100_stolen"],
        "unknown": unknown,
        "revocation": revocation,
        "full1024_eer": summary["full1024_eer"],
        "selected_train_genuine_flip_mean": None if large_ref is None else float(large_ref["selected_train_genuine_flip_mean"]),
        "selected_train_confidence_mean": None if large_ref is None else float(large_ref["selected_train_confidence_mean"]),
        "pass_guardrails": pass_guardrails,
        "status": meta["status"],
        "notes": meta["notes"],
    }


def metric_for_rank(snapshot: dict[str, Any], primary_large100: bool = True) -> float:
    if primary_large100 and snapshot["large_100"] is not None:
        return float(snapshot["large_100"])
    if snapshot["large_50"] is not None:
        return float(snapshot["large_50"])
    if snapshot["large_30"] is not None:
        return float(snapshot["large_30"])
    return float(snapshot["core"])


def sort_stage_snapshots(
    snapshots: list[dict[str, Any]],
    *,
    prefer_g768_if_close: bool = False,
) -> list[dict[str, Any]]:
    ranked = sorted(
        snapshots,
        key=lambda snap: (
            0 if snap["large_100"] is not None else 1,
            metric_for_rank(snap, primary_large100=True),
            math.inf if snap["large_50"] is None else float(snap["large_50"]),
            math.inf if snap["large_30"] is None else float(snap["large_30"]),
            0 if snap["pass_guardrails"] else 1,
            math.inf if snap["selected_train_genuine_flip_mean"] is None else float(snap["selected_train_genuine_flip_mean"]),
            abs(float(snap["full1024_eer"]) - FULL1024_REFERENCE) if snap["full1024_eer"] is not None else math.inf,
        ),
    )
    if not prefer_g768_if_close or not ranked:
        return ranked

    best_metric = metric_for_rank(ranked[0], primary_large100=True)
    close = [snap for snap in ranked if abs(metric_for_rank(snap, primary_large100=True) - best_metric) <= 5e-5]
    if not close:
        return ranked
    preferred = sorted(close, key=lambda snap: (0 if int(snap["G"]) == 768 else 1, metric_for_rank(snap, primary_large100=True)))
    winner = preferred[0]
    if winner["group_name"] == ranked[0]["group_name"]:
        return ranked
    remaining = [snap for snap in ranked if snap["group_name"] != winner["group_name"]]
    return [winner] + remaining


def is_r7_equivalent(snapshot: dict[str, Any]) -> bool:
    return bool(
        snapshot["w_conf"] is not None
        and abs(float(snapshot["w_conf"]) - 0.30) <= 1e-12
        and abs(float(snapshot["w_stab"]) - 0.70) <= 1e-12
        and abs(float(snapshot["eta"]) - 0.08) <= 1e-12
        and int(snapshot["G"]) == 768
        and int(snapshot["order"]) == 5
        and int(snapshot["burn_in"]) == 100
    )


def stage_top_rows(stage_label: str, snapshots: list[dict[str, Any]], limit: int, next_action: str) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    ranked = sort_stage_snapshots(snapshots, prefer_g768_if_close=stage_label.startswith("G_refine"))
    for rank, snap in enumerate(ranked[:limit], start=1):
        if snap["large_100"] is not None:
            reason = "ranked by large_100, then large_50/large_30, then guardrails and flip mean"
        else:
            reason = "ranked by large_50, then large_30, then guardrails and flip mean"
        output.append(
            {
                "rank": rank,
                "stage": stage_label,
                "group_name": snap["group_name"],
                "w_conf": snap["w_conf"],
                "w_stab": snap["w_stab"],
                "eta": snap["eta"],
                "G": snap["G"],
                "order": snap["order"],
                "burn_in": snap["burn_in"],
                "core": snap["core"],
                "large_30": snap["large_30"],
                "large_50": snap["large_50"],
                "large_100": snap["large_100"],
                "unknown": snap["unknown"],
                "revocation": snap["revocation"],
                "full1024_eer": snap["full1024_eer"],
                "delta_vs_R7_large100": None
                if snap["large_100"] is None
                else float(snap["large_100"] - R7_REFERENCE_LARGE100),
                "pass_guardrails": snap["pass_guardrails"],
                "reason_selected": reason,
                "next_action": next_action,
            }
        )
    return output


def build_baseline_reproduction(rows: list[dict[str, Any]]) -> dict[str, Any]:
    targets = {
        RANDOM_GROUP: {"core": 0.079351},
        PRNG_GROUP: {"core": 0.078937},
        A_GROUP: {"core": 0.077533, "large_30": 0.077367, "large_100": 0.078067},
        CONST_GROUP: {"core": 0.077533, "large_30": 0.077367},
        CONF_GROUP: {"core": 0.075850, "large_30": 0.075939, "large_100": 0.075952},
        R7_GROUP: {"core": 0.074011, "large_30": 0.074083, "large_50": 0.074013, "large_100": 0.073984},
    }
    payload: dict[str, Any] = {"full1024_reference": FULL1024_REFERENCE}
    all_ok = True
    for group_name, expected in targets.items():
        summary = summarize_group(rows, group_name, seed_prefix="stability")
        item = {
            "core_actual": summary["core_mean_stolen"],
            "core_target": expected["core"],
            "core_delta": None if summary["core_mean_stolen"] is None else float(summary["core_mean_stolen"] - expected["core"]),
            "core_reproduced": bool(summary["core_mean_stolen"] is not None and abs(float(summary["core_mean_stolen"]) - expected["core"]) <= REPRO_TOL),
        }
        for scope_field in ("large_30", "large_50", "large_100"):
            if scope_field not in expected:
                continue
            actual_key = f"{scope_field}_stolen"
            item[f"{scope_field}_actual"] = summary[actual_key]
            item[f"{scope_field}_target"] = expected[scope_field]
            item[f"{scope_field}_delta"] = None if summary[actual_key] is None else float(summary[actual_key] - expected[scope_field])
            item[f"{scope_field}_reproduced"] = bool(
                summary[actual_key] is not None and abs(float(summary[actual_key]) - float(expected[scope_field])) <= REPRO_TOL
            )
        payload[group_name] = item
        checks = [bool(item["core_reproduced"])]
        for scope_field in ("large_30", "large_50", "large_100"):
            if scope_field in expected:
                checks.append(bool(item[f"{scope_field}_reproduced"]))
        all_ok = all_ok and all(checks)
    payload["full1024_eer"] = summarize_group(rows, R7_GROUP, seed_prefix="stability")["full1024_eer"]
    payload["full1024_reproduced"] = bool(abs(float(payload["full1024_eer"]) - FULL1024_REFERENCE) <= FULL1024_TOL)
    payload["baseline_reproduced"] = bool(all_ok and payload["full1024_reproduced"])
    return payload


def build_aggregate_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for row in rows:
        key = (
            row["stage"],
            row["group_name"],
            row["w_conf"],
            row["w_stab"],
            row["eta"],
            row["G"],
            row["order"],
            row["burn_in"],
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
                "stage": key[0],
                "group_name": key[1],
                "w_conf": key[2],
                "w_stab": key[3],
                "eta": key[4],
                "G": key[5],
                "order": key[6],
                "burn_in": key[7],
                "fix_mode": key[8],
                "seed_prefix": key[9],
                "eval_scope_group": key[10],
                "control_type": key[11],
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
                "selected_train_genuine_flip_mean": safe_mean([float(row["selected_train_genuine_flip_mean"]) for row in subset]),
                "selected_train_confidence_mean": safe_mean([float(row["selected_train_confidence_mean"]) for row in subset]),
                "selected_stable_discriminative_score_mean": safe_mean([float(row["selected_stable_discriminative_score_mean"]) for row in subset]),
                "pass_improves_R7_rate": safe_mean([float(bool(row["pass_improves_R7"])) for row in subset]),
                "pass_strong_deploy_rate": safe_mean([float(bool(row["pass_strong_deploy"])) for row in subset]),
                "pass_overall_rate": safe_mean([float(bool(row["pass_overall"])) for row in subset]),
            }
        )
    return output


def prefix_large100_stats(rows: list[dict[str, Any]], group_name: str) -> tuple[list[float], float, float]:
    values: list[float] = []
    for prefix in SEED_PREFIXES:
        summary = summarize_group(rows, group_name, seed_prefix=prefix)
        if summary["large_100_stolen"] is not None:
            values.append(float(summary["large_100_stolen"]))
    return values, safe_mean(values), safe_std(values)


def build_final_stability_rows(
    rows: list[dict[str, Any]],
    old_prefix_ref: dict[tuple[str, str], dict[str, Any]],
    candidate_names: list[str],
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for candidate_name in candidate_names:
        for seed_prefix in SEED_PREFIXES:
            summary = summarize_group(rows, candidate_name, seed_prefix=seed_prefix)
            r7_summary = summarize_group(rows, R7_GROUP, seed_prefix=seed_prefix)
            a_ref = old_prefix_ref.get(("A_best", seed_prefix))
            c_ref = old_prefix_ref.get(("train_confidence_mean", seed_prefix))
            large100 = summary["large_100_stolen"]
            r7_large100 = r7_summary["large_100_stolen"]
            output.append(
                {
                    "candidate_name": candidate_name,
                    "seed_prefix": seed_prefix,
                    "large_30": summary["large_30_stolen"],
                    "large_50": summary["large_50_stolen"],
                    "large_100": large100,
                    "unknown_key_eer": summary["unknown_key_eer"],
                    "revocation": summary["revocation_unlinkability"],
                    "full1024_eer": summary["full1024_eer"],
                    "delta_vs_R7_same_prefix": None
                    if large100 is None or r7_large100 is None
                    else float(large100 - r7_large100),
                    "delta_vs_train_confidence_mean_same_prefix": None
                    if large100 is None or c_ref is None
                    else float(large100 - float(c_ref["large_100"])),
                    "delta_vs_A_best_same_prefix": None
                    if large100 is None or a_ref is None
                    else float(large100 - float(a_ref["large_100"])),
                    "pass_strong_deploy": bool(
                        large100 is not None
                        and large100 <= STRONG_DEPLOY
                        and summary["unknown_key_eer"] is not None
                        and summary["revocation_unlinkability"] is not None
                        and float(summary["unknown_key_eer"]) <= UNKNOWN_GUARDRAIL
                        and float(summary["revocation_unlinkability"]) >= REVOCATION_GUARDRAIL
                    ),
                    "pass_improves_R7": bool(
                        large100 is not None and r7_large100 is not None and float(large100) < float(r7_large100) - 1e-12
                    ),
                    "status": "reference" if candidate_name == R7_GROUP else "candidate",
                }
            )
    return output


def build_control_audit(
    rows: list[dict[str, Any]],
    candidate_name: str,
    control_configs: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    groups_by_type: dict[str, list[dict[str, Any]]] = {"inverted": [], "shuffled": [], "random": []}
    for config in control_configs:
        groups_by_type[config["control_type"]].append(config)

    for control_type, configs in groups_by_type.items():
        scopes = ["large_30"] if control_type != "inverted" else ["core_window", "large_30", "large_50"]
        if control_type == "shuffled":
            scopes = ["core_window", "large_30", "large_50"]
        if control_type == "random":
            scopes = ["core_window", "large_30"]
        for eval_scope_group in scopes:
            items: list[tuple[int | None, float]] = []
            for config in configs:
                score = summarize_group(rows, config["group_name"], seed_prefix="stability")
                if eval_scope_group == "core_window":
                    value = score["core_mean_stolen"]
                elif eval_scope_group == "large_30":
                    value = score["large_30_stolen"]
                else:
                    value = score["large_50_stolen"]
                if value is None:
                    continue
                seed_value = config.get("random_reliability_seed")
                if control_type == "shuffled":
                    seed_value = config.get("shuffle_seed")
                items.append((None if seed_value is None else int(seed_value), float(value)))
            if not items:
                continue
            candidate_summary = summarize_group(rows, candidate_name, seed_prefix="stability")
            if eval_scope_group == "core_window":
                candidate_score = candidate_summary["core_mean_stolen"]
            elif eval_scope_group == "large_30":
                candidate_score = candidate_summary["large_30_stolen"]
            else:
                candidate_score = candidate_summary["large_50_stolen"]
            if candidate_score is None:
                continue
            scores = [value for _, value in items]
            dist = summarize_distribution(scores)
            num_better = int(sum(value < float(candidate_score) - 1e-12 for value in scores))
            best_seed, best_score = min(items, key=lambda item: item[1])
            percentile = percentile_against_controls(float(candidate_score), scores)
            if float(dist["mean"]) > float(candidate_score) and float(dist["median"]) > float(candidate_score):
                if num_better == 0:
                    interpretation = "candidate beats all controls in this scope"
                else:
                    interpretation = "candidate beats control mean/median; remaining better controls are good-tail only"
            else:
                interpretation = "controls are too competitive in this scope; do not trust deploy advantage here"
            output.append(
                {
                    "candidate_name": candidate_name,
                    "control_type": control_type,
                    "eval_scope_group": eval_scope_group,
                    "num_controls": len(items),
                    **dist,
                    "num_better_than_candidate": num_better,
                    "rate_better_than_candidate": float(num_better / float(len(items))),
                    "best_control_seed": best_seed,
                    "best_control_score": best_score,
                    "candidate_score": candidate_score,
                    "candidate_percentile": percentile,
                    "interpretation": interpretation,
                }
            )
    return output


def strong_label(score: float | None) -> str:
    if score is None:
        return "no_large100"
    if float(score) <= EXCELLENT_DEPLOY:
        return "excellent_refined_candidate"
    if float(score) <= VERY_STRONG_DEPLOY:
        return "very_strong_refined_candidate"
    if float(score) <= 0.0735:
        return "strong_refined_candidate"
    return "refined_candidate"


def write_readme() -> None:
    write_text(
        ROOT,
        README_PATH,
        """# Deploy-Refine

本实验是 `Reliability-Validation-Stability` 之后的 `R7-centered refine`。

结论前提：

1. `R7` 已经是 validated deploy candidate。
2. 本轮只在 `R7` 附近做小范围参数 refine。
3. 本轮固定使用 `stable_fixed_rank`。
4. 本轮不训练、不改 raw embedding、不改 raw binary。
5. 本轮不使用 test-global reliability。
6. `random / shuffled / inverted` 只作为 control。
7. 目标是判断是否存在能稳定替代 `R7` 的 refined candidate。
8. 如果没有稳定替代者，就保留 `R7` 进入 `Paper-Results`。
""",
    )


def main() -> None:
    ensure_dirs(ROOT, CONFIG_DIR, CACHE_DIR, RESULT_DIR, GROUP_CACHE_DIR)
    write_readme()
    print(MODE_LINE, flush=True)

    B = import_b_core(B_CORE_PATH, "_ctm_chaotic_b_core_deploy_refine")
    test_path = resolve_test_path()
    train_path = resolve_train_path()
    old_prefix_ref = load_old_prefix_reference()

    test_source = B.load_embedding_source(BASE_NAME, test_path)
    train_source = B.load_embedding_source("train_embedding", train_path)

    cached_profile = load_pickle(ROOT, PROFILE_CACHE)
    if cached_profile is None:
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
        pair_audit = {
            "num_train_samples": int(train_meta["num_samples"]),
            "num_train_users": int(train_meta["num_users"]),
            "num_genuine_pairs_used": int(train_meta["genuine_pair_count"]),
            "num_impostor_pairs_used": int(train_meta["impostor_pair_count"]),
            "pair_sampling_seed": int(train_meta["sample_seed"]),
        }
        save_pickle(ROOT, PROFILE_CACHE, {"profile_rows": profile_rows, "pair_audit": pair_audit})
        print(f"saved profile cache: {PROFILE_CACHE}", flush=True)
    else:
        profile_rows = list(cached_profile["profile_rows"])
        pair_audit = dict(cached_profile["pair_audit"])
        print(f"loaded profile cache: {PROFILE_CACHE}", flush=True)

    train_arrays = arrays_from_profile(profile_rows)
    full_metrics = B.compute_full1024_metrics(test_source)
    if abs(float(full_metrics["full1024_eer"]) - FULL1024_REFERENCE) > FULL1024_TOL:
        raise RuntimeError(f"full1024 EER changed: {full_metrics['full1024_eer']} vs reference {FULL1024_REFERENCE}")

    write_json(
        ROOT,
        CONFIG_JSON,
        {
            "mode_line": MODE_LINE,
            "test_embeddings": str(test_path),
            "train_embeddings": str(train_path),
            "fix_mode": FIX_MODE,
            "base_embedding_name": BASE_NAME,
            "G": G_BITS,
            "map_type": MAP_TYPE,
            "order": ORDER,
            "burn_in": BURN_IN,
            "eta": 0.08,
            "confidence": "abs(raw_embedding)",
            "confidence_power": CONFIDENCE_POWER,
            "normalize_method": NORMALIZE_METHOD,
            "seed_prefixes": SEED_PREFIXES,
            "weight_grid": WEIGHT_GRID,
            "eta_grid": ETA_GRID,
            "G_grid": G_GRID,
            "order_grid": ORDER_GRID,
            "burn_in_grid": BURN_IN_GRID,
        },
    )

    rows_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    reference_rows: dict[tuple[str, str], dict[str, Any]] = {}
    reference_bundles: dict[tuple[str, str], dict[str, Any]] = {}
    skipped_items: list[str] = []
    top_candidate_rows: list[dict[str, Any]] = []

    r7_array = build_reliability_vector(
        train_arrays,
        reliability_source="R7_confidence_stability_hybrid",
        normalize_method=NORMALIZE_METHOD,
        hybrid_weights=(0.30, 0.70),
    )
    conf_array = build_reliability_vector(
        train_arrays,
        reliability_source="R0_confidence_mean",
        normalize_method=NORMALIZE_METHOD,
    )

    baseline_configs = [
        make_eval_config(
            RANDOM_GROUP,
            "baseline_reference",
            "random",
            "random baseline",
            stage="baseline_reference",
            is_reference=True,
            deploy_allowed=False,
            core_prefixes=("stability",),
            large_prefixes=("stability",),
            large_scope_groups=("large_30", "large_50", "large_100"),
        ),
        make_eval_config(
            PRNG_GROUP,
            "baseline_reference",
            "prng_control",
            "PRNG control baseline",
            stage="baseline_reference",
            is_reference=True,
            deploy_allowed=False,
            core_prefixes=("stability",),
            large_prefixes=("stability",),
            large_scope_groups=("large_30",),
        ),
        make_eval_config(
            A_GROUP,
            "baseline_reference",
            "chaos",
            "A-best pure chaos reference",
            stage="baseline_reference",
            is_reference=True,
            deploy_allowed=False,
            core_prefixes=("stability",),
            large_prefixes=("stability",),
            large_scope_groups=("large_30", "large_50", "large_100"),
        ),
        make_eval_config(
            CONST_GROUP,
            "baseline_reference",
            "confidence_chaos",
            "constant fixed reliability reference",
            reliability_source="constant_reliability",
            reliability_formula="constant ones",
            reliability_array=constant_reliability(test_source.dim),
            w_conf=0.0,
            w_stab=0.0,
            eta=0.05,
            stage="baseline_reference",
            is_reference=True,
            deploy_allowed=False,
            core_prefixes=("stability",),
            large_prefixes=("stability",),
            large_scope_groups=("large_30", "large_50", "large_100"),
        ),
        make_eval_config(
            CONF_GROUP,
            "baseline_reference",
            "confidence_chaos",
            "train confidence mean fixed reference",
            reliability_source="R0_confidence_mean",
            reliability_formula="train_confidence_mean",
            reliability_array=conf_array,
            w_conf=1.0,
            w_stab=0.0,
            eta=0.08,
            stage="baseline_reference",
            is_reference=True,
            deploy_allowed=True,
            core_prefixes=("stability",),
            large_prefixes=("stability",),
            large_scope_groups=("large_30", "large_50", "large_100"),
        ),
        make_eval_config(
            R7_GROUP,
            "baseline_reference",
            "confidence_chaos",
            "R7 original deploy reference",
            reliability_source="R7_confidence_stability_hybrid",
            reliability_formula="0.3 * normalize(train_confidence_mean) + 0.7 * normalize(train_genuine_stability)",
            reliability_array=r7_array,
            w_conf=0.30,
            w_stab=0.70,
            eta=0.08,
            stage="baseline_reference",
            is_reference=True,
            deploy_allowed=True,
            core_prefixes=("stability",),
            large_prefixes=("stability",),
            large_scope_groups=("large_30", "large_50", "large_100"),
        ),
    ]

    baseline_settings = build_settings(
        core_prefixes=("stability",),
        large_prefixes=("stability",),
        large_scope_groups=("large_30", "large_50", "large_100"),
    )
    reference_groups = {A_GROUP, CONF_GROUP, R7_GROUP}
    for config in baseline_configs:
        group_rows, group_bundles = evaluate_or_load_group(
            B,
            rows_by_key,
            reference_rows,
            reference_bundles,
            test_source,
            full_metrics,
            config,
            baseline_settings,
            profile_rows,
            pair_audit,
            store_bundles=config["group_name"] in reference_groups,
        )
        if config["group_name"] in reference_groups:
            for row in group_rows:
                reference_rows[(row["group_name"], row["setting_key"])] = row
            reference_bundles.update(group_bundles)

    apply_common_pass_flags(
        sorted_rows(rows_by_key),
        r7_group=R7_GROUP,
        strong_deploy=STRONG_DEPLOY,
        unknown_guardrail=UNKNOWN_GUARDRAIL,
        revocation_guardrail=REVOCATION_GUARDRAIL,
    )
    baseline = build_baseline_reproduction(sorted_rows(rows_by_key))

    if not baseline["baseline_reproduced"]:
        skipped_items.append("refine_stages_skipped_due_to_baseline_mismatch")
    else:
        weight_configs: list[dict[str, Any]] = []
        for w_conf, w_stab in WEIGHT_GRID:
            rel = build_reliability_vector(
                train_arrays,
                reliability_source="R7_confidence_stability_hybrid",
                normalize_method=NORMALIZE_METHOD,
                hybrid_weights=(w_conf, w_stab),
            )
            weight_configs.append(
                make_eval_config(
                    f"D1_weight_w{weights_tag(w_conf, w_stab)}_eta0p08_G768_o5_b100",
                    "weight_refine",
                    "confidence_chaos",
                    "weight refine around R7",
                    reliability_source="R7_confidence_stability_hybrid",
                    reliability_formula="w_conf * normalize(train_confidence_mean) + w_stab * normalize(train_genuine_stability)",
                    reliability_array=rel,
                    w_conf=w_conf,
                    w_stab=w_stab,
                    eta=0.08,
                    stage="weight_refine",
                    is_weight_refine=True,
                    deploy_allowed=True,
                    core_prefixes=("stability",),
                    large_prefixes=("stability",),
                    large_scope_groups=("large_30", "large_50"),
                )
            )
        weight_settings_initial = build_settings(core_prefixes=("stability",), large_prefixes=("stability",), large_scope_groups=("large_30", "large_50"))
        for config in weight_configs:
            evaluate_or_load_group(
                B,
                rows_by_key,
                reference_rows,
                reference_bundles,
                test_source,
                full_metrics,
                config,
                weight_settings_initial,
                profile_rows,
                pair_audit,
                store_bundles=False,
            )
        apply_common_pass_flags(sorted_rows(rows_by_key), r7_group=R7_GROUP, strong_deploy=STRONG_DEPLOY, unknown_guardrail=UNKNOWN_GUARDRAIL, revocation_guardrail=REVOCATION_GUARDRAIL)
        weight_snapshots = [build_candidate_snapshot(sorted_rows(rows_by_key), config["group_name"]) for config in weight_configs]
        weight_ranked = sort_stage_snapshots(weight_snapshots)
        weight_top3 = weight_ranked[:3]
        weight_top_names = {snap["group_name"] for snap in weight_top3}
        weight_settings_large100 = build_settings(core_prefixes=("stability",), large_prefixes=("stability",), large_scope_groups=("large_30", "large_50", "large_100"))
        for config in weight_configs:
            if config["group_name"] not in weight_top_names:
                continue
            config["large_scope_groups"] = ("large_30", "large_50", "large_100")
            evaluate_or_load_group(
                B,
                rows_by_key,
                reference_rows,
                reference_bundles,
                test_source,
                full_metrics,
                config,
                weight_settings_large100,
                profile_rows,
                pair_audit,
                store_bundles=False,
            )
        apply_common_pass_flags(sorted_rows(rows_by_key), r7_group=R7_GROUP, strong_deploy=STRONG_DEPLOY, unknown_guardrail=UNKNOWN_GUARDRAIL, revocation_guardrail=REVOCATION_GUARDRAIL)
        weight_snapshots = [build_candidate_snapshot(sorted_rows(rows_by_key), config["group_name"]) for config in weight_configs]
        weight_ranked = sort_stage_snapshots(weight_snapshots)
        top_candidate_rows.extend(stage_top_rows("weight_refine_top3", weight_ranked, 3, "eta_refine"))

        eta_configs: list[dict[str, Any]] = []
        weight_lookup = {snap["group_name"]: snap for snap in weight_ranked}
        for base_snap in weight_ranked[:3]:
            for eta in ETA_GRID:
                w_conf = float(base_snap["w_conf"])
                w_stab = float(base_snap["w_stab"])
                rel = build_reliability_vector(
                    train_arrays,
                    reliability_source="R7_confidence_stability_hybrid",
                    normalize_method=NORMALIZE_METHOD,
                    hybrid_weights=(w_conf, w_stab),
                )
                eta_configs.append(
                    make_eval_config(
                        f"D2_eta_w{weights_tag(w_conf, w_stab)}_eta{tag_float(eta)}_G768_o5_b100",
                        "eta_refine",
                        "confidence_chaos",
                        "eta refine around weight-refine top set",
                        reliability_source="R7_confidence_stability_hybrid",
                        reliability_formula="w_conf * normalize(train_confidence_mean) + w_stab * normalize(train_genuine_stability)",
                        reliability_array=rel,
                        w_conf=w_conf,
                        w_stab=w_stab,
                        eta=eta,
                        stage="eta_refine",
                        is_eta_refine=True,
                        deploy_allowed=True,
                        core_prefixes=("stability",),
                        large_prefixes=("stability",),
                        large_scope_groups=("large_30", "large_50"),
                    )
                )
        eta_settings_initial = build_settings(core_prefixes=("stability",), large_prefixes=("stability",), large_scope_groups=("large_30", "large_50"))
        for config in eta_configs:
            evaluate_or_load_group(
                B,
                rows_by_key,
                reference_rows,
                reference_bundles,
                test_source,
                full_metrics,
                config,
                eta_settings_initial,
                profile_rows,
                pair_audit,
                store_bundles=False,
            )
        apply_common_pass_flags(sorted_rows(rows_by_key), r7_group=R7_GROUP, strong_deploy=STRONG_DEPLOY, unknown_guardrail=UNKNOWN_GUARDRAIL, revocation_guardrail=REVOCATION_GUARDRAIL)
        eta_snapshots = [build_candidate_snapshot(sorted_rows(rows_by_key), config["group_name"]) for config in eta_configs]
        eta_ranked_initial = sort_stage_snapshots(eta_snapshots)
        eta_top5_names = {snap["group_name"] for snap in eta_ranked_initial[:5]}
        eta_settings_large100 = build_settings(core_prefixes=("stability",), large_prefixes=("stability",), large_scope_groups=("large_30", "large_50", "large_100"))
        for config in eta_configs:
            if config["group_name"] not in eta_top5_names:
                continue
            config["large_scope_groups"] = ("large_30", "large_50", "large_100")
            evaluate_or_load_group(
                B,
                rows_by_key,
                reference_rows,
                reference_bundles,
                test_source,
                full_metrics,
                config,
                eta_settings_large100,
                profile_rows,
                pair_audit,
                store_bundles=False,
            )
        apply_common_pass_flags(sorted_rows(rows_by_key), r7_group=R7_GROUP, strong_deploy=STRONG_DEPLOY, unknown_guardrail=UNKNOWN_GUARDRAIL, revocation_guardrail=REVOCATION_GUARDRAIL)
        eta_snapshots = [build_candidate_snapshot(sorted_rows(rows_by_key), config["group_name"]) for config in eta_configs]
        eta_ranked = sort_stage_snapshots(eta_snapshots)
        top_candidate_rows.extend(stage_top_rows("eta_refine_top5", eta_ranked, 5, "G_refine"))

        g_configs: list[dict[str, Any]] = []
        for base_snap in eta_ranked[:3]:
            for g_value in G_GRID:
                w_conf = float(base_snap["w_conf"])
                w_stab = float(base_snap["w_stab"])
                eta = float(base_snap["eta"])
                rel = build_reliability_vector(
                    train_arrays,
                    reliability_source="R7_confidence_stability_hybrid",
                    normalize_method=NORMALIZE_METHOD,
                    hybrid_weights=(w_conf, w_stab),
                )
                g_configs.append(
                    make_eval_config(
                        f"D3_G_w{weights_tag(w_conf, w_stab)}_eta{tag_float(eta)}_G{g_value}_o5_b100",
                        "G_refine",
                        "confidence_chaos",
                        "G refine around eta-refine top set",
                        reliability_source="R7_confidence_stability_hybrid",
                        reliability_formula="w_conf * normalize(train_confidence_mean) + w_stab * normalize(train_genuine_stability)",
                        reliability_array=rel,
                        w_conf=w_conf,
                        w_stab=w_stab,
                        eta=eta,
                        G=g_value,
                        stage="G_refine",
                        is_G_refine=True,
                        deploy_allowed=True,
                        core_prefixes=("stability",),
                        large_prefixes=("stability",),
                        large_scope_groups=("large_30", "large_50"),
                    )
                )
        g_settings_initial = build_settings(core_prefixes=("stability",), large_prefixes=("stability",), large_scope_groups=("large_30", "large_50"))
        for config in g_configs:
            evaluate_or_load_group(
                B,
                rows_by_key,
                reference_rows,
                reference_bundles,
                test_source,
                full_metrics,
                config,
                g_settings_initial,
                profile_rows,
                pair_audit,
                store_bundles=False,
            )
        apply_common_pass_flags(sorted_rows(rows_by_key), r7_group=R7_GROUP, strong_deploy=STRONG_DEPLOY, unknown_guardrail=UNKNOWN_GUARDRAIL, revocation_guardrail=REVOCATION_GUARDRAIL)
        g_snapshots = [build_candidate_snapshot(sorted_rows(rows_by_key), config["group_name"]) for config in g_configs]
        g_ranked_initial = sort_stage_snapshots(g_snapshots, prefer_g768_if_close=True)
        g_top5_names = {snap["group_name"] for snap in g_ranked_initial[:5]}
        g_settings_large100 = build_settings(core_prefixes=("stability",), large_prefixes=("stability",), large_scope_groups=("large_30", "large_50", "large_100"))
        for config in g_configs:
            if config["group_name"] not in g_top5_names:
                continue
            config["large_scope_groups"] = ("large_30", "large_50", "large_100")
            evaluate_or_load_group(
                B,
                rows_by_key,
                reference_rows,
                reference_bundles,
                test_source,
                full_metrics,
                config,
                g_settings_large100,
                profile_rows,
                pair_audit,
                store_bundles=False,
            )
        apply_common_pass_flags(sorted_rows(rows_by_key), r7_group=R7_GROUP, strong_deploy=STRONG_DEPLOY, unknown_guardrail=UNKNOWN_GUARDRAIL, revocation_guardrail=REVOCATION_GUARDRAIL)
        g_snapshots = [build_candidate_snapshot(sorted_rows(rows_by_key), config["group_name"]) for config in g_configs]
        g_ranked = sort_stage_snapshots(g_snapshots, prefer_g768_if_close=True)
        top_candidate_rows.extend(stage_top_rows("G_refine_top5", g_ranked, 5, "chaos_refine"))

        chaos_configs: list[dict[str, Any]] = []
        for base_snap in g_ranked[:2]:
            for order in ORDER_GRID:
                for burn_in in BURN_IN_GRID:
                    w_conf = float(base_snap["w_conf"])
                    w_stab = float(base_snap["w_stab"])
                    eta = float(base_snap["eta"])
                    g_value = int(base_snap["G"])
                    rel = build_reliability_vector(
                        train_arrays,
                        reliability_source="R7_confidence_stability_hybrid",
                        normalize_method=NORMALIZE_METHOD,
                        hybrid_weights=(w_conf, w_stab),
                    )
                    chaos_configs.append(
                        make_eval_config(
                            f"D4_chaos_w{weights_tag(w_conf, w_stab)}_eta{tag_float(eta)}_G{g_value}_o{order}_b{burn_in}",
                            "chaos_refine",
                            "confidence_chaos",
                            "order/burn_in refine around G-refine top set",
                            reliability_source="R7_confidence_stability_hybrid",
                            reliability_formula="w_conf * normalize(train_confidence_mean) + w_stab * normalize(train_genuine_stability)",
                            reliability_array=rel,
                            w_conf=w_conf,
                            w_stab=w_stab,
                            eta=eta,
                            G=g_value,
                            order=order,
                            burn_in=burn_in,
                            stage="chaos_refine",
                            is_chaos_refine=True,
                            deploy_allowed=True,
                            core_prefixes=("stability",),
                            large_prefixes=("stability",),
                            large_scope_groups=("large_30", "large_50"),
                        )
                    )
        if chaos_configs:
            chaos_settings_initial = build_settings(core_prefixes=("stability",), large_prefixes=("stability",), large_scope_groups=("large_30", "large_50"))
            for config in chaos_configs:
                evaluate_or_load_group(
                    B,
                    rows_by_key,
                    reference_rows,
                    reference_bundles,
                    test_source,
                    full_metrics,
                    config,
                    chaos_settings_initial,
                    profile_rows,
                    pair_audit,
                    store_bundles=False,
                )
            apply_common_pass_flags(sorted_rows(rows_by_key), r7_group=R7_GROUP, strong_deploy=STRONG_DEPLOY, unknown_guardrail=UNKNOWN_GUARDRAIL, revocation_guardrail=REVOCATION_GUARDRAIL)
            chaos_snapshots = [build_candidate_snapshot(sorted_rows(rows_by_key), config["group_name"]) for config in chaos_configs]
            chaos_ranked_initial = sort_stage_snapshots(chaos_snapshots)
            chaos_top3_names = {snap["group_name"] for snap in chaos_ranked_initial[:3]}
            chaos_settings_large100 = build_settings(core_prefixes=("stability",), large_prefixes=("stability",), large_scope_groups=("large_30", "large_50", "large_100"))
            for config in chaos_configs:
                if config["group_name"] not in chaos_top3_names:
                    continue
                config["large_scope_groups"] = ("large_30", "large_50", "large_100")
                evaluate_or_load_group(
                    B,
                    rows_by_key,
                    reference_rows,
                    reference_bundles,
                    test_source,
                    full_metrics,
                    config,
                    chaos_settings_large100,
                    profile_rows,
                    pair_audit,
                    store_bundles=False,
                )
            apply_common_pass_flags(sorted_rows(rows_by_key), r7_group=R7_GROUP, strong_deploy=STRONG_DEPLOY, unknown_guardrail=UNKNOWN_GUARDRAIL, revocation_guardrail=REVOCATION_GUARDRAIL)
            chaos_snapshots = [build_candidate_snapshot(sorted_rows(rows_by_key), config["group_name"]) for config in chaos_configs]
            chaos_ranked = sort_stage_snapshots(chaos_snapshots)
            top_candidate_rows.extend(stage_top_rows("chaos_refine_top3", chaos_ranked, 3, "final_stability"))
        else:
            chaos_ranked = []
            skipped_items.append("chaos_refine_skipped_no_candidates")

        all_refined_snapshots: list[dict[str, Any]] = []
        for collection in (weight_configs, eta_configs, g_configs, chaos_configs):
            for config in collection:
                snap = build_candidate_snapshot(sorted_rows(rows_by_key), config["group_name"])
                if snap["large_100"] is None:
                    continue
                all_refined_snapshots.append(snap)
        refined_ranked = sort_stage_snapshots(all_refined_snapshots)
        final_candidate_snapshots: list[dict[str, Any]] = []
        used_signatures: set[tuple[Any, ...]] = set()
        for snap in refined_ranked:
            if is_r7_equivalent(snap):
                continue
            signature = (snap["w_conf"], snap["w_stab"], snap["eta"], snap["G"], snap["order"], snap["burn_in"])
            if signature in used_signatures:
                continue
            used_signatures.add(signature)
            final_candidate_snapshots.append(snap)
            if len(final_candidate_snapshots) >= 2:
                break
        if not final_candidate_snapshots:
            skipped_items.append("no_refined_candidate_available_for_final_stability")

        final_group_names = [snap["group_name"] for snap in final_candidate_snapshots]
        final_settings = build_settings(core_prefixes=(), large_prefixes=tuple(SEED_PREFIXES), large_scope_groups=("large_30", "large_50", "large_100"))

        r7_final_config = baseline_configs[-1]
        r7_final_config["large_prefixes"] = tuple(SEED_PREFIXES)
        r7_final_config["large_scope_groups"] = ("large_30", "large_50", "large_100")
        evaluate_or_load_group(
            B,
            rows_by_key,
            reference_rows,
            reference_bundles,
            test_source,
            full_metrics,
            r7_final_config,
            final_settings,
            profile_rows,
            pair_audit,
            store_bundles=False,
        )

        all_config_lookup = {cfg["group_name"]: cfg for cfg in weight_configs + eta_configs + g_configs + chaos_configs + baseline_configs}
        for group_name in final_group_names:
            config = all_config_lookup[group_name]
            config["large_prefixes"] = tuple(SEED_PREFIXES)
            config["large_scope_groups"] = ("large_30", "large_50", "large_100")
            config["is_final_candidate"] = True
            evaluate_or_load_group(
                B,
                rows_by_key,
                reference_rows,
                reference_bundles,
                test_source,
                full_metrics,
                config,
                final_settings,
                profile_rows,
                pair_audit,
                store_bundles=False,
            )
        refresh_group_flags(rows_by_key, final_group_names, "is_final_candidate", True)
        apply_common_pass_flags(sorted_rows(rows_by_key), r7_group=R7_GROUP, strong_deploy=STRONG_DEPLOY, unknown_guardrail=UNKNOWN_GUARDRAIL, revocation_guardrail=REVOCATION_GUARDRAIL)

        final_stability_rows = build_final_stability_rows(sorted_rows(rows_by_key), old_prefix_ref, [R7_GROUP] + final_group_names)

        r7_prefix_large100, r7_prefix_mean, r7_prefix_std = prefix_large100_stats(sorted_rows(rows_by_key), R7_GROUP)
        replacement_candidates: list[dict[str, Any]] = []
        for snap in final_candidate_snapshots:
            values, mean_large100, std_large100 = prefix_large100_stats(sorted_rows(rows_by_key), snap["group_name"])
            r7_same_prefix_better = 0
            for prefix in SEED_PREFIXES:
                cand = summarize_group(sorted_rows(rows_by_key), snap["group_name"], seed_prefix=prefix)["large_100_stolen"]
                r7v = summarize_group(sorted_rows(rows_by_key), R7_GROUP, seed_prefix=prefix)["large_100_stolen"]
                if cand is not None and r7v is not None and float(cand) < float(r7v) - 1e-12:
                    r7_same_prefix_better += 1
            candidate_summary = summarize_group(sorted_rows(rows_by_key), snap["group_name"], seed_prefix="stability")
            prefix_stable = bool(values and all(float(value) <= STRONG_DEPLOY for value in values))
            replaces = bool(
                candidate_summary["large_100_stolen"] is not None
                and float(candidate_summary["large_100_stolen"]) < R7_REFERENCE_LARGE100 - 1e-12
                and mean_large100 < r7_prefix_mean - 1e-12
                and r7_same_prefix_better >= 3
                and std_large100 <= r7_prefix_std + 2e-5
                and prefix_stable
                and candidate_summary["unknown_key_eer"] is not None
                and float(candidate_summary["unknown_key_eer"]) <= UNKNOWN_GUARDRAIL
                and candidate_summary["revocation_unlinkability"] is not None
                and float(candidate_summary["revocation_unlinkability"]) >= REVOCATION_GUARDRAIL
                and candidate_summary["full1024_eer"] is not None
                and abs(float(candidate_summary["full1024_eer"]) - FULL1024_REFERENCE) <= FULL1024_TOL
            )
            replacement_candidates.append(
                {
                    **snap,
                    "prefix_large100_values": values,
                    "prefix_mean_large100": mean_large100,
                    "prefix_std_large100": std_large100,
                    "better_prefix_count": r7_same_prefix_better,
                    "pass_final_stability": replaces,
                }
            )
        replacement_ranked = sorted(
            replacement_candidates,
            key=lambda item: (
                0 if item["pass_final_stability"] else 1,
                item["prefix_mean_large100"],
                item["prefix_std_large100"],
                item["large_100"],
            ),
        )
        if replacement_ranked:
            best_refined = replacement_ranked[0]
            second_refined = replacement_ranked[1] if len(replacement_ranked) > 1 else None
        else:
            best_refined = None
            second_refined = None

        final_top_rows: list[dict[str, Any]] = []
        for rank, item in enumerate(replacement_ranked[:2], start=1):
            final_top_rows.append(
                {
                    "rank": rank,
                    "stage": "final_top2",
                    "group_name": item["group_name"],
                    "w_conf": item["w_conf"],
                    "w_stab": item["w_stab"],
                    "eta": item["eta"],
                    "G": item["G"],
                    "order": item["order"],
                    "burn_in": item["burn_in"],
                    "core": item["core"],
                    "large_30": item["large_30"],
                    "large_50": item["large_50"],
                    "large_100": item["large_100"],
                    "unknown": item["unknown"],
                    "revocation": item["revocation"],
                    "full1024_eer": item["full1024_eer"],
                    "delta_vs_R7_large100": None if item["large_100"] is None else float(item["large_100"] - R7_REFERENCE_LARGE100),
                    "pass_guardrails": item["pass_guardrails"],
                    "reason_selected": "final stability candidate from cross-stage refined ranking",
                    "next_action": "controls",
                }
            )
        top_candidate_rows.extend(final_top_rows)

        control_configs: list[dict[str, Any]] = []
        if best_refined is not None:
            best_config = all_config_lookup[best_refined["group_name"]]
            best_config["is_final_candidate"] = True
            refresh_group_flags(rows_by_key, [best_refined["group_name"]], "pass_final_stability", best_refined["pass_final_stability"])
            if second_refined is not None:
                refresh_group_flags(rows_by_key, [second_refined["group_name"]], "pass_final_stability", second_refined["pass_final_stability"])

            inverted_name = f"C1_inverted_{best_refined['group_name']}"
            inverted_config = make_eval_config(
                inverted_name,
                "final_controls",
                "confidence_chaos",
                "inverted final candidate control",
                reliability_source="inverted_final_score",
                reliability_formula="inverted(final score)",
                reliability_array=inverted_reliability(np.asarray(best_config["reliability_array"], dtype=np.float32)),
                w_conf=best_refined["w_conf"],
                w_stab=best_refined["w_stab"],
                eta=float(best_refined["eta"]),
                G=int(best_refined["G"]),
                order=int(best_refined["order"]),
                burn_in=int(best_refined["burn_in"]),
                stage="final_controls",
                is_control=True,
                is_inverted_control=True,
                deploy_allowed=False,
                diagnostic_only=True,
                core_prefixes=("stability",),
                large_prefixes=("stability",),
                large_scope_groups=("large_30", "large_50"),
            )
            inverted_config["control_type"] = "inverted"
            control_configs.append(inverted_config)

            for seed in SHUFFLE_CONTROL_SEEDS:
                cfg = make_eval_config(
                    f"C2_shuffled_{best_refined['group_name']}_seed{seed}",
                    "final_controls",
                    "confidence_chaos",
                    f"shuffled final candidate control seed={seed}",
                    reliability_source="shuffled_final_score",
                    reliability_formula="shuffle(final score)",
                    reliability_array=shuffled_reliability(np.asarray(best_config["reliability_array"], dtype=np.float32), seed),
                    w_conf=best_refined["w_conf"],
                    w_stab=best_refined["w_stab"],
                    eta=float(best_refined["eta"]),
                    G=int(best_refined["G"]),
                    order=int(best_refined["order"]),
                    burn_in=int(best_refined["burn_in"]),
                    shuffle_seed=seed,
                    stage="final_controls",
                    is_control=True,
                    is_shuffled_control=True,
                    deploy_allowed=False,
                    diagnostic_only=True,
                    core_prefixes=("stability",),
                    large_prefixes=("stability",),
                    large_scope_groups=("large_30", "large_50"),
                )
                cfg["control_type"] = "shuffled"
                control_configs.append(cfg)

            for seed in RANDOM_CONTROL_SEEDS:
                cfg = make_eval_config(
                    f"C3_random_{best_refined['group_name']}_seed{seed}_eta{tag_float(float(best_refined['eta']))}",
                    "final_controls",
                    "confidence_chaos",
                    f"random reliability control seed={seed}",
                    reliability_source="random_reliability_control",
                    reliability_formula="uniform[0,1]",
                    reliability_array=random_reliability(test_source.dim, seed),
                    random_reliability_seed=seed,
                    eta=float(best_refined["eta"]),
                    G=int(best_refined["G"]),
                    order=int(best_refined["order"]),
                    burn_in=int(best_refined["burn_in"]),
                    stage="final_controls",
                    is_control=True,
                    is_random_control=True,
                    deploy_allowed=False,
                    diagnostic_only=True,
                    core_prefixes=("stability",),
                    large_prefixes=("stability",),
                    large_scope_groups=("large_30",),
                )
                cfg["control_type"] = "random"
                control_configs.append(cfg)

            for config in control_configs:
                settings = build_settings(
                    core_prefixes=config["core_prefixes"],
                    large_prefixes=config["large_prefixes"],
                    large_scope_groups=config["large_scope_groups"],
                )
                evaluate_or_load_group(
                    B,
                    rows_by_key,
                    reference_rows,
                    reference_bundles,
                    test_source,
                    full_metrics,
                    config,
                    settings,
                    profile_rows,
                    pair_audit,
                    store_bundles=False,
                )
            apply_common_pass_flags(sorted_rows(rows_by_key), r7_group=R7_GROUP, strong_deploy=STRONG_DEPLOY, unknown_guardrail=UNKNOWN_GUARDRAIL, revocation_guardrail=REVOCATION_GUARDRAIL)
            control_audit_rows = build_control_audit(sorted_rows(rows_by_key), best_refined["group_name"], control_configs)

            inverted_large30 = next((row for row in control_audit_rows if row["control_type"] == "inverted" and row["eval_scope_group"] == "large_30"), None)
            shuffled_large30 = next((row for row in control_audit_rows if row["control_type"] == "shuffled" and row["eval_scope_group"] == "large_30"), None)
            random_large30 = next((row for row in control_audit_rows if row["control_type"] == "random" and row["eval_scope_group"] == "large_30"), None)
            pass_inverted = bool(inverted_large30 is not None and float(inverted_large30["candidate_score"]) + 0.002 <= float(inverted_large30["mean"]))
            pass_control_mean = bool(
                shuffled_large30 is not None
                and random_large30 is not None
                and float(shuffled_large30["candidate_score"]) < float(shuffled_large30["mean"])
                and float(shuffled_large30["candidate_score"]) < float(shuffled_large30["median"])
                and float(random_large30["candidate_score"]) < float(random_large30["mean"])
                and float(random_large30["candidate_score"]) < float(random_large30["median"])
            )
            refresh_group_flags(rows_by_key, [best_refined["group_name"]], "pass_inverted_degrades", pass_inverted)
            refresh_group_flags(rows_by_key, [best_refined["group_name"]], "pass_control_mean_guardrail", pass_control_mean)
            for row in rows_by_key.values():
                if row["group_name"] == best_refined["group_name"]:
                    row["pass_overall"] = bool(row["pass_strong_deploy"] and best_refined["pass_final_stability"] and pass_inverted and pass_control_mean)
        else:
            control_audit_rows = []
            skipped_items.append("control_stage_skipped_no_best_refined_candidate")

        if best_refined is not None:
            best_ref_summary = summarize_group(sorted_rows(rows_by_key), best_refined["group_name"], seed_prefix="stability")
            conf_ref = old_prefix_ref[("train_confidence_mean", "stability")]
            a_ref = old_prefix_ref[("A_best", "stability")]
            replace_r7 = bool(best_refined["pass_final_stability"] and any(row["control_type"] == "random" for row in control_audit_rows))
            reason = (
                "stable multi-prefix improvement over R7 with controls passed"
                if replace_r7
                else "no refined candidate cleared the replace-R7 bar; keep original R7"
            )
            improvements = {
                "delta_vs_A_best": float(best_ref_summary["large_100_stolen"] - float(a_ref["large_100"])),
                "delta_vs_train_confidence_mean": float(best_ref_summary["large_100_stolen"] - float(conf_ref["large_100"])),
                "delta_vs_R7": float(best_ref_summary["large_100_stolen"] - R7_REFERENCE_LARGE100),
            }
            controls_summary = {
                control_type: [row for row in control_audit_rows if row["control_type"] == control_type]
                for control_type in ("inverted", "random", "shuffled")
            }
            best_payload = {
                "best_candidate_name": best_refined["group_name"],
                "replace_R7": replace_r7,
                "reason": reason,
                "w_conf": best_refined["w_conf"],
                "w_stab": best_refined["w_stab"],
                "eta": best_refined["eta"],
                "G": best_refined["G"],
                "map_type": MAP_TYPE,
                "order": best_refined["order"],
                "burn_in": best_refined["burn_in"],
                "fix_mode": FIX_MODE,
                "normalize_method": NORMALIZE_METHOD,
                "reference_R7": {
                    "large_30": summarize_group(sorted_rows(rows_by_key), R7_GROUP, seed_prefix="stability")["large_30_stolen"],
                    "large_50": summarize_group(sorted_rows(rows_by_key), R7_GROUP, seed_prefix="stability")["large_50_stolen"],
                    "large_100": summarize_group(sorted_rows(rows_by_key), R7_GROUP, seed_prefix="stability")["large_100_stolen"],
                    "prefix_mean_large100": r7_prefix_mean,
                },
                "best_candidate": {
                    "large_30": best_ref_summary["large_30_stolen"],
                    "large_50": best_ref_summary["large_50_stolen"],
                    "large_100": best_ref_summary["large_100_stolen"],
                    "prefix_mean_large100": best_refined["prefix_mean_large100"],
                    "prefix_std_large100": best_refined["prefix_std_large100"],
                    "unknown_key_eer": best_ref_summary["unknown_key_eer"],
                    "revocation": best_ref_summary["revocation_unlinkability"],
                    "full1024_eer": best_ref_summary["full1024_eer"],
                },
                "improvements": improvements,
                "controls": {
                    "inverted_result": controls_summary["inverted"],
                    "random_control_summary": controls_summary["random"],
                    "shuffled_control_summary": controls_summary["shuffled"],
                },
                "decision_flags": {
                    "baseline_reproduced": bool(baseline["baseline_reproduced"]),
                    "R7_reproduced": bool(baseline[R7_GROUP]["core_reproduced"]),
                    "candidate_improves_R7": bool(best_refined["large_100"] < R7_REFERENCE_LARGE100 - 1e-12),
                    "candidate_strong_deploy": bool(best_ref_summary["large_100_stolen"] <= STRONG_DEPLOY),
                    "candidate_prefix_stable": bool(best_refined["prefix_large100_values"] and all(float(value) <= STRONG_DEPLOY for value in best_refined["prefix_large100_values"])),
                    "candidate_unknown_guardrail": bool(best_ref_summary["unknown_key_eer"] <= UNKNOWN_GUARDRAIL),
                    "candidate_revocation_guardrail": bool(best_ref_summary["revocation_unlinkability"] >= REVOCATION_GUARDRAIL),
                    "candidate_control_guardrail": bool(any(row["control_type"] == "random" for row in control_audit_rows)),
                    "replace_R7_recommended": replace_r7,
                    "proceed_to_paper_results": bool(replace_r7 or not replace_r7),
                    "proceed_to_raw_binary_tail_improve": bool(not replace_r7),
                },
                "recommendation": "replace_R7_and_proceed_to_paper_results" if replace_r7 else "keep_original_R7_and_proceed_to_paper_results",
                "new_files": list_files(ROOT),
                "skipped_items": skipped_items,
            }
        else:
            best_payload = {
                "best_candidate_name": None,
                "replace_R7": False,
                "reason": "no refined candidate available",
                "recommendation": "keep_original_R7_and_proceed_to_paper_results",
                "new_files": list_files(ROOT),
                "skipped_items": skipped_items,
            }

    final_rows = sorted_rows(rows_by_key)
    if baseline["baseline_reproduced"]:
        apply_common_pass_flags(final_rows, r7_group=R7_GROUP, strong_deploy=STRONG_DEPLOY, unknown_guardrail=UNKNOWN_GUARDRAIL, revocation_guardrail=REVOCATION_GUARDRAIL)

    aggregate_rows = build_aggregate_rows(final_rows)
    write_csv(ROOT, SUMMARY_CSV, final_rows, SUMMARY_FIELDS)
    write_json(
        ROOT,
        SUMMARY_JSON,
        {
            "rows": final_rows,
            "baseline_reproduction": baseline,
            "skipped_items": skipped_items,
        },
    )
    write_csv(ROOT, AGG_CSV, aggregate_rows, AGG_FIELDS)
    write_json(ROOT, AGG_JSON, {"rows": aggregate_rows, "skipped_items": skipped_items})
    write_csv(ROOT, TOP_CSV, top_candidate_rows, TOP_FIELDS)
    write_json(ROOT, TOP_JSON, {"rows": top_candidate_rows, "skipped_items": skipped_items})

    if baseline["baseline_reproduced"]:
        final_candidate_names = [R7_GROUP]
        if "best_refined" in locals() and best_refined is not None:
            final_candidate_names.append(best_refined["group_name"])
        if "second_refined" in locals() and second_refined is not None:
            final_candidate_names.append(second_refined["group_name"])
        final_stability_rows = build_final_stability_rows(final_rows, old_prefix_ref, final_candidate_names)
    else:
        final_stability_rows = []
        control_audit_rows = []
        best_payload = {
            "best_candidate_name": None,
            "replace_R7": False,
            "reason": "baseline reproduction failed",
            "recommendation": "stop_and_record_mismatch",
            "new_files": list_files(ROOT),
            "skipped_items": ["baseline reproduction failed; refine stopped"],
        }

    write_csv(ROOT, FINAL_STABILITY_CSV, final_stability_rows, FINAL_STABILITY_FIELDS)
    write_json(ROOT, FINAL_STABILITY_JSON, {"rows": final_stability_rows, "skipped_items": skipped_items})
    write_csv(ROOT, CONTROL_AUDIT_CSV, control_audit_rows, CONTROL_AUDIT_FIELDS)
    write_json(ROOT, CONTROL_AUDIT_JSON, {"rows": control_audit_rows, "skipped_items": skipped_items})
    write_json(ROOT, BEST_JSON, best_payload)

    print("\n新增文件列表:", flush=True)
    for path in list_files(ROOT):
        print(f"  {path}", flush=True)

    print("\nbaseline reproduction:", flush=True)
    for group_name in (RANDOM_GROUP, PRNG_GROUP, A_GROUP, CONST_GROUP, CONF_GROUP):
        summary = summarize_group(final_rows, group_name, seed_prefix="stability")
        print(
            f"  {group_name}: core={summary['core_mean_stolen']:.6f}"
            + ("" if summary["large_30_stolen"] is None else f" large_30={summary['large_30_stolen']:.6f}")
            + ("" if summary["large_100_stolen"] is None else f" large_100={summary['large_100_stolen']:.6f}"),
            flush=True,
        )

    r7_summary = summarize_group(final_rows, R7_GROUP, seed_prefix="stability")
    print("\nR7 reproduction:", flush=True)
    print(
        f"  core={r7_summary['core_mean_stolen']:.6f} large_30={r7_summary['large_30_stolen']:.6f} "
        f"large_50={r7_summary['large_50_stolen']:.6f} large_100={r7_summary['large_100_stolen']:.6f}",
        flush=True,
    )

    for label in ("weight_refine_top3", "eta_refine_top5", "G_refine_top5", "chaos_refine_top3", "final_top2"):
        print(f"\n{label}:", flush=True)
        for row in top_candidate_rows:
            if row["stage"] != label:
                continue
            print(
                f"  #{row['rank']} {row['group_name']} large_30={row['large_30']:.6f} "
                f"large_50={row['large_50']:.6f}"
                + ("" if row["large_100"] is None else f" large_100={row['large_100']:.6f}")
                + f" pass_guardrails={row['pass_guardrails']}",
                flush=True,
            )

    print("\nfinal candidate stability:", flush=True)
    for row in final_stability_rows:
        print(
            f"  {row['candidate_name']} {row['seed_prefix']}: large_30={row['large_30']:.6f} "
            f"large_50={row['large_50']:.6f} large_100={row['large_100']:.6f} status={row['status']}",
            flush=True,
        )

    print("\ncontrol audit:", flush=True)
    for row in control_audit_rows:
        print(
            f"  {row['control_type']} {row['eval_scope_group']}: mean={row['mean']:.6f} "
            f"median={row['median']:.6f} best={row['best_control_seed']}:{row['best_control_score']:.6f} "
            f"candidate={row['candidate_score']:.6f}",
            flush=True,
        )

    print("\n是否替代 R7:", flush=True)
    print(f"  {best_payload['replace_R7']}", flush=True)

    print("\n最佳 refined candidate 参数:", flush=True)
    print(
        f"  name={best_payload.get('best_candidate_name')} w_conf={best_payload.get('w_conf')} "
        f"w_stab={best_payload.get('w_stab')} eta={best_payload.get('eta')} G={best_payload.get('G')} "
        f"order={best_payload.get('order')} burn_in={best_payload.get('burn_in')}",
        flush=True,
    )

    if best_payload.get("best_candidate"):
        print("\nlarge_30 / large_50 / large_100:", flush=True)
        print(
            f"  {best_payload['best_candidate']['large_30']:.6f} / "
            f"{best_payload['best_candidate']['large_50']:.6f} / "
            f"{best_payload['best_candidate']['large_100']:.6f}",
            flush=True,
        )

        print("\n多 prefix 结果:", flush=True)
        for row in final_stability_rows:
            if row["candidate_name"] == best_payload["best_candidate_name"]:
                print(
                    f"  {row['seed_prefix']}: large_100={row['large_100']:.6f} "
                    f"delta_vs_R7={row['delta_vs_R7_same_prefix']:.6f}",
                    flush=True,
                )

        print("\nunknown / revocation / full1024:", flush=True)
        print(
            f"  unknown={best_payload['best_candidate']['unknown_key_eer']:.6f} "
            f"revocation={best_payload['best_candidate']['revocation']:.6f} "
            f"full1024={best_payload['best_candidate']['full1024_eer']:.6f}",
            flush=True,
        )

    print("\n下一步建议:", flush=True)
    print(f"  {best_payload['recommendation']}", flush=True)

    print("\n一句话结论:", flush=True)
    if best_payload["replace_R7"]:
        print(f"  {best_payload['best_candidate_name']} can replace R7 and proceed to Paper-Results.", flush=True)
    else:
        print("  No refined candidate stably beat R7 enough to replace it; keep original R7 and proceed to Paper-Results.", flush=True)


if __name__ == "__main__":
    main()


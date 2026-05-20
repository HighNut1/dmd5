from __future__ import annotations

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

from binarization_eval_utils import (
    apply_feature_normalization,
    arrays_from_rows,
    collect_protocol_distances,
    compare_distance_sets,
    compute_bit_quality_profile,
    compute_full1024_hard_binary,
    distance_distribution_stats,
    ensure_dirs,
    load_embedding_source,
    metric_row_from_distances,
    write_csv,
    write_json,
)
from continuous_ctm_utils import (
    SelectionRuntime,
    SelectorConfig,
    evaluate_scope,
    list_files,
    make_settings,
    seed_ids_to_string,
)
from distance_utils import (
    cosine_distance,
    l1_distance,
    l2_distance,
    negative_dot_distance,
    squared_l2_distance,
    weighted_l1_distance,
)
from reliability_metrics_utils import build_reliability_vector
from soft_binary_utils import beta_sweep_values, beta_tag, soft_binary_tanh


ROOT = LOCAL_ROOT
CONFIG_DIR = ROOT / "configs"
CACHE_DIR = ROOT / "cache"
RESULT_DIR = ROOT / "results"

SUMMARY_CSV = RESULT_DIR / "binarization_ablation_summary.csv"
SUMMARY_JSON = RESULT_DIR / "binarization_ablation_summary.json"
FULL_COMPARISON_CSV = RESULT_DIR / "full_embedding_comparison.csv"
CTM_COMPARISON_CSV = RESULT_DIR / "ctm_binary_vs_continuous.csv"
SOFT_SWEEP_CSV = RESULT_DIR / "soft_binary_beta_sweep.csv"
SECURITY_CSV = RESULT_DIR / "security_metrics_comparison.csv"
DIST_STATS_CSV = RESULT_DIR / "distance_distribution_stats.csv"
BEST_NO_BIN_JSON = RESULT_DIR / "best_no_binarization_candidate.json"
DECISION_JSON = RESULT_DIR / "binarization_decision_report.json"
CONFIG_JSON = CONFIG_DIR / "binarization_ablation_config.json"
README_PATH = ROOT / "README_Binarization_Ablation.md"

BIO_ROOT = Path("/root/autodl-tmp/cui/bio")
V2_ROOT = BIO_ROOT / "chaotic_system_cui_3_v2_KC-NCT-improve"
V1_ROOT = BIO_ROOT / "chaotic_system_cui_3_v1_Protocol-aware-stolen-hard-mining"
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
DEPLOY_REFINE_BEST = BIO_ROOT / "CTM-chaotic" / "Deploy-Refine" / "results" / "best_deploy_refined_candidate.json"

MODE_LINE = (
    "CTM-CHAOTIC-BINARIZATION-ABLATION MODE: compare continuous embedding, hard binary, "
    "soft binary, binary CTM, and continuous selected-dim CTM; no training; raw embedding "
    "and raw binary will not be modified."
)

BASE_NAME = "iter2_mix_embedding"
FULL1024_REFERENCE = 0.07816091954022988
D4_LARGE30_REFERENCE = 0.07294471811713191
D4_LARGE50_REFERENCE = 0.07290311986863711
D4_LARGE100_REFERENCE = 0.07289326765188835
D4_REVOCATION_REFERENCE = 0.4090328508615494
REPRO_TOL = 5e-4
FULL_REPRO_TOL = 1e-12
UNKNOWN_GUARDRAIL = 0.001
REVOCATION_GUARDRAIL = 0.396


def resolve_test_path() -> Path:
    if TEST_PRIMARY.exists():
        return TEST_PRIMARY
    if TEST_FALLBACK.exists():
        return TEST_FALLBACK
    raise FileNotFoundError(f"test embedding not found in {TEST_PRIMARY} or {TEST_FALLBACK}")


def finite(value: Any) -> float:
    if value is None:
        return math.nan
    return float(value)


def strip_arrays(row: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in row.items() if not isinstance(value, np.ndarray)}


def result_key(row: dict[str, Any]) -> tuple[str, str, str, str]:
    return (
        str(row.get("group_name")),
        str(row.get("seed_prefix")),
        str(row.get("eval_scope_group")),
        str(row.get("scope_label")),
    )


def upsert(rows_by_key: dict[tuple[str, str, str, str], dict[str, Any]], row: dict[str, Any]) -> None:
    rows_by_key[result_key(row)] = row


def base_result_row(
    *,
    group_name: str,
    experiment_family: str,
    template_type: str,
    binarization_type: str,
    uses_binarization: bool,
    uses_soft_binary: bool,
    uses_continuous: bool,
    uses_CTM: bool,
    selector_name: str = "",
    selector_type: str = "",
    distance_type: str = "",
    weight_type: str = "none",
    feature_normalization: str = "none",
    beta: float | None = None,
    G: int | None = None,
    eta: float | None = None,
    order: int | None = None,
    burn_in: int | None = None,
    seed_prefix: str = "",
    eval_scope: str = "full_embedding",
    eval_scope_group: str = "full_embedding",
    scope_label: str = "full",
    num_ctm_seeds: int = 0,
    ctm_seed_offset: int = 0,
    ctm_seed_ids: str = "",
    full1024_eer: float = math.nan,
    status: str = "ok",
    notes: str = "",
) -> dict[str, Any]:
    return {
        "group_name": group_name,
        "experiment_family": experiment_family,
        "template_type": template_type,
        "binarization_type": binarization_type,
        "uses_binarization": bool(uses_binarization),
        "uses_soft_binary": bool(uses_soft_binary),
        "uses_continuous": bool(uses_continuous),
        "uses_CTM": bool(uses_CTM),
        "selector_name": selector_name,
        "selector_type": selector_type,
        "distance_type": distance_type,
        "weight_type": weight_type,
        "feature_normalization": feature_normalization,
        "beta": "" if beta is None else float(beta),
        "G": "" if G is None else int(G),
        "eta": "" if eta is None else float(eta),
        "order": "" if order is None else int(order),
        "burn_in": "" if burn_in is None else int(burn_in),
        "seed_prefix": seed_prefix,
        "eval_scope": eval_scope,
        "eval_scope_group": eval_scope_group,
        "scope_label": scope_label,
        "ctm_seed_offset": int(ctm_seed_offset),
        "num_ctm_seeds": int(num_ctm_seeds),
        "ctm_seed_ids": ctm_seed_ids,
        "full1024_eer": float(full1024_eer),
        "genuine_mean": math.nan,
        "impostor_mean": math.nan,
        "gap": math.nan,
        "eer": math.nan,
        "auc": math.nan,
        "genuine_p50": math.nan,
        "genuine_p90": math.nan,
        "genuine_p95": math.nan,
        "impostor_p1": math.nan,
        "impostor_p5": math.nan,
        "impostor_p10": math.nan,
        "ctm_weighted_genuine_mean": math.nan,
        "ctm_weighted_impostor_mean": math.nan,
        "ctm_weighted_gap": math.nan,
        "ctm_weighted_eer": math.nan,
        "ctm_unweighted_genuine_mean": math.nan,
        "ctm_unweighted_impostor_mean": math.nan,
        "ctm_unweighted_gap": math.nan,
        "ctm_unweighted_eer": math.nan,
        "stolen_key_eer": math.nan,
        "stolen_key_auc": math.nan,
        "unknown_key_eer": math.nan,
        "unknown_key_auc": math.nan,
        "revocation_unlinkability": math.nan,
        "security_guardrail_passed": False,
        "unknown_guardrail_passed": False,
        "revocation_guardrail_passed": False,
        "full1024_unchanged": False,
        "status": status,
        "notes": notes,
    }


def full_distance_function(name: str):
    table = {
        "cosine": cosine_distance,
        "l2": l2_distance,
        "squared_l2": squared_l2_distance,
        "l1": l1_distance,
        "negative_dot": negative_dot_distance,
    }
    return table[name]


def collect_weighted_full_l1(source, template: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    genuine: list[np.ndarray] = []
    impostor: list[np.ndarray] = []
    for target_user, indices in source.grouped.items():
        enroll_index = indices[0]
        tail = np.asarray(indices[1:], dtype=np.int64)
        if tail.size:
            genuine.append(
                weighted_l1_distance(
                    template[enroll_index],
                    template[tail],
                    source.normalized_confidence[enroll_index],
                    source.normalized_confidence[tail],
                    merge="mean",
                )
            )
        attack = source.attack_probe_indices[target_user]
        if attack.size:
            impostor.append(
                weighted_l1_distance(
                    template[enroll_index],
                    template[attack],
                    source.normalized_confidence[enroll_index],
                    source.normalized_confidence[attack],
                    merge="mean",
                )
            )
    return np.concatenate(genuine).astype(np.float32, copy=False), np.concatenate(impostor).astype(np.float32, copy=False)


def add_distribution_row(rows: list[dict[str, Any]], row: dict[str, Any], genuine: np.ndarray, impostor: np.ndarray) -> None:
    payload = {
        "group_name": row["group_name"],
        "experiment_family": row["experiment_family"],
        "template_type": row["template_type"],
        "binarization_type": row["binarization_type"],
        "uses_CTM": row["uses_CTM"],
        "selector_name": row["selector_name"],
        "distance_type": row["distance_type"],
        "weight_type": row["weight_type"],
        "feature_normalization": row["feature_normalization"],
        "beta": row["beta"],
        "seed_prefix": row["seed_prefix"],
        "eval_scope_group": row["eval_scope_group"],
        "scope_label": row["scope_label"],
    }
    payload.update(distance_distribution_stats(genuine, impostor))
    rows.append(payload)


def evaluate_full_rows(test_source, train_source, full1024_eer: float) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    dist_rows: list[dict[str, Any]] = []

    hard = compute_full1024_hard_binary(test_source)
    hard_row = base_result_row(
        group_name="G2_full_binary_hard_sign",
        experiment_family="full_embedding_comparison",
        template_type="full_embedding",
        binarization_type="hard_sign",
        uses_binarization=True,
        uses_soft_binary=False,
        uses_continuous=False,
        uses_CTM=False,
        distance_type="hamming",
        full1024_eer=full1024_eer,
        notes="full 1024-bit hard sign Hamming reference",
    )
    hard_row.update(metric_row_from_distances(hard["distances"]["genuine"], hard["distances"]["impostor"]))
    hard_row["full1024_unchanged"] = bool(abs(float(hard_row["eer"]) - FULL1024_REFERENCE) <= FULL_REPRO_TOL)
    rows.append(hard_row)
    add_distribution_row(dist_rows, hard_row, hard["distances"]["genuine"], hard["distances"]["impostor"])

    for norm in ("none", "l2_normalize_per_sample", "mean_std_normalize_per_dimension"):
        template, _ = apply_feature_normalization(test_source.embeddings, train_source.embeddings, norm)
        for distance in ("cosine", "l2", "squared_l2", "l1", "negative_dot"):
            genuine, impostor = collect_protocol_distances(test_source, template, full_distance_function(distance))
            row = base_result_row(
                group_name=f"G1_full_continuous_{distance}_{norm}",
                experiment_family="full_embedding_comparison",
                template_type="full_embedding",
                binarization_type="none",
                uses_binarization=False,
                uses_soft_binary=False,
                uses_continuous=True,
                uses_CTM=False,
                distance_type=distance,
                feature_normalization=norm,
                full1024_eer=full1024_eer,
                notes="full raw continuous embedding matching",
            )
            row.update(metric_row_from_distances(genuine, impostor))
            row["full1024_unchanged"] = bool(abs(float(full1024_eer) - FULL1024_REFERENCE) <= FULL_REPRO_TOL)
            rows.append(row)
            add_distribution_row(dist_rows, row, genuine, impostor)

    for beta in beta_sweep_values(full=True):
        template = soft_binary_tanh(test_source.embeddings, beta)
        for distance in ("cosine", "l2", "l1"):
            genuine, impostor = collect_protocol_distances(test_source, template, full_distance_function(distance))
            row = base_result_row(
                group_name=f"G3_full_soft_tanh_b{beta_tag(beta)}_{distance}",
                experiment_family="soft_binary_beta_sweep",
                template_type="full_embedding",
                binarization_type="soft_tanh",
                uses_binarization=True,
                uses_soft_binary=True,
                uses_continuous=True,
                uses_CTM=False,
                distance_type=distance,
                beta=beta,
                full1024_eer=full1024_eer,
                notes="full soft-binary tanh matching",
            )
            row.update(metric_row_from_distances(genuine, impostor))
            row["full1024_unchanged"] = bool(abs(float(full1024_eer) - FULL1024_REFERENCE) <= FULL_REPRO_TOL)
            rows.append(row)
            add_distribution_row(dist_rows, row, genuine, impostor)
        genuine, impostor = collect_weighted_full_l1(test_source, template)
        row = base_result_row(
            group_name=f"G3_full_soft_tanh_b{beta_tag(beta)}_weighted_l1_abs",
            experiment_family="soft_binary_beta_sweep",
            template_type="full_embedding",
            binarization_type="soft_tanh",
            uses_binarization=True,
            uses_soft_binary=True,
            uses_continuous=True,
            uses_CTM=False,
            distance_type="weighted_l1",
            weight_type="abs_embedding",
            beta=beta,
            full1024_eer=full1024_eer,
            notes="full soft-binary tanh weighted L1 matching",
        )
        row.update(metric_row_from_distances(genuine, impostor))
        row["full1024_unchanged"] = bool(abs(float(full1024_eer) - FULL1024_REFERENCE) <= FULL_REPRO_TOL)
        rows.append(row)
        add_distribution_row(dist_rows, row, genuine, impostor)

    return rows, dist_rows


def selector_metadata(selector: SelectorConfig) -> dict[str, Any]:
    return {
        "selector_name": selector.name,
        "selector_type": selector.selector_type,
        "G": selector.G,
        "eta": selector.eta,
        "order": selector.order,
        "burn_in": selector.burn_in,
    }


def make_ctm_row(
    selector: SelectorConfig,
    setting: dict[str, Any],
    aggregate: dict[str, Any],
    *,
    group_name: str,
    experiment_family: str,
    template_type: str,
    binarization_type: str,
    uses_binarization: bool,
    uses_soft_binary: bool,
    uses_continuous: bool,
    distance_type: str,
    weight_type: str,
    beta: float | None,
    full1024_eer: float,
    notes: str,
) -> dict[str, Any]:
    row = base_result_row(
        group_name=group_name,
        experiment_family=experiment_family,
        template_type=template_type,
        binarization_type=binarization_type,
        uses_binarization=uses_binarization,
        uses_soft_binary=uses_soft_binary,
        uses_continuous=uses_continuous,
        uses_CTM=True,
        selector_name=selector.name,
        selector_type=selector.selector_type,
        distance_type=distance_type,
        weight_type=weight_type,
        beta=beta,
        G=selector.G,
        eta=selector.eta,
        order=selector.order,
        burn_in=selector.burn_in,
        seed_prefix=str(setting["seed_prefix"]),
        eval_scope=str(setting["eval_scope"]),
        eval_scope_group=str(setting["eval_scope_group"]),
        scope_label=str(setting["scope_label"]),
        ctm_seed_offset=int(setting["ctm_seed_offset"]),
        num_ctm_seeds=int(len(setting["ctm_seed_ids"])),
        ctm_seed_ids=seed_ids_to_string(setting["ctm_seed_ids"]),
        full1024_eer=full1024_eer,
        notes=notes,
    )
    for key, value in aggregate.items():
        if isinstance(value, np.ndarray):
            continue
        if key in row or key in {
            "genuine_mean",
            "impostor_mean",
            "gap",
            "eer",
            "auc",
            "genuine_p50",
            "genuine_p90",
            "genuine_p95",
            "impostor_p1",
            "impostor_p5",
            "impostor_p10",
        }:
            row[key] = value
    row["genuine_mean"] = float(aggregate["ctm_weighted_genuine_mean"])
    row["impostor_mean"] = float(aggregate["ctm_weighted_impostor_mean"])
    row["gap"] = float(aggregate["ctm_weighted_gap"])
    row["eer"] = float(aggregate["stolen_key_eer"])
    row["auc"] = float(aggregate["stolen_key_auc"])
    row["genuine_p90"] = float(aggregate["genuine_p90"])
    row["genuine_p95"] = float(aggregate["genuine_p95"])
    row["impostor_p1"] = float(aggregate["impostor_p1"])
    row["impostor_p5"] = float(aggregate["impostor_p5"])
    row["impostor_p10"] = float(aggregate["impostor_p10"])
    row["genuine_p50"] = float(np.quantile(aggregate["genuine_distances"], 0.50)) if "genuine_distances" in aggregate else math.nan
    row["unknown_guardrail_passed"] = bool(float(row["unknown_key_eer"]) <= UNKNOWN_GUARDRAIL)
    row["revocation_guardrail_passed"] = bool(float(row["revocation_unlinkability"]) >= REVOCATION_GUARDRAIL)
    row["security_guardrail_passed"] = bool(row["unknown_guardrail_passed"] and row["revocation_guardrail_passed"])
    row["full1024_unchanged"] = bool(abs(float(full1024_eer) - FULL1024_REFERENCE) <= FULL_REPRO_TOL)
    return row


def add_ctm_distribution_row(dist_rows: list[dict[str, Any]], row: dict[str, Any], aggregate: dict[str, Any]) -> None:
    if "genuine_distances" not in aggregate or "impostor_distances" not in aggregate:
        return
    add_distribution_row(dist_rows, row, aggregate["genuine_distances"], aggregate["impostor_distances"])


def write_readme() -> None:
    text = """# Binarization Ablation

This experiment checks whether the current CTM-chaotic pipeline benefits from hard sign binarization, or whether raw continuous embeddings / soft tanh templates perform better.

It compares full-template matching and CTM selected-dimension matching across continuous embedding, hard binary, and soft-binary tanh templates. It does not train, does not edit checkpoints, does not edit raw embeddings, and does not edit raw binary values.

The protected-template reference is the final Deploy-Refine D4 selector:

`D4_chaos_w0p3_0p7_eta0p04_G768_o6_b100`

Continuous or soft-binary CTM candidates are only considered replaceable if they improve stolen-key EER while passing unknown-key and revocation guardrails. Final conclusions must separate recognition performance, protected-template performance, stolen-key EER, unknown-key EER, revocation unlinkability, and whether the method is suitable as the paper's main result.
"""
    README_PATH.write_text(text, encoding="utf-8")


def summarize_group(rows: list[dict[str, Any]], group_name: str, seed_prefix: str = "stability") -> dict[str, Any]:
    subset = [row for row in rows if row["group_name"] == group_name and row["seed_prefix"] == seed_prefix]
    by_scope = {row["eval_scope_group"]: row for row in subset}
    return {
        "group_name": group_name,
        "seed_prefix": seed_prefix,
        "large_30": None if "large_30" not in by_scope else float(by_scope["large_30"]["stolen_key_eer"]),
        "large_50": None if "large_50" not in by_scope else float(by_scope["large_50"]["stolen_key_eer"]),
        "large_100": None if "large_100" not in by_scope else float(by_scope["large_100"]["stolen_key_eer"]),
        "unknown_key_eer": None if "large_100" not in by_scope else float(by_scope["large_100"]["unknown_key_eer"]),
        "revocation_unlinkability": None if "large_100" not in by_scope else float(by_scope["large_100"]["revocation_unlinkability"]),
        "large_100_row": by_scope.get("large_100"),
    }


def best_row(rows: list[dict[str, Any]], predicate) -> dict[str, Any] | None:
    candidates = [row for row in rows if predicate(row) and math.isfinite(float(row["eer"]))]
    if not candidates:
        return None
    return min(candidates, key=lambda row: float(row["eer"]))


def best_ctm_large100(rows: list[dict[str, Any]], predicate) -> dict[str, Any] | None:
    candidates = [
        row
        for row in rows
        if predicate(row)
        and row.get("uses_CTM")
        and row.get("seed_prefix") == "stability"
        and row.get("eval_scope_group") == "large_100"
        and math.isfinite(float(row["stolen_key_eer"]))
    ]
    if not candidates:
        return None
    return min(candidates, key=lambda row: float(row["stolen_key_eer"]))


def row_brief(row: dict[str, Any] | None) -> dict[str, Any] | None:
    if row is None:
        return None
    keys = [
        "group_name",
        "experiment_family",
        "template_type",
        "binarization_type",
        "selector_name",
        "distance_type",
        "weight_type",
        "feature_normalization",
        "beta",
        "seed_prefix",
        "eval_scope_group",
        "scope_label",
        "eer",
        "auc",
        "stolen_key_eer",
        "unknown_key_eer",
        "revocation_unlinkability",
        "gap",
        "security_guardrail_passed",
    ]
    return {key: row.get(key) for key in keys if key in row}


def main() -> None:
    ensure_dirs(ROOT, CONFIG_DIR, CACHE_DIR, RESULT_DIR)
    write_readme()
    print(MODE_LINE, flush=True)

    test_path = resolve_test_path()
    train_path = TRAIN_PATH
    if not train_path.exists():
        raise FileNotFoundError(f"train embedding not found: {train_path}")
    test_source = load_embedding_source(BASE_NAME, test_path)
    train_source = load_embedding_source("train_embedding", train_path)

    train_profile, train_meta = compute_bit_quality_profile(train_source, "train")
    train_arrays = arrays_from_rows(train_profile)
    d4_reliability = build_reliability_vector(
        train_arrays,
        reliability_source="R7_confidence_stability_hybrid",
        normalize_method="rank_percentile",
        hybrid_weights=(0.30, 0.70),
    )
    train_conf_reliability = build_reliability_vector(
        train_arrays,
        reliability_source="R0_confidence_mean",
        normalize_method="rank_percentile",
    )

    d4 = SelectorConfig(
        name="D4_chaos_w0p3_0p7_eta0p04_G768_o6_b100",
        selector_type="confidence_chaos",
        map_type="chebyshev",
        order=6,
        burn_in=100,
        G=768,
        eta=0.04,
        fix_mode="stable_fixed_rank",
        combine_mode="rank_fusion",
        reliability_array=d4_reliability,
        reliability_source="R7_confidence_stability_hybrid",
        reliability_formula="0.3 * normalize(train_confidence_mean) + 0.7 * normalize(train_genuine_stability)",
        w_conf=0.30,
        w_stab=0.70,
    )
    a_best = SelectorConfig(
        name="A_best_chebyshev_o5_b100_G768",
        selector_type="chaos",
        map_type="chebyshev",
        order=5,
        burn_in=100,
        G=768,
        reliability_array=d4_reliability,
        reliability_source="D4_R7_confidence_stability_hybrid_for_weighting_only",
        reliability_formula="D4 train reliability reused only for continuous weight variants",
    )
    train_conf = SelectorConfig(
        name="train_confidence_mean_eta0p08_o5_b100_G768",
        selector_type="confidence_chaos",
        map_type="chebyshev",
        order=5,
        burn_in=100,
        G=768,
        eta=0.08,
        fix_mode="stable_fixed_rank",
        combine_mode="rank_fusion",
        reliability_array=train_conf_reliability,
        reliability_source="R0_confidence_mean",
        reliability_formula="train_confidence_mean",
        w_conf=1.0,
        w_stab=0.0,
    )
    selectors = [d4, a_best, train_conf]

    write_json(
        ROOT,
        CONFIG_JSON,
        {
            "mode_line": MODE_LINE,
            "test_embeddings": test_path,
            "train_embeddings": train_path,
            "train_profile_meta": train_meta,
            "D4": row_brief({"group_name": d4.name, "selector_name": d4.name, "distance_type": "", "weight_type": "", "eer": math.nan}),
            "guardrails": {"unknown_key_eer_max": UNKNOWN_GUARDRAIL, "revocation_min": REVOCATION_GUARDRAIL},
            "old_deploy_refine_best": DEPLOY_REFINE_BEST,
        },
    )

    rows_by_key: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    full_rows: list[dict[str, Any]] = []
    ctm_rows_by_key: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    dist_rows: list[dict[str, Any]] = []
    skipped_items: list[str] = []

    hard_full = compute_full1024_hard_binary(test_source)
    full1024_eer = float(hard_full["full1024_eer"])
    full_binary_reproduced = abs(full1024_eer - FULL1024_REFERENCE) <= FULL_REPRO_TOL

    stability_settings = make_settings(["stability"], include_core=True, large_scopes=(30, 50, 100))
    alt_large100_settings = make_settings(["stability_alt1", "stability_alt2", "stability_alt3"], include_core=False, large_scopes=(100,))
    minimal_ctm_settings = [setting for setting in stability_settings if setting["eval_scope_group"] in {"large_30", "large_100"}]
    d4_runtime = SelectionRuntime()
    print("baseline reproduction: evaluating D4 binary CTM stability scopes", flush=True)
    for setting in stability_settings:
        aggregate = evaluate_scope(
            test_source,
            d4,
            setting,
            template_type="binary",
            binarization_type="hard_sign",
            distance_type="weighted_hamming",
            weight_type="abs_embedding_power2_min",
            runtime=d4_runtime,
        )
        row = make_ctm_row(
            d4,
            setting,
            aggregate,
            group_name="G4_D4_binary_CTM",
            experiment_family="ctm_binary_vs_continuous",
            template_type="selected_bits",
            binarization_type="hard_sign",
            uses_binarization=True,
            uses_soft_binary=False,
            uses_continuous=False,
            distance_type="weighted_hamming",
            weight_type="abs_embedding_power2_min",
            beta=None,
            full1024_eer=full1024_eer,
            notes="D4 binary CTM reference; exact project weighted Hamming",
        )
        upsert(ctm_rows_by_key, row)
        add_ctm_distribution_row(dist_rows, row, aggregate)
        print(f"  D4 binary {setting['scope_label']}: stolen={row['stolen_key_eer']:.6f} unknown={row['unknown_key_eer']:.6f} rev={row['revocation_unlinkability']:.6f}", flush=True)

    d4_binary_rows = list(ctm_rows_by_key.values())
    d4_summary = summarize_group(d4_binary_rows, "G4_D4_binary_CTM", seed_prefix="stability")
    d4_binary_reproduced = bool(
        d4_summary["large_30"] is not None
        and abs(float(d4_summary["large_30"]) - D4_LARGE30_REFERENCE) <= REPRO_TOL
        and abs(float(d4_summary["large_50"]) - D4_LARGE50_REFERENCE) <= REPRO_TOL
        and abs(float(d4_summary["large_100"]) - D4_LARGE100_REFERENCE) <= REPRO_TOL
        and float(d4_summary["unknown_key_eer"]) <= UNKNOWN_GUARDRAIL
        and abs(float(d4_summary["revocation_unlinkability"]) - D4_REVOCATION_REFERENCE) <= 2e-3
    )

    if not (full_binary_reproduced and d4_binary_reproduced):
        mismatch = {
            "baseline_reproduced": False,
            "full_binary_reproduced": full_binary_reproduced,
            "D4_binary_reproduced": d4_binary_reproduced,
            "observed": {"full1024_eer": full1024_eer, "D4": d4_summary},
            "references": {
                "full1024_eer": FULL1024_REFERENCE,
                "D4_large30": D4_LARGE30_REFERENCE,
                "D4_large50": D4_LARGE50_REFERENCE,
                "D4_large100": D4_LARGE100_REFERENCE,
                "D4_revocation": D4_REVOCATION_REFERENCE,
            },
        }
        write_json(ROOT, SUMMARY_JSON, mismatch)
        write_csv(ROOT, SUMMARY_CSV, [strip_arrays(row) for row in ctm_rows_by_key.values()])
        print("baseline reproduction failed; wrote mismatch report and stopped.", flush=True)
        raise SystemExit(2)

    print("baseline reproduced; continuing ablation sweeps", flush=True)

    full_rows, full_dist_rows = evaluate_full_rows(test_source, train_source, full1024_eer)
    for row in full_rows:
        upsert(rows_by_key, row)
    dist_rows.extend(full_dist_rows)

    skipped_items.append("multi-prefix large_100 CTM reruns skipped for continuous/soft due compute budget; D4 binary stability prefix was reproduced")

    skipped_items.append("A-best and train-confidence binary/continuous CTM reruns skipped; primary D4 binary-vs-continuous question was prioritized")

    continuous_variants = [
        ("cosine", "none"),
        ("l2", "none"),
        ("l1", "none"),
        ("weighted_l1", "abs_embedding"),
    ]
    selector_to_cont_group = {
        d4.name: "G5_D4_continuous_selected_dim_CTM",
        a_best.name: "G7_A_best_continuous_selected_dim_CTM",
        train_conf.name: "G9_train_conf_continuous_selected_dim_CTM",
    }
    screen_setting = [setting for setting in stability_settings if setting["eval_scope_group"] == "large_30"][0]
    chosen_continuous: dict[str, list[tuple[str, str]]] = {}
    for selector in [d4]:
        runtime = d4_runtime if selector.name == d4.name else SelectionRuntime()
        screen_rows: list[dict[str, Any]] = []
        for distance_type, weight_type in continuous_variants:
            group_name = f"{selector_to_cont_group[selector.name]}_{distance_type}_{weight_type}"
            aggregate = evaluate_scope(
                test_source,
                selector,
                screen_setting,
                template_type="continuous",
                binarization_type="none",
                distance_type=distance_type,
                weight_type=weight_type,
                runtime=runtime,
            )
            row = make_ctm_row(
                selector,
                screen_setting,
                aggregate,
                group_name=group_name,
                experiment_family="ctm_continuous_screen",
                template_type="selected_dims",
                binarization_type="none",
                uses_binarization=False,
                uses_soft_binary=False,
                uses_continuous=True,
                distance_type=distance_type,
                weight_type=weight_type,
                beta=None,
                full1024_eer=full1024_eer,
                notes="continuous selected-dim CTM large_30 screen",
            )
            screen_rows.append(row)
            upsert(ctm_rows_by_key, row)
            add_ctm_distribution_row(dist_rows, row, aggregate)
        chosen = sorted(screen_rows, key=lambda item: float(item["stolen_key_eer"]))[:2]
        chosen_continuous[selector.name] = [(str(item["distance_type"]), str(item["weight_type"])) for item in chosen]
        print(
            f"  continuous screen {selector.name}: "
            + ", ".join(f"{d}/{w}" for d, w in chosen_continuous[selector.name]),
            flush=True,
        )

        for distance_type, weight_type in chosen_continuous[selector.name]:
            group_name = f"{selector_to_cont_group[selector.name]}_{distance_type}_{weight_type}"
            for setting in minimal_ctm_settings:
                aggregate = evaluate_scope(
                    test_source,
                    selector,
                    setting,
                    template_type="continuous",
                    binarization_type="none",
                    distance_type=distance_type,
                    weight_type=weight_type,
                    runtime=runtime,
                )
                row = make_ctm_row(
                    selector,
                    setting,
                    aggregate,
                    group_name=group_name,
                    experiment_family="ctm_binary_vs_continuous",
                    template_type="selected_dims",
                    binarization_type="none",
                    uses_binarization=False,
                    uses_soft_binary=False,
                    uses_continuous=True,
                    distance_type=distance_type,
                    weight_type=weight_type,
                    beta=None,
                    full1024_eer=full1024_eer,
                    notes="top continuous selected-dim CTM variant",
                )
                upsert(ctm_rows_by_key, row)
                add_ctm_distribution_row(dist_rows, row, aggregate)

    soft_ctm_screen_rows: list[dict[str, Any]] = []
    soft_variants = []
    for beta in (5.0, 10.0, 20.0):
        for distance_type, weight_type in (("cosine", "none"), ("l2", "none"), ("l1", "none"), ("weighted_l1", "abs_embedding")):
            soft_variants.append((beta, distance_type, weight_type))
    for beta, distance_type, weight_type in soft_variants:
        group_name = f"G10_D4_soft_binary_selected_dim_CTM_b{beta_tag(beta)}_{distance_type}_{weight_type}"
        aggregate = evaluate_scope(
            test_source,
            d4,
            screen_setting,
            template_type="soft_binary",
            binarization_type="soft_tanh",
            distance_type=distance_type,
            weight_type=weight_type,
            beta=beta,
            runtime=d4_runtime,
        )
        row = make_ctm_row(
            d4,
            screen_setting,
            aggregate,
            group_name=group_name,
            experiment_family="soft_binary_beta_sweep",
            template_type="selected_dims",
            binarization_type="soft_tanh",
            uses_binarization=True,
            uses_soft_binary=True,
            uses_continuous=True,
            distance_type=distance_type,
            weight_type=weight_type,
            beta=beta,
            full1024_eer=full1024_eer,
            notes="D4 soft-binary selected-dim CTM large_30 screen",
        )
        soft_ctm_screen_rows.append(row)
        upsert(ctm_rows_by_key, row)
        add_ctm_distribution_row(dist_rows, row, aggregate)

    chosen_soft = sorted(soft_ctm_screen_rows, key=lambda item: float(item["stolen_key_eer"]))[:2]
    print(
        "  D4 soft screen: "
        + ", ".join(f"b{item['beta']}/{item['distance_type']}/{item['weight_type']}" for item in chosen_soft),
        flush=True,
    )
    for item in chosen_soft:
        beta = float(item["beta"])
        distance_type = str(item["distance_type"])
        weight_type = str(item["weight_type"])
        group_name = str(item["group_name"])
        for setting in minimal_ctm_settings:
            aggregate = evaluate_scope(
                test_source,
                d4,
                setting,
                template_type="soft_binary",
                binarization_type="soft_tanh",
                distance_type=distance_type,
                weight_type=weight_type,
                beta=beta,
                runtime=d4_runtime,
            )
            row = make_ctm_row(
                d4,
                setting,
                aggregate,
                group_name=group_name,
                experiment_family="soft_binary_beta_sweep",
                template_type="selected_dims",
                binarization_type="soft_tanh",
                uses_binarization=True,
                uses_soft_binary=True,
                uses_continuous=True,
                distance_type=distance_type,
                weight_type=weight_type,
                beta=beta,
                full1024_eer=full1024_eer,
                notes="top D4 soft-binary selected-dim CTM variant",
            )
            upsert(ctm_rows_by_key, row)
            add_ctm_distribution_row(dist_rows, row, aggregate)

    all_rows = list(rows_by_key.values()) + list(ctm_rows_by_key.values())
    all_rows_sorted = sorted(
        all_rows,
        key=lambda row: (
            str(row["experiment_family"]),
            str(row["group_name"]),
            str(row["seed_prefix"]),
            str(row["eval_scope_group"]),
            str(row["scope_label"]),
        ),
    )
    full_rows_out = [row for row in all_rows_sorted if not row["uses_CTM"]]
    ctm_rows_out = [row for row in all_rows_sorted if row["uses_CTM"]]
    soft_rows_out = [row for row in all_rows_sorted if row["uses_soft_binary"]]
    security_rows_out = [
        {
            "group_name": row["group_name"],
            "template_type": row["template_type"],
            "binarization_type": row["binarization_type"],
            "selector_name": row["selector_name"],
            "distance_type": row["distance_type"],
            "weight_type": row["weight_type"],
            "beta": row["beta"],
            "seed_prefix": row["seed_prefix"],
            "eval_scope_group": row["eval_scope_group"],
            "scope_label": row["scope_label"],
            "stolen_key_eer": row["stolen_key_eer"],
            "unknown_key_eer": row["unknown_key_eer"],
            "unknown_key_auc": row["unknown_key_auc"],
            "revocation_unlinkability": row["revocation_unlinkability"],
            "security_guardrail_passed": row["security_guardrail_passed"],
            "unknown_guardrail_passed": row["unknown_guardrail_passed"],
            "revocation_guardrail_passed": row["revocation_guardrail_passed"],
            "gap": row["gap"],
        }
        for row in ctm_rows_out
    ]

    best_full_cont = best_row(full_rows_out, lambda row: row["uses_continuous"] and not row["uses_soft_binary"] and row["binarization_type"] == "none")
    full_binary = best_row(full_rows_out, lambda row: row["group_name"] == "G2_full_binary_hard_sign")
    best_full_soft = best_row(full_rows_out, lambda row: row["uses_soft_binary"])
    d4_binary = best_ctm_large100(ctm_rows_out, lambda row: row["group_name"] == "G4_D4_binary_CTM")
    best_d4_cont = best_ctm_large100(ctm_rows_out, lambda row: str(row["group_name"]).startswith("G5_D4_continuous_selected_dim_CTM"))
    best_d4_soft = best_ctm_large100(ctm_rows_out, lambda row: str(row["group_name"]).startswith("G10_D4_soft_binary_selected_dim_CTM"))
    best_a_cont = best_ctm_large100(ctm_rows_out, lambda row: str(row["group_name"]).startswith("G7_A_best_continuous_selected_dim_CTM"))
    best_train_cont = best_ctm_large100(ctm_rows_out, lambda row: str(row["group_name"]).startswith("G9_train_conf_continuous_selected_dim_CTM"))
    a_binary = best_ctm_large100(ctm_rows_out, lambda row: row["group_name"] == "G6_A_best_binary_CTM")
    train_binary = best_ctm_large100(ctm_rows_out, lambda row: row["group_name"] == "G8_train_conf_binary_CTM")

    full_cont_beats = bool(best_full_cont is not None and full_binary is not None and float(best_full_cont["eer"]) < float(full_binary["eer"]))
    full_soft_beats = bool(best_full_soft is not None and full_binary is not None and float(best_full_soft["eer"]) < float(full_binary["eer"]))
    d4_cont_beats = bool(best_d4_cont is not None and d4_binary is not None and float(best_d4_cont["stolen_key_eer"]) < float(d4_binary["stolen_key_eer"]))
    d4_soft_beats = bool(best_d4_soft is not None and d4_binary is not None and float(best_d4_soft["stolen_key_eer"]) < float(d4_binary["stolen_key_eer"]))
    continuous_guard = bool(best_d4_cont is not None and best_d4_cont["security_guardrail_passed"])
    soft_guard = bool(best_d4_soft is not None and best_d4_soft["security_guardrail_passed"])
    continuous_recommended = bool(d4_cont_beats and continuous_guard)
    soft_recommended = bool(d4_soft_beats and soft_guard)
    hard_recommended = not (continuous_recommended or soft_recommended)

    full_winner = min(
        [row for row in (best_full_cont, full_binary, best_full_soft) if row is not None],
        key=lambda row: float(row["eer"]),
    )
    ctm_winner = min(
        [row for row in (d4_binary, best_d4_cont, best_d4_soft) if row is not None],
        key=lambda row: float(row["stolen_key_eer"]),
    )

    decision_flags = {
        "baseline_reproduced": bool(full_binary_reproduced and d4_binary_reproduced),
        "full_binary_reproduced": bool(full_binary_reproduced),
        "D4_binary_reproduced": bool(d4_binary_reproduced),
        "full_continuous_beats_full_binary": full_cont_beats,
        "full_soft_binary_beats_full_binary": full_soft_beats,
        "D4_continuous_beats_D4_binary": d4_cont_beats,
        "D4_soft_binary_beats_D4_binary": d4_soft_beats,
        "continuous_security_guardrail_passed": continuous_guard,
        "soft_binary_security_guardrail_passed": soft_guard,
        "hard_binary_still_recommended": hard_recommended,
        "soft_binary_recommended": soft_recommended,
        "continuous_template_recommended": continuous_recommended,
        "recommend_paper_results": True,
        "recommend_raw_binary_tail_improve": hard_recommended,
        "recommend_soft_binary_tail_improve": bool(soft_recommended or (best_d4_soft is not None and float(best_d4_soft["stolen_key_eer"]) <= float(d4_binary["stolen_key_eer"]) + 0.001)),
    }

    key_findings = [
        f"Full-template winner: {full_winner['group_name']} with EER={float(full_winner['eer']):.6f}.",
        "Hard sign full matching improves over the best continuous full matcher." if not full_cont_beats else "The best continuous full matcher beats hard sign, so hard sign loses full-template information.",
        f"CTM winner among D4 binary/continuous/soft: {ctm_winner['group_name']} with stolen-key EER={float(ctm_winner['stolen_key_eer']):.6f}.",
        "D4's current advantage is still tied to hard-binary CTM." if hard_recommended else "A non-hard-binary D4 variant beat the binary reference while passing configured guardrails.",
        f"Best D4 continuous unknown-key EER: {math.nan if best_d4_cont is None else float(best_d4_cont['unknown_key_eer']):.6f}.",
        f"Best D4 continuous revocation unlinkability: {math.nan if best_d4_cont is None else float(best_d4_cont['revocation_unlinkability']):.6f}.",
        "Soft-binary is worth follow-up." if decision_flags["recommend_soft_binary_tail_improve"] else "Soft-binary did not justify replacing hard binary in this run.",
        "Current final main scheme remains D4 binary CTM." if hard_recommended else "Current final main scheme should be revisited with the winning non-hard-binary CTM variant.",
        "Next step: Paper-Results plus RawBinary-TailImprove." if hard_recommended else "Next step: Paper-Results plus SoftBinary-TailImprove / continuous-template security analysis.",
    ]

    recommendation = (
        "keep_D4_binary_CTM_and_continue_Paper_Results"
        if hard_recommended
        else "investigate_non_binary_CTM_before_replacing_D4_binary"
    )

    summary_payload = {
        "config": {
            "mode_line": MODE_LINE,
            "D4": {
                "w_conf": 0.3,
                "w_stab": 0.7,
                "eta": 0.04,
                "G": 768,
                "map_type": "chebyshev",
                "order": 6,
                "burn_in": 100,
                "fix_mode": "stable_fixed_rank",
            },
            "guardrails": {"unknown_key_eer_max": UNKNOWN_GUARDRAIL, "revocation_min": REVOCATION_GUARDRAIL},
            "skipped_items": skipped_items,
        },
        "input_embeddings": {
            "test": str(test_path),
            "train": str(train_path),
            "test_shape": list(test_source.embeddings.shape),
            "train_shape": list(train_source.embeddings.shape),
        },
        "baseline_reproduction": {
            "full_binary_eer": full1024_eer,
            "D4_binary_large_30": d4_summary["large_30"],
            "D4_binary_large_50": d4_summary["large_50"],
            "D4_binary_large_100": d4_summary["large_100"],
            "D4_binary_unknown_key_eer": d4_summary["unknown_key_eer"],
            "D4_binary_revocation": d4_summary["revocation_unlinkability"],
            "full_binary_reproduced": full_binary_reproduced,
            "D4_binary_reproduced": d4_binary_reproduced,
        },
        "full_embedding_comparison": {
            "best_full_continuous": row_brief(best_full_cont),
            "full_binary_hard_sign": row_brief(full_binary),
            "best_full_soft_binary": row_brief(best_full_soft),
            "winner": row_brief(full_winner),
            "binary_vs_continuous": "binary_better" if not full_cont_beats else "continuous_better",
        },
        "soft_binary_beta_sweep": [row_brief(row) for row in sorted(soft_rows_out, key=lambda row: finite(row.get("eer")))[:20]],
        "ctm_binary_vs_continuous": {
            "A_best_binary": row_brief(a_binary),
            "A_best_continuous": row_brief(best_a_cont),
            "train_conf_binary": row_brief(train_binary),
            "train_conf_continuous": row_brief(best_train_cont),
            "D4_binary": row_brief(d4_binary),
            "D4_continuous": row_brief(best_d4_cont),
            "D4_soft_binary": row_brief(best_d4_soft),
            "ctm_winner": row_brief(ctm_winner),
        },
        "security_metrics_comparison": [row_brief(row) for row in sorted(ctm_rows_out, key=lambda row: finite(row.get("stolen_key_eer")))[:30]],
        "distance_distribution_stats": {"csv": str(DIST_STATS_CSV), "num_rows": len(dist_rows)},
        "best_full_continuous": row_brief(best_full_cont),
        "best_full_binary": row_brief(full_binary),
        "best_soft_binary": row_brief(best_full_soft),
        "D4_binary_reference": row_brief(d4_binary),
        "best_D4_continuous": row_brief(best_d4_cont),
        "best_D4_soft_binary": row_brief(best_d4_soft),
        "decision_flags": decision_flags,
        "key_findings": key_findings,
        "recommendation": recommendation,
        "new_files": list_files(ROOT),
    }

    best_no_bin = {
        "best_full_continuous": row_brief(best_full_cont),
        "best_D4_continuous": row_brief(best_d4_cont),
        "continuous_template_recommended": continuous_recommended,
        "security_guardrail_passed": continuous_guard,
    }
    decision_report = {
        "decision_flags": decision_flags,
        "key_findings": key_findings,
        "recommendation": recommendation,
        "one_sentence_conclusion": (
            "Hard-binary D4 CTM remains the recommended protected-template scheme."
            if hard_recommended
            else "A non-hard-binary CTM variant needs deeper protected-template analysis before replacement."
        ),
    }

    write_csv(ROOT, SUMMARY_CSV, [strip_arrays(row) for row in all_rows_sorted])
    write_json(ROOT, SUMMARY_JSON, summary_payload)
    write_csv(ROOT, FULL_COMPARISON_CSV, [strip_arrays(row) for row in full_rows_out])
    write_csv(ROOT, CTM_COMPARISON_CSV, [strip_arrays(row) for row in ctm_rows_out])
    write_csv(ROOT, SOFT_SWEEP_CSV, [strip_arrays(row) for row in soft_rows_out])
    write_csv(ROOT, SECURITY_CSV, security_rows_out)
    write_csv(ROOT, DIST_STATS_CSV, dist_rows)
    write_json(ROOT, BEST_NO_BIN_JSON, best_no_bin)
    write_json(ROOT, DECISION_JSON, decision_report)

    print("\nnew files:", flush=True)
    for path in list_files(ROOT):
        print(f"  {path}", flush=True)
    print("\nbaseline reproduction:", flush=True)
    print(f"  full binary EER: {full1024_eer:.12f}", flush=True)
    print(
        f"  D4 binary large_30 / large_50 / large_100: "
        f"{float(d4_summary['large_30']):.6f} / {float(d4_summary['large_50']):.6f} / {float(d4_summary['large_100']):.6f}",
        flush=True,
    )
    print("\nbest full continuous:", row_brief(best_full_cont), flush=True)
    print("best full binary:", row_brief(full_binary), flush=True)
    print("best full soft-binary:", row_brief(best_full_soft), flush=True)
    print("\nD4 binary vs D4 continuous:", row_brief(d4_binary), row_brief(best_d4_cont), flush=True)
    print("D4 binary vs D4 soft-binary:", row_brief(d4_binary), row_brief(best_d4_soft), flush=True)
    print(
        "\nunknown / revocation: "
        f"binary=({float(d4_binary['unknown_key_eer']):.6f}, {float(d4_binary['revocation_unlinkability']):.6f}) "
        f"continuous=({float(best_d4_cont['unknown_key_eer']):.6f}, {float(best_d4_cont['revocation_unlinkability']):.6f}) "
        f"soft=({float(best_d4_soft['unknown_key_eer']):.6f}, {float(best_d4_soft['revocation_unlinkability']):.6f})",
        flush=True,
    )
    print(
        "\ngenuine/impostor gap: "
        f"binary={float(d4_binary['gap']):.6f} continuous={float(best_d4_cont['gap']):.6f} soft={float(best_d4_soft['gap']):.6f}",
        flush=True,
    )
    print("\nis binarization better:", "yes" if hard_recommended else "not decisively; inspect non-binary candidate", flush=True)
    print(
        "next step:",
        "Paper-Results / RawBinary-TailImprove" if hard_recommended else "Paper-Results / SoftBinary-TailImprove",
        flush=True,
    )
    print("one-line conclusion:", decision_report["one_sentence_conclusion"], flush=True)


if __name__ == "__main__":
    main()

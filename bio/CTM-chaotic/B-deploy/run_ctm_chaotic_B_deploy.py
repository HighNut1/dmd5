from __future__ import annotations

import csv
import importlib.util
import io
import json
import math
import os
import sys
from pathlib import Path
from statistics import mean, median, pstdev
from typing import Any

os.environ["OMP_NUM_THREADS"] = "1"
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True

import numpy as np

from reliability_source_utils import (
    ReliabilityBundle,
    bundle_metadata,
    compute_reliability_from_embeddings,
    enrollment_indices,
    find_train_embedding,
    json_safe,
    load_embedding_npz,
    make_bundle,
    overlap_count,
    random_reliability,
)
from confidence_selector_utils import normalize_score


ROOT = Path(__file__).resolve().parent
CONFIG_DIR = ROOT / "configs"
CACHE_DIR = ROOT / "cache"
RESULT_DIR = ROOT / "results"
SUMMARY_CSV = RESULT_DIR / "ctm_chaotic_B_deploy_summary.csv"
SUMMARY_JSON = RESULT_DIR / "ctm_chaotic_B_deploy_summary.json"
AGG_CSV = RESULT_DIR / "ctm_chaotic_B_deploy_aggregate.csv"
AGG_JSON = RESULT_DIR / "ctm_chaotic_B_deploy_aggregate.json"
AUDIT_JSON = RESULT_DIR / "reliability_source_audit.json"
CONFIG_JSON = CONFIG_DIR / "ctm_chaotic_B_deploy_config.json"

BIO_ROOT = Path("/root/autodl-tmp/cui/bio")
V2_ROOT = BIO_ROOT / "chaotic_system_cui_3_v2_KC-NCT-improve"
V1_HARDMINE_ROOT = BIO_ROOT / "chaotic_system_cui_3_v1_Protocol-aware-stolen-hard-mining"
B_CORE_PATH = BIO_ROOT / "CTM-chaotic" / "B" / "run_ctm_chaotic_B.py"

ITER2_MIX_PRIMARY = (
    V2_ROOT
    / "results"
    / "embeddings"
    / "v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6"
    / "test_embeddings.npz"
)
ITER2_MIX_FALLBACK = (
    V1_HARDMINE_ROOT
    / "results"
    / "embeddings"
    / "v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6"
    / "test_embeddings.npz"
)

TRAIN_SEARCH_ROOTS = [
    V2_ROOT / "results" / "embeddings",
    V1_HARDMINE_ROOT / "results" / "embeddings",
    BIO_ROOT / "WhyImprove",
    BIO_ROOT / "ContinuationAttribution",
]

MODE_LINE = (
    "CTM-CHAOTIC-B-DEPLOY MODE: validate train/enrollment reliability; no test-global reliability "
    "for deploy candidates; raw embedding and raw binary will not be modified."
)

BASE_NAME = "iter2_mix_embedding"
G_BITS = 768
CONFIDENCE_POWER = 2.0
SEED_PREFIX = "stability"
FULL1024_REFERENCE = 0.07816091954022988
RANDOM_CORE_REFERENCE = 0.079351
PRNG_CORE_REFERENCE = 0.078937
A_BEST_CORE_REFERENCE = 0.077533
A_BEST_LARGE30_REFERENCE = 0.077367
B_DIAG_CORE_REFERENCE = 0.073083
B_DIAG_LARGE30_REFERENCE = 0.073082
B_DIAG_UNKNOWN_REFERENCE = 0.000033
B_DIAG_REVOCATION_REFERENCE = 0.416144

UNKNOWN_MAX_DEPLOY = 0.001
REVOCATION_MIN_DEPLOY = 0.396
FULL1024_TOL = 1e-12
CLOSE_TO_B_TOL = 0.002
STRONG_DEPLOY_EER = 0.0745
ACCEPTABLE_DEPLOY_EER = 0.0755


SUMMARY_FIELDS = [
    "group_name",
    "eval_scope",
    "scope_label",
    "eval_scope_group",
    "setting_key",
    "base_embedding_name",
    "base_embedding_path",
    "selector_type",
    "map_type",
    "order",
    "burn_in",
    "G",
    "reliability_source",
    "reliability_source_path",
    "reliability_mode",
    "combine_mode",
    "eta",
    "alpha_var",
    "train_enroll_mix_weight",
    "uses_test_global_reliability",
    "uses_enrollment_only",
    "deploy_allowed",
    "num_reliability_samples",
    "num_reliability_users",
    "train_test_path_overlap",
    "train_test_user_overlap",
    "reliability_leakage_status",
    "confidence_type",
    "confidence_power",
    "num_ctm_seeds",
    "ctm_seed_offset",
    "ctm_seed_ids",
    "seed_prefix",
    "status",
    "notes",
    "full1024_genuine_mean",
    "full1024_impostor_mean",
    "full1024_gap",
    "full1024_eer",
    "ctm_unweighted_genuine_mean",
    "ctm_unweighted_impostor_mean",
    "ctm_unweighted_gap",
    "ctm_unweighted_eer",
    "ctm_weighted_genuine_mean",
    "ctm_weighted_impostor_mean",
    "ctm_weighted_gap",
    "ctm_weighted_eer",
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
    "bit_positive_ratio",
    "per_bit_variance_mean",
    "bit_balance",
    "confidence_mean",
    "confidence_std",
    "selected_confidence_mean",
    "selected_confidence_std",
    "selected_reliability_mean",
    "selected_reliability_std",
    "reliability_mean",
    "reliability_std",
    "reliability_min",
    "reliability_max",
    "selected_bit_overlap_with_random_baseline",
    "selected_bit_overlap_with_prng_control",
    "selected_bit_overlap_with_A_best",
    "selected_bit_overlap_with_B_diagnostic",
    "selected_bit_overlap_across_ctm_seeds",
    "selected_bit_overlap_across_users",
    "delta_stolen_vs_random_same_scope",
    "delta_stolen_vs_prng_same_scope",
    "delta_stolen_vs_A_best_same_scope",
    "delta_stolen_vs_B_diagnostic_same_scope",
    "delta_unknown_vs_B_diagnostic_same_scope",
    "delta_revocation_vs_B_diagnostic_same_scope",
    "pass_stolen_improve_vs_random",
    "pass_stolen_improve_vs_prng",
    "pass_stolen_improve_vs_A_best",
    "pass_close_to_B_diagnostic",
    "pass_unknown_no_degrade",
    "pass_revocation_no_degrade",
    "pass_full1024_unchanged",
    "pass_deploy_candidate",
    "pass_overall",
]

AGG_FIELDS = [
    "selector_type",
    "map_type",
    "order",
    "burn_in",
    "reliability_source",
    "reliability_mode",
    "combine_mode",
    "eta",
    "alpha_var",
    "train_enroll_mix_weight",
    "deploy_allowed",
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
    "ctm_unweighted_eer_mean",
    "ctm_unweighted_eer_std",
    "full1024_eer_mean",
    "full1024_eer_std",
    "selected_confidence_mean",
    "selected_reliability_mean",
    "selected_bit_overlap_with_B_diagnostic_mean",
    "pass_stolen_improve_vs_random_rate",
    "pass_stolen_improve_vs_prng_rate",
    "pass_stolen_improve_vs_A_best_rate",
    "pass_close_to_B_diagnostic_rate",
    "pass_deploy_candidate_rate",
    "pass_overall_rate",
    "delta_stolen_vs_random_mean",
    "delta_stolen_vs_A_best_mean",
    "delta_stolen_vs_B_diagnostic_mean",
    "delta_unknown_vs_B_diagnostic_mean",
    "delta_revocation_vs_B_diagnostic_mean",
]


def import_b_core() -> Any:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    spec = importlib.util.spec_from_file_location("_ctm_chaotic_b_core_readonly", B_CORE_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load B core from {B_CORE_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[str(spec.name)] = module
    spec.loader.exec_module(module)
    return module


B = import_b_core()


def assert_inside_root(path: Path) -> None:
    resolved = Path(path).resolve()
    root = ROOT.resolve()
    if resolved != root and root not in resolved.parents:
        raise RuntimeError(f"refusing to write outside {root}: {resolved}")


def ensure_dirs() -> None:
    for path in (CONFIG_DIR, CACHE_DIR, RESULT_DIR):
        assert_inside_root(path)
        path.mkdir(parents=True, exist_ok=True)


def write_text_no_overwrite(path: Path, text: str) -> str:
    assert_inside_root(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        current = path.read_text(encoding="utf-8")
        if current == text:
            return "exists_identical"
        raise FileExistsError(f"refusing to overwrite existing result: {path}")
    path.write_text(text, encoding="utf-8")
    return "created"


def write_json_no_overwrite(obj: Any, path: Path) -> str:
    return write_text_no_overwrite(path, json.dumps(json_safe(obj), ensure_ascii=False, indent=2) + "\n")


def write_csv_no_overwrite(rows: list[dict[str, Any]], path: Path, fieldnames: list[str]) -> str:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=fieldnames, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    return write_text_no_overwrite(path, buffer.getvalue())


def save_reliability_cache(bundle: ReliabilityBundle, train_weight: float | None = None) -> str:
    alpha = "none" if bundle.alpha_var is None else f"{float(bundle.alpha_var):.3g}".replace(".", "p")
    weight = "" if train_weight is None else f"_tw{float(train_weight):.2g}".replace(".", "p")
    path = CACHE_DIR / f"reliability_{bundle.source}_{bundle.mode}_alpha{alpha}{weight}.npz"
    assert_inside_root(path)
    if path.exists():
        return str(path)
    np.savez(
        path,
        reliability=bundle.reliability.astype(np.float32, copy=False),
        source=bundle.source,
        mode=bundle.mode,
        alpha_var=-1.0 if bundle.alpha_var is None else float(bundle.alpha_var),
        path=bundle.path,
    )
    return str(path)


def resolve_test_embedding() -> Path:
    path = ITER2_MIX_PRIMARY if ITER2_MIX_PRIMARY.exists() else ITER2_MIX_FALLBACK
    if not path.exists():
        raise FileNotFoundError(f"iter2 mix test embedding not found: {path}")
    return path


def seed_ids_to_string(seed_ids: list[int]) -> str:
    return B.seed_ids_to_string(seed_ids)


def tag_float(value: float | None) -> str:
    if value is None:
        return "none"
    return f"{float(value):.3g}".replace(".", "p").replace("-", "m")


def mode_alpha_options() -> list[tuple[str, float | None]]:
    return [
        ("confidence_median", None),
        ("confidence_mean", None),
        ("hybrid_conf_var", 0.1),
        ("hybrid_conf_var", 0.2),
    ]


def build_reliability_bundles(source: Any, test_path: Path) -> tuple[dict[tuple[str, str, float | None, float | None], ReliabilityBundle], dict[str, Any]]:
    bundles: dict[tuple[str, str, float | None, float | None], ReliabilityBundle] = {}
    test_loaded = load_embedding_npz(test_path)
    test_user_ids = np.asarray([record.user_id for record in source.records], dtype=np.str_)
    test_paths = np.asarray([record.image_path for record in source.records], dtype=np.str_)
    train_path, searched = find_train_embedding(test_path, TRAIN_SEARCH_ROOTS)
    train_loaded = load_embedding_npz(train_path) if train_path is not None else None
    train_found = train_loaded is not None

    enroll_idx = enrollment_indices(test_user_ids, [record.impression_id for record in source.records])
    enroll_embeddings = source.embeddings[enroll_idx]

    for mode, alpha in mode_alpha_options():
        rel = compute_reliability_from_embeddings(source.embeddings, mode=mode, alpha_var=alpha)
        bundles[("R0_test_global_diagnostic", mode, alpha, None)] = make_bundle(
            source="R0_test_global_diagnostic",
            mode=mode,
            alpha_var=alpha,
            reliability=rel,
            path=str(test_path),
            uses_test_global_reliability=True,
            uses_enrollment_only=False,
            deploy_allowed=False,
            num_samples=int(source.embeddings.shape[0]),
            num_users=len(set(test_user_ids.tolist())),
            train_test_path_overlap=0,
            train_test_user_overlap=0,
            leakage_status="test_global_diagnostic_uses_all_eval_samples",
            notes="Diagnostic reproduction only; not deploy allowed.",
        )

        enroll_rel = compute_reliability_from_embeddings(enroll_embeddings, mode=mode, alpha_var=alpha)
        bundles[("R2_enrollment_only", mode, alpha, None)] = make_bundle(
            source="R2_enrollment_only",
            mode=mode,
            alpha_var=alpha,
            reliability=enroll_rel,
            path="test_protocol_enrollment_only",
            uses_test_global_reliability=False,
            uses_enrollment_only=True,
            deploy_allowed=True,
            num_samples=int(enroll_embeddings.shape[0]),
            num_users=len(set(test_user_ids[enroll_idx].tolist())),
            train_test_path_overlap=0,
            train_test_user_overlap=0,
            leakage_status="no_test_global_probe_or_impostor_statistics",
            notes="Uses only enrollment impressions available at enrollment time.",
        )

        if train_loaded is not None:
            train_rel = compute_reliability_from_embeddings(train_loaded.embeddings, mode=mode, alpha_var=alpha)
            path_overlap = overlap_count(train_loaded.image_paths, test_paths)
            user_overlap = overlap_count(train_loaded.user_ids, test_user_ids)
            bundles[("R1_train_global", mode, alpha, None)] = make_bundle(
                source="R1_train_global",
                mode=mode,
                alpha_var=alpha,
                reliability=train_rel,
                path=str(train_loaded.path),
                uses_test_global_reliability=False,
                uses_enrollment_only=False,
                deploy_allowed=True,
                num_samples=int(train_loaded.embeddings.shape[0]),
                num_users=len(set(train_loaded.user_ids.tolist())),
                train_test_path_overlap=path_overlap,
                train_test_user_overlap=user_overlap,
                leakage_status="train_only_no_test_global" if path_overlap == 0 else "warning_train_test_path_overlap",
                notes="Strict deploy reliability estimated only from train embeddings.",
            )

    if train_loaded is not None:
        for train_weight in (0.8, 0.9, 0.7):
            train_bundle = bundles[("R1_train_global", "confidence_median", None, None)]
            enroll_bundle = bundles[("R2_enrollment_only", "confidence_median", None, None)]
            mixed = normalize_score(train_bundle.reliability) * float(train_weight) + normalize_score(enroll_bundle.reliability) * (
                1.0 - float(train_weight)
            )
            mixed = normalize_score(mixed)
            bundles[("R3_train_plus_enrollment", "confidence_median", None, train_weight)] = make_bundle(
                source="R3_train_plus_enrollment",
                mode="confidence_median",
                alpha_var=None,
                reliability=mixed,
                path=f"{train_bundle.path}+test_protocol_enrollment_only",
                uses_test_global_reliability=False,
                uses_enrollment_only=True,
                deploy_allowed=True,
                num_samples=int(train_bundle.num_samples + enroll_bundle.num_samples),
                num_users=int(max(train_bundle.num_users, enroll_bundle.num_users)),
                train_test_path_overlap=train_bundle.train_test_path_overlap,
                train_test_user_overlap=train_bundle.train_test_user_overlap,
                leakage_status=train_bundle.leakage_status,
                notes=f"Normalized train reliability weight={train_weight:.1f}; enrollment weight={1.0 - train_weight:.1f}.",
            )

    rand = random_reliability(source.dim, seed=20260504)
    bundles[("R4_random_reliability_control", "random_reliability", None, None)] = make_bundle(
        source="R4_random_reliability_control",
        mode="random_reliability",
        alpha_var=None,
        reliability=rand,
        path="deterministic_random_seed_20260504",
        uses_test_global_reliability=False,
        uses_enrollment_only=False,
        deploy_allowed=False,
        num_samples=0,
        num_users=0,
        train_test_path_overlap=0,
        train_test_user_overlap=0,
        leakage_status="random_control_not_deploy_candidate",
        notes="Control vector to verify reliability gains are not arbitrary.",
    )

    for key, bundle in bundles.items():
        train_weight = key[3]
        save_reliability_cache(bundle, train_weight=train_weight)

    audit = {
        "test_embedding_path": str(test_path),
        "test_num_samples": int(test_loaded.embeddings.shape[0]),
        "test_num_users": len(set(test_loaded.user_ids.tolist())),
        "train_embedding_found": bool(train_found),
        "train_embedding_path": None if train_loaded is None else str(train_loaded.path),
        "train_num_samples": None if train_loaded is None else int(train_loaded.embeddings.shape[0]),
        "train_num_users": None if train_loaded is None else len(set(train_loaded.user_ids.tolist())),
        "train_test_path_overlap": None if train_loaded is None else overlap_count(train_loaded.image_paths, test_paths),
        "train_test_user_overlap": None if train_loaded is None else overlap_count(train_loaded.user_ids, test_user_ids),
        "train_search_roots": [str(path) for path in TRAIN_SEARCH_ROOTS],
        "train_search_trace": searched,
        "enrollment_only_num_samples": int(enroll_embeddings.shape[0]),
        "enrollment_only_num_users": len(set(test_user_ids[enroll_idx].tolist())),
        "deploy_sources_use_test_global_reliability": False,
        "checkpoint_embedding_generation_attempted": False,
        "checkpoint_embedding_generation_notes": "Not needed because train_embeddings.npz was found." if train_found else "Skipped; no safe model-loading path was required for enrollment-only deploy evidence.",
        "bundles": [bundle_metadata(bundle) for bundle in bundles.values()],
    }
    return bundles, audit


def base_config(
    group_name: str,
    selector_type: str,
    notes: str,
    map_type: str = "",
    params: dict[str, Any] | None = None,
    bundle: ReliabilityBundle | None = None,
    combine_mode: str = "",
    eta: float | None = None,
    train_enroll_mix_weight: float | None = None,
    status: str = "ok",
) -> dict[str, Any]:
    params = dict(params or {})
    return {
        "group_name": group_name,
        "base_embedding_name": BASE_NAME,
        "selector_type": selector_type,
        "map_type": map_type,
        "G": G_BITS,
        "params": params,
        "reliability_source": "" if bundle is None else bundle.source,
        "reliability_source_path": "" if bundle is None else bundle.path,
        "reliability_mode": "" if bundle is None else bundle.mode,
        "combine_mode": combine_mode,
        "eta": eta,
        "alpha_var": None if bundle is None else bundle.alpha_var,
        "train_enroll_mix_weight": train_enroll_mix_weight,
        "uses_test_global_reliability": False if bundle is None else bundle.uses_test_global_reliability,
        "uses_enrollment_only": False if bundle is None else bundle.uses_enrollment_only,
        "deploy_allowed": False if bundle is None else bundle.deploy_allowed,
        "num_reliability_samples": 0 if bundle is None else bundle.num_samples,
        "num_reliability_users": 0 if bundle is None else bundle.num_users,
        "train_test_path_overlap": 0 if bundle is None else bundle.train_test_path_overlap,
        "train_test_user_overlap": 0 if bundle is None else bundle.train_test_user_overlap,
        "reliability_leakage_status": "not_applicable_no_reliability" if bundle is None else bundle.leakage_status,
        "reliability_array": None if bundle is None else bundle.reliability,
        "notes": notes,
        "status": status,
    }


def make_configs(bundles: dict[tuple[str, str, float | None, float | None], ReliabilityBundle]) -> list[dict[str, Any]]:
    configs = [
        base_config("D0_random_baseline", "random", "Random selected-bit CTM baseline."),
        base_config("D1_PRNG_control", "prng_control", "PRNG selected-bit control."),
        base_config(
            "D2_A_best_pure_chaos",
            "chaos",
            "A-best pure Chebyshev chaos selector.",
            map_type="chebyshev",
            params={"order": 5, "burn_in": 100},
        ),
    ]
    diag_bundle = bundles[("R0_test_global_diagnostic", "confidence_median", None, None)]
    configs.append(
        base_config(
            "D3_B_best_test_global_diagnostic",
            "confidence_chaos",
            "Diagnostic B-best reproduction; uses test-global reliability and is not deploy allowed.",
            map_type="chebyshev",
            params={"order": 5, "burn_in": 100},
            bundle=diag_bundle,
            combine_mode="rank_fusion",
            eta=0.05,
        )
    )

    etas = (0.03, 0.05, 0.08, 0.10)
    for source_name, prefix in (
        ("R1_train_global", "D4_B_deploy_train_global"),
        ("R2_enrollment_only", "D5_B_deploy_enrollment_only"),
    ):
        for mode, alpha in mode_alpha_options():
            bundle = bundles.get((source_name, mode, alpha, None))
            if bundle is None:
                continue
            for eta in etas:
                suffix = f"{mode}_a{tag_float(alpha)}_eta{tag_float(eta)}"
                configs.append(
                    base_config(
                        f"{prefix}_{suffix}",
                        "confidence_chaos",
                        f"Deploy candidate using {source_name} reliability.",
                        map_type="chebyshev",
                        params={"order": 5, "burn_in": 100},
                        bundle=bundle,
                        combine_mode="rank_fusion",
                        eta=eta,
                    )
                )

    for train_weight in (0.8, 0.9, 0.7):
        bundle = bundles.get(("R3_train_plus_enrollment", "confidence_median", None, train_weight))
        if bundle is None:
            continue
        for eta in (0.03, 0.05, 0.08):
            configs.append(
                base_config(
                    f"D6_B_deploy_train_plus_enrollment_tw{tag_float(train_weight)}_eta{tag_float(eta)}",
                    "confidence_chaos",
                    "Deploy candidate using train plus enrollment reliability fusion.",
                    map_type="chebyshev",
                    params={"order": 5, "burn_in": 100},
                    bundle=bundle,
                    combine_mode="rank_fusion",
                    eta=eta,
                    train_enroll_mix_weight=train_weight,
                )
            )

    rand_bundle = bundles[("R4_random_reliability_control", "random_reliability", None, None)]
    configs.append(
        base_config(
            "D7_random_reliability_control",
            "confidence_chaos",
            "Random reliability control; not deploy allowed.",
            map_type="chebyshev",
            params={"order": 5, "burn_in": 100},
            bundle=rand_bundle,
            combine_mode="rank_fusion",
            eta=0.05,
        )
    )
    return configs


def make_settings(configs: list[dict[str, Any]], include_large50: bool = False) -> list[dict[str, Any]]:
    groups = sorted(str(config["group_name"]) for config in configs)
    settings: list[dict[str, Any]] = []
    for offset in (0, 10, 20, 30):
        settings.append(
            {
                "eval_scope": "core_window",
                "scope_label": f"window_{offset}_{offset + 9}",
                "eval_scope_group": "core_window",
                "seed_prefix": SEED_PREFIX,
                "ctm_seed_offset": int(offset),
                "ctm_seed_ids": list(range(offset, offset + 10)),
                "groups": groups,
            }
        )
    settings.append(
        {
            "eval_scope": "large_seed",
            "scope_label": "large_30",
            "eval_scope_group": "large_seed",
            "seed_prefix": SEED_PREFIX,
            "ctm_seed_offset": 0,
            "ctm_seed_ids": list(range(30)),
            "groups": groups,
        }
    )
    if include_large50:
        settings.append(
            {
                "eval_scope": "large_seed",
                "scope_label": "large_50",
                "eval_scope_group": "large_seed",
                "seed_prefix": SEED_PREFIX,
                "ctm_seed_offset": 0,
                "ctm_seed_ids": list(range(50)),
                "groups": groups,
            }
        )
    return settings


def same_scope_key(row: dict[str, Any]) -> tuple[str, str]:
    return (str(row["base_embedding_name"]), str(row["setting_key"]))


def mean_overlap(indices_a: np.ndarray, indices_b: np.ndarray, G: int) -> float:
    return float(np.intersect1d(indices_a, indices_b, assume_unique=False).size / float(max(int(G), 1)))


def selected_overlap_with_reference(source: Any, config: dict[str, Any], reference: dict[str, Any], setting: dict[str, Any]) -> float:
    values: list[float] = []
    for seed_index in [int(item) for item in setting["ctm_seed_ids"]]:
        key = B.ctm_master_key(seed_index, str(setting["seed_prefix"]))
        for user_id in source.users:
            selected = B.get_selected_indices(config, user_id, B.VERSION_ID, key, source.dim)
            ref_selected = B.get_selected_indices(reference, user_id, B.VERSION_ID, key, source.dim)
            values.append(mean_overlap(selected, ref_selected, int(config["G"])))
    return float(mean(values)) if values else math.nan


def evaluate_config_setting(
    source: Any,
    full_metrics: dict[str, float],
    config: dict[str, Any],
    setting: dict[str, Any],
    b_diag_config: dict[str, Any],
) -> dict[str, Any]:
    seed_ids = [int(item) for item in setting["ctm_seed_ids"]]
    seed_prefix = str(setting["seed_prefix"])
    params = dict(config.get("params", {}))
    row: dict[str, Any] = {
        "group_name": str(config["group_name"]),
        "eval_scope": str(setting["eval_scope"]),
        "eval_scope_group": str(setting["eval_scope_group"]),
        "scope_label": str(setting["scope_label"]),
        "setting_key": f"{setting['eval_scope']}::{setting['scope_label']}::{seed_prefix}::{seed_ids_to_string(seed_ids)}",
        "base_embedding_name": source.name,
        "base_embedding_path": str(source.path),
        "selector_type": str(config["selector_type"]),
        "map_type": str(config.get("map_type") or ""),
        "order": params.get("order"),
        "burn_in": params.get("burn_in"),
        "G": int(config["G"]),
        "reliability_source": str(config.get("reliability_source") or ""),
        "reliability_source_path": str(config.get("reliability_source_path") or ""),
        "reliability_mode": str(config.get("reliability_mode") or ""),
        "combine_mode": str(config.get("combine_mode") or ""),
        "eta": config.get("eta"),
        "alpha_var": config.get("alpha_var"),
        "train_enroll_mix_weight": config.get("train_enroll_mix_weight"),
        "uses_test_global_reliability": bool(config.get("uses_test_global_reliability")),
        "uses_enrollment_only": bool(config.get("uses_enrollment_only")),
        "deploy_allowed": bool(config.get("deploy_allowed")),
        "num_reliability_samples": int(config.get("num_reliability_samples") or 0),
        "num_reliability_users": int(config.get("num_reliability_users") or 0),
        "train_test_path_overlap": int(config.get("train_test_path_overlap") or 0),
        "train_test_user_overlap": int(config.get("train_test_user_overlap") or 0),
        "reliability_leakage_status": str(config.get("reliability_leakage_status") or ""),
        "confidence_type": "abs(raw_embedding); per-sample mean-normalized for weighted distance",
        "confidence_power": float(CONFIDENCE_POWER),
        "num_ctm_seeds": int(len(seed_ids)),
        "ctm_seed_offset": int(setting["ctm_seed_offset"]),
        "ctm_seed_ids": seed_ids_to_string(seed_ids),
        "seed_prefix": seed_prefix,
        "status": str(config.get("status") or "ok"),
        "notes": str(config.get("notes", "")),
        "confidence_mean": float(np.mean(source.raw_confidence)),
        "confidence_std": float(np.std(source.raw_confidence)),
        "delta_stolen_vs_random_same_scope": math.nan,
        "delta_stolen_vs_prng_same_scope": math.nan,
        "delta_stolen_vs_A_best_same_scope": math.nan,
        "delta_stolen_vs_B_diagnostic_same_scope": math.nan,
        "delta_unknown_vs_B_diagnostic_same_scope": math.nan,
        "delta_revocation_vs_B_diagnostic_same_scope": math.nan,
        "pass_stolen_improve_vs_random": False,
        "pass_stolen_improve_vs_prng": False,
        "pass_stolen_improve_vs_A_best": False,
        "pass_close_to_B_diagnostic": False,
        "pass_unknown_no_degrade": False,
        "pass_revocation_no_degrade": False,
        "pass_full1024_unchanged": False,
        "pass_deploy_candidate": False,
        "pass_overall": False,
    }
    row.update(full_metrics)

    if row["status"] != "ok":
        return row

    seed_rows = [B.evaluate_seed(source, config, seed_index, seed_prefix) for seed_index in seed_ids]
    row.update(B.aggregate_seed_rows(seed_rows))
    diagnostics = B.selection_diagnostics(source, config, setting)
    row.update(diagnostics)
    row["selected_bit_overlap_with_B_diagnostic"] = selected_overlap_with_reference(source, config, b_diag_config, setting)
    return row


def add_deltas_and_pass_flags(rows: list[dict[str, Any]]) -> None:
    random_by_scope: dict[tuple[str, str], dict[str, Any]] = {}
    prng_by_scope: dict[tuple[str, str], dict[str, Any]] = {}
    a_best_by_scope: dict[tuple[str, str], dict[str, Any]] = {}
    b_diag_by_scope: dict[tuple[str, str], dict[str, Any]] = {}
    for row in rows:
        if row.get("status") != "ok":
            continue
        key = same_scope_key(row)
        if row["group_name"] == "D0_random_baseline":
            random_by_scope[key] = row
        elif row["group_name"] == "D1_PRNG_control":
            prng_by_scope[key] = row
        elif row["group_name"] == "D2_A_best_pure_chaos":
            a_best_by_scope[key] = row
        elif row["group_name"] == "D3_B_best_test_global_diagnostic":
            b_diag_by_scope[key] = row

    for row in rows:
        if row.get("status") != "ok":
            continue
        key = same_scope_key(row)
        random_row = random_by_scope[key]
        prng_row = prng_by_scope[key]
        a_row = a_best_by_scope[key]
        b_row = b_diag_by_scope[key]
        row["delta_stolen_vs_random_same_scope"] = float(row["stolen_key_eer"] - random_row["stolen_key_eer"])
        row["delta_stolen_vs_prng_same_scope"] = float(row["stolen_key_eer"] - prng_row["stolen_key_eer"])
        row["delta_stolen_vs_A_best_same_scope"] = float(row["stolen_key_eer"] - a_row["stolen_key_eer"])
        row["delta_stolen_vs_B_diagnostic_same_scope"] = float(row["stolen_key_eer"] - b_row["stolen_key_eer"])
        row["delta_unknown_vs_B_diagnostic_same_scope"] = float(row["unknown_key_eer"] - b_row["unknown_key_eer"])
        row["delta_revocation_vs_B_diagnostic_same_scope"] = float(
            row["revocation_unlinkability"] - b_row["revocation_unlinkability"]
        )

        is_candidate = bool(row["deploy_allowed"]) and not bool(row["uses_test_global_reliability"])
        row["pass_stolen_improve_vs_random"] = bool(is_candidate and float(row["stolen_key_eer"]) < float(random_row["stolen_key_eer"]))
        row["pass_stolen_improve_vs_prng"] = bool(is_candidate and float(row["stolen_key_eer"]) < float(prng_row["stolen_key_eer"]))
        row["pass_stolen_improve_vs_A_best"] = bool(is_candidate and float(row["stolen_key_eer"]) < float(a_row["stolen_key_eer"]))
        row["pass_close_to_B_diagnostic"] = bool(
            float(row["stolen_key_eer"]) <= float(b_row["stolen_key_eer"]) + CLOSE_TO_B_TOL
        )
        row["pass_unknown_no_degrade"] = bool(float(row["unknown_key_eer"]) <= UNKNOWN_MAX_DEPLOY)
        row["pass_revocation_no_degrade"] = bool(float(row["revocation_unlinkability"]) >= REVOCATION_MIN_DEPLOY)
        row["pass_full1024_unchanged"] = bool(abs(float(row["full1024_eer"]) - FULL1024_REFERENCE) <= FULL1024_TOL)
        row["pass_deploy_candidate"] = bool(
            is_candidate
            and row["pass_stolen_improve_vs_random"]
            and row["pass_stolen_improve_vs_prng"]
            and row["pass_stolen_improve_vs_A_best"]
            and row["pass_unknown_no_degrade"]
            and row["pass_revocation_no_degrade"]
            and row["pass_full1024_unchanged"]
        )
        row["pass_overall"] = bool(row["pass_deploy_candidate"])


def safe_std(values: list[float]) -> float:
    return float(pstdev(values)) if len(values) > 1 else 0.0


def numeric_values(items: list[dict[str, Any]], key: str) -> list[float]:
    out: list[float] = []
    for row in items:
        value = row.get(key)
        if value not in (None, ""):
            out.append(float(value))
    return out


def aggregate_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}

    def add(row: dict[str, Any], group_name: str) -> None:
        key = (
            row["selector_type"],
            row["map_type"],
            row.get("order"),
            row.get("burn_in"),
            row.get("reliability_source") or "",
            row.get("reliability_mode") or "",
            row.get("combine_mode") or "",
            row.get("eta"),
            row.get("alpha_var"),
            row.get("train_enroll_mix_weight"),
            bool(row.get("deploy_allowed")),
            group_name,
        )
        groups.setdefault(key, []).append(row)

    for row in rows:
        if row.get("status") != "ok":
            continue
        add(row, str(row["eval_scope_group"]))
        if row["eval_scope"] == "core_window":
            add(row, "all_core_like")

    output: list[dict[str, Any]] = []
    for key, items in sorted(groups.items(), key=lambda item: tuple(str(x) for x in item[0])):
        stolen = numeric_values(items, "stolen_key_eer")
        weighted = numeric_values(items, "ctm_weighted_eer")
        unknown = numeric_values(items, "unknown_key_eer")
        rev = numeric_values(items, "revocation_unlinkability")
        unweighted = numeric_values(items, "ctm_unweighted_eer")
        full = numeric_values(items, "full1024_eer")
        selected_conf = numeric_values(items, "selected_confidence_mean")
        selected_rel = numeric_values(items, "selected_reliability_mean")
        overlap_b = numeric_values(items, "selected_bit_overlap_with_B_diagnostic")
        row = {
            "selector_type": key[0],
            "map_type": key[1],
            "order": key[2],
            "burn_in": key[3],
            "reliability_source": key[4],
            "reliability_mode": key[5],
            "combine_mode": key[6],
            "eta": key[7],
            "alpha_var": key[8],
            "train_enroll_mix_weight": key[9],
            "deploy_allowed": key[10],
            "eval_scope_group": key[11],
            "n_runs": int(len(items)),
            "stolen_key_eer_mean": float(mean(stolen)),
            "stolen_key_eer_std": safe_std(stolen),
            "stolen_key_eer_min": float(min(stolen)),
            "stolen_key_eer_max": float(max(stolen)),
            "stolen_key_eer_median": float(median(stolen)),
            "ctm_weighted_eer_mean": float(mean(weighted)),
            "ctm_weighted_eer_std": safe_std(weighted),
            "unknown_key_eer_mean": float(mean(unknown)),
            "unknown_key_eer_std": safe_std(unknown),
            "revocation_unlinkability_mean": float(mean(rev)),
            "revocation_unlinkability_std": safe_std(rev),
            "ctm_unweighted_eer_mean": float(mean(unweighted)),
            "ctm_unweighted_eer_std": safe_std(unweighted),
            "full1024_eer_mean": float(mean(full)),
            "full1024_eer_std": safe_std(full),
            "selected_confidence_mean": float(mean(selected_conf)),
            "selected_reliability_mean": float(mean(selected_rel)) if selected_rel else None,
            "selected_bit_overlap_with_B_diagnostic_mean": float(mean(overlap_b)) if overlap_b else None,
            "pass_stolen_improve_vs_random_rate": float(mean(float(row["pass_stolen_improve_vs_random"]) for row in items)),
            "pass_stolen_improve_vs_prng_rate": float(mean(float(row["pass_stolen_improve_vs_prng"]) for row in items)),
            "pass_stolen_improve_vs_A_best_rate": float(mean(float(row["pass_stolen_improve_vs_A_best"]) for row in items)),
            "pass_close_to_B_diagnostic_rate": float(mean(float(row["pass_close_to_B_diagnostic"]) for row in items)),
            "pass_deploy_candidate_rate": float(mean(float(row["pass_deploy_candidate"]) for row in items)),
            "pass_overall_rate": float(mean(float(row["pass_overall"]) for row in items)),
            "delta_stolen_vs_random_mean": float(mean(numeric_values(items, "delta_stolen_vs_random_same_scope"))),
            "delta_stolen_vs_A_best_mean": float(mean(numeric_values(items, "delta_stolen_vs_A_best_same_scope"))),
            "delta_stolen_vs_B_diagnostic_mean": float(mean(numeric_values(items, "delta_stolen_vs_B_diagnostic_same_scope"))),
            "delta_unknown_vs_B_diagnostic_mean": float(mean(numeric_values(items, "delta_unknown_vs_B_diagnostic_same_scope"))),
            "delta_revocation_vs_B_diagnostic_mean": float(mean(numeric_values(items, "delta_revocation_vs_B_diagnostic_same_scope"))),
        }
        output.append(row)
    return output


def agg_match(aggregate: list[dict[str, Any]], row: dict[str, Any] | None, scope: str) -> dict[str, Any] | None:
    if row is None:
        return None
    for item in aggregate:
        if (
            item["selector_type"] == row["selector_type"]
            and item["map_type"] == row["map_type"]
            and item.get("order") == row.get("order")
            and item.get("burn_in") == row.get("burn_in")
            and item.get("reliability_source") == row.get("reliability_source")
            and item.get("reliability_mode") == row.get("reliability_mode")
            and item.get("combine_mode") == row.get("combine_mode")
            and item.get("eta") == row.get("eta")
            and item.get("alpha_var") == row.get("alpha_var")
            and item.get("train_enroll_mix_weight") == row.get("train_enroll_mix_weight")
            and item["eval_scope_group"] == scope
        ):
            return item
    return None


def best_aggregate(
    aggregate: list[dict[str, Any]],
    reliability_source: str | None = None,
    deploy_allowed: bool | None = None,
    scope: str = "core_window",
) -> dict[str, Any] | None:
    candidates = [
        row
        for row in aggregate
        if row["eval_scope_group"] == scope
        and row["selector_type"] == "confidence_chaos"
        and (reliability_source is None or row["reliability_source"] == reliability_source)
        and (deploy_allowed is None or bool(row["deploy_allowed"]) == bool(deploy_allowed))
    ]
    if not candidates:
        return None
    return min(candidates, key=lambda row: float(row["stolen_key_eer_mean"]))


def exact_aggregate(
    aggregate: list[dict[str, Any]],
    selector_type: str,
    reliability_source: str = "",
    scope: str = "core_window",
) -> dict[str, Any] | None:
    for row in aggregate:
        if (
            row["eval_scope_group"] == scope
            and row["selector_type"] == selector_type
            and row.get("reliability_source", "") == reliability_source
        ):
            return row
    return None


def deploy_passes(core: dict[str, Any] | None, large: dict[str, Any] | None) -> bool:
    if core is None or large is None:
        return False
    return bool(
        bool(core["deploy_allowed"])
        and float(core["stolen_key_eer_mean"]) < A_BEST_CORE_REFERENCE
        and float(large["stolen_key_eer_mean"]) < A_BEST_LARGE30_REFERENCE
        and float(core["unknown_key_eer_mean"]) <= UNKNOWN_MAX_DEPLOY
        and float(large["unknown_key_eer_mean"]) <= UNKNOWN_MAX_DEPLOY
        and float(core["revocation_unlinkability_mean"]) >= REVOCATION_MIN_DEPLOY
        and float(large["revocation_unlinkability_mean"]) >= REVOCATION_MIN_DEPLOY
        and abs(float(core["full1024_eer_mean"]) - FULL1024_REFERENCE) <= FULL1024_TOL
        and abs(float(large["full1024_eer_mean"]) - FULL1024_REFERENCE) <= FULL1024_TOL
    )


def row_brief(row: dict[str, Any] | None) -> dict[str, Any] | None:
    if row is None:
        return None
    keys = [
        "group_name",
        "selector_type",
        "map_type",
        "order",
        "burn_in",
        "reliability_source",
        "reliability_mode",
        "combine_mode",
        "eta",
        "alpha_var",
        "train_enroll_mix_weight",
        "eval_scope_group",
        "n_runs",
        "stolen_key_eer_mean",
        "unknown_key_eer_mean",
        "revocation_unlinkability_mean",
        "delta_stolen_vs_B_diagnostic_mean",
        "pass_deploy_candidate_rate",
        "pass_overall_rate",
    ]
    return {key: row.get(key) for key in keys if key in row}


def build_baseline_reproduction(aggregate: list[dict[str, Any]]) -> dict[str, Any]:
    random_core = exact_aggregate(aggregate, "random", scope="core_window")
    prng_core = exact_aggregate(aggregate, "prng_control", scope="core_window")
    a_core = exact_aggregate(aggregate, "chaos", scope="core_window")
    b_core = best_aggregate(aggregate, reliability_source="R0_test_global_diagnostic", scope="core_window")
    b_large = best_aggregate(aggregate, reliability_source="R0_test_global_diagnostic", scope="large_seed")
    return {
        "random_core_mean": None if random_core is None else random_core["stolen_key_eer_mean"],
        "random_target": RANDOM_CORE_REFERENCE,
        "random_delta": None if random_core is None else float(random_core["stolen_key_eer_mean"] - RANDOM_CORE_REFERENCE),
        "prng_core_mean": None if prng_core is None else prng_core["stolen_key_eer_mean"],
        "prng_target": PRNG_CORE_REFERENCE,
        "prng_delta": None if prng_core is None else float(prng_core["stolen_key_eer_mean"] - PRNG_CORE_REFERENCE),
        "A_best_core_mean": None if a_core is None else a_core["stolen_key_eer_mean"],
        "A_best_target": A_BEST_CORE_REFERENCE,
        "A_best_delta": None if a_core is None else float(a_core["stolen_key_eer_mean"] - A_BEST_CORE_REFERENCE),
        "B_diagnostic_core_mean": None if b_core is None else b_core["stolen_key_eer_mean"],
        "B_diagnostic_target": B_DIAG_CORE_REFERENCE,
        "B_diagnostic_delta": None if b_core is None else float(b_core["stolen_key_eer_mean"] - B_DIAG_CORE_REFERENCE),
        "B_diagnostic_large30": None if b_large is None else b_large["stolen_key_eer_mean"],
        "full1024_eer": None if random_core is None else random_core["full1024_eer_mean"],
        "status": "ok"
        if all(
            item is not None
            for item in (random_core, prng_core, a_core, b_core)
        )
        and abs(float(random_core["full1024_eer_mean"]) - FULL1024_REFERENCE) <= FULL1024_TOL
        else "reproduction_incomplete",
    }


def build_summary(
    rows: list[dict[str, Any]],
    aggregate: list[dict[str, Any]],
    input_embeddings: dict[str, Any],
    reliability_audit: dict[str, Any],
) -> dict[str, Any]:
    baseline = build_baseline_reproduction(aggregate)
    best_diag = best_aggregate(aggregate, reliability_source="R0_test_global_diagnostic")
    best_train = best_aggregate(aggregate, reliability_source="R1_train_global")
    best_enroll = best_aggregate(aggregate, reliability_source="R2_enrollment_only")
    best_mix = best_aggregate(aggregate, reliability_source="R3_train_plus_enrollment")
    best_deploy = best_aggregate(aggregate, deploy_allowed=True)
    best_deploy_large = agg_match(aggregate, best_deploy, "large_seed")
    best_diag_large = agg_match(aggregate, best_diag, "large_seed")

    deploy_ok = deploy_passes(best_deploy, best_deploy_large)
    strong = bool(
        best_deploy is not None
        and best_deploy_large is not None
        and float(best_deploy["stolen_key_eer_mean"]) <= STRONG_DEPLOY_EER
        and float(best_deploy_large["stolen_key_eer_mean"]) <= STRONG_DEPLOY_EER
        and deploy_ok
    )
    acceptable = bool(
        best_deploy is not None
        and best_deploy_large is not None
        and float(best_deploy["stolen_key_eer_mean"]) <= ACCEPTABLE_DEPLOY_EER
        and float(best_deploy_large["stolen_key_eer_mean"]) <= ACCEPTABLE_DEPLOY_EER
        and deploy_ok
    )
    train_ok = deploy_passes(best_train, agg_match(aggregate, best_train, "large_seed"))
    enroll_ok = deploy_passes(best_enroll, agg_match(aggregate, best_enroll, "large_seed"))
    train_found = bool(reliability_audit.get("train_embedding_found"))

    if deploy_ok and acceptable:
        recommendation = (
            "B-best can be upgraded from diagnostic to deployable under the best non-test-global reliability source; "
            f"use {best_deploy['reliability_source']} / {best_deploy['reliability_mode']} / eta={best_deploy['eta']}."
        )
    elif deploy_ok:
        recommendation = (
            "A deploy-allowed reliability source beats A-best and preserves unknown/revocation, but it is not within "
            "the acceptable <=0.0755 band; keep the conclusion conservative and tune reliability estimation next."
        )
    elif best_deploy is not None:
        recommendation = (
            "B diagnostic reproduces, but the best deploy-allowed reliability source does not satisfy the full deploy "
            "guardrail; keep B-best as diagnostic and redesign train/enrollment reliability."
        )
    else:
        recommendation = "No deploy-allowed B candidate was available; use A-best or rerun after train/enrollment reliability is available."

    deploy_vs_diag = {
        "best_deploy_core": row_brief(best_deploy),
        "best_deploy_large": row_brief(best_deploy_large),
        "diagnostic_core": row_brief(best_diag),
        "diagnostic_large": row_brief(best_diag_large),
        "delta_core_stolen": None
        if best_deploy is None or best_diag is None
        else float(best_deploy["stolen_key_eer_mean"] - best_diag["stolen_key_eer_mean"]),
        "delta_large_stolen": None
        if best_deploy_large is None or best_diag_large is None
        else float(best_deploy_large["stolen_key_eer_mean"] - best_diag_large["stolen_key_eer_mean"]),
        "delta_core_unknown": None
        if best_deploy is None or best_diag is None
        else float(best_deploy["unknown_key_eer_mean"] - best_diag["unknown_key_eer_mean"]),
        "delta_core_revocation": None
        if best_deploy is None or best_diag is None
        else float(best_deploy["revocation_unlinkability_mean"] - best_diag["revocation_unlinkability_mean"]),
    }

    key_findings = {
        "1_random_PRNG_A_best_B_diagnostic_reproduced": baseline,
        "2_train_embedding_found": train_found,
        "3_train_global_reliability_available": bool(best_train is not None),
        "4_enrollment_only_reliability_available": bool(best_enroll is not None),
        "5_train_global_better_than_A_best": train_ok,
        "6_enrollment_only_better_than_A_best": enroll_ok,
        "7_deploy_allowed_core_le_0_0755_exists": acceptable,
        "8_deploy_allowed_core_le_0_0745_exists": strong,
        "9_deploy_vs_diagnostic": deploy_vs_diag,
        "10_best_deploy_reliability_source": None if best_deploy is None else best_deploy["reliability_source"],
        "11_best_deploy_reliability_mode": None if best_deploy is None else best_deploy["reliability_mode"],
        "12_best_deploy_eta": None if best_deploy is None else best_deploy["eta"],
        "13_upgrade_B_best_to_deployable_main_scheme": bool(deploy_ok and acceptable),
        "14_next_step_if_not": "Tune or redesign train/enrollment reliability; do not rely on test-global reliability." if not (deploy_ok and acceptable) else "Run larger seed stability and cross-dataset deploy checks.",
    }

    return {
        "config": {
            "mode": "B-deploy reliability source validation",
            "mode_line": MODE_LINE,
            "raw_embedding_modified": False,
            "raw_binary_modified": False,
            "raw_confidence_modified": False,
            "training": False,
            "confidence_gate": False,
            "G": G_BITS,
            "confidence_power": CONFIDENCE_POWER,
            "seed_prefix": SEED_PREFIX,
            "deploy_unknown_max": UNKNOWN_MAX_DEPLOY,
            "deploy_revocation_min": REVOCATION_MIN_DEPLOY,
        },
        "input_embeddings": input_embeddings,
        "reliability_sources": reliability_audit.get("bundles", []),
        "reliability_source_audit": reliability_audit,
        "baseline_reproduction": baseline,
        "rows": rows,
        "aggregate": aggregate,
        "best_diagnostic": row_brief(best_diag),
        "best_train_global": row_brief(best_train),
        "best_enrollment_only": row_brief(best_enroll),
        "best_train_plus_enrollment": row_brief(best_mix),
        "best_deploy_overall": row_brief(best_deploy),
        "deploy_vs_diagnostic": deploy_vs_diag,
        "decision_flags": {
            "train_embedding_found": train_found,
            "train_global_deploy_passes": train_ok,
            "enrollment_only_deploy_passes": enroll_ok,
            "best_deploy_passes": deploy_ok,
            "strong_deploy_candidate": strong,
            "acceptable_deploy_candidate": acceptable,
            "upgrade_B_best_to_deployable_main_scheme": bool(deploy_ok and acceptable),
        },
        "key_findings": key_findings,
        "recommendation": recommendation,
        "new_files": collect_file_list(),
    }


def write_config_payload(input_embeddings: dict[str, Any], configs: list[dict[str, Any]], settings: list[dict[str, Any]], audit: dict[str, Any]) -> None:
    payload = {
        "mode_line": MODE_LINE,
        "input_embeddings": input_embeddings,
        "reliability_source_audit": audit,
        "num_configs": len(configs),
        "configs": [{key: value for key, value in config.items() if key != "reliability_array"} for config in configs],
        "settings": settings,
        "forbidden": [
            "training",
            "raw embedding modification",
            "raw binary modification",
            "KC-NCT",
            "KeyEncoder",
            "NeuralChaosBlock",
            "confidence gate",
            "trainable chaos block",
            "overwriting old results",
            "test-global reliability for deploy candidates",
        ],
    }
    write_json_no_overwrite(payload, CONFIG_JSON)


def collect_file_list() -> list[str]:
    return [str(path) for path in sorted(ROOT.rglob("*")) if path.is_file() and "__pycache__" not in path.parts]


def parse_max_rows() -> int | None:
    if "--max-rows" not in sys.argv:
        return None
    idx = sys.argv.index("--max-rows")
    if idx + 1 >= len(sys.argv):
        raise ValueError("--max-rows requires an integer")
    return int(sys.argv[idx + 1])


def print_agg(prefix: str, row: dict[str, Any] | None, large: dict[str, Any] | None = None) -> None:
    if row is None:
        print(f"  {prefix}: unavailable", flush=True)
        return
    large_text = "" if large is None else f" large_30={large['stolen_key_eer_mean']:.6f}"
    print(
        f"  {prefix}: core={row['stolen_key_eer_mean']:.6f}{large_text} "
        f"source={row.get('reliability_source') or '-'} mode={row.get('reliability_mode') or '-'} "
        f"eta={row.get('eta') or '-'} alpha={row.get('alpha_var') if row.get('alpha_var') is not None else '-'} "
        f"unknown={row['unknown_key_eer_mean']:.6f} rev={row['revocation_unlinkability_mean']:.6f}",
        flush=True,
    )


def print_final_report(summary: dict[str, Any]) -> None:
    print("\n新增文件列表:", flush=True)
    for path in collect_file_list():
        print(f"  {path}", flush=True)

    audit = summary["reliability_source_audit"]
    print("\nreliability source audit:", flush=True)
    print(f"  train_embedding_found={audit['train_embedding_found']} path={audit.get('train_embedding_path')}", flush=True)
    print(f"  train_test_path_overlap={audit.get('train_test_path_overlap')} train_test_user_overlap={audit.get('train_test_user_overlap')}", flush=True)
    print(f"  enrollment_only_samples={audit['enrollment_only_num_samples']}", flush=True)

    repro = summary["baseline_reproduction"]
    print("\nrandom / PRNG / A-best / B diagnostic 复现结果:", flush=True)
    print(f"  random core={repro['random_core_mean']:.6f}", flush=True)
    print(f"  PRNG core={repro['prng_core_mean']:.6f}", flush=True)
    print(f"  A-best core={repro['A_best_core_mean']:.6f}", flush=True)
    print(f"  B diagnostic core={repro['B_diagnostic_core_mean']:.6f} large_30={repro['B_diagnostic_large30']:.6f}", flush=True)

    aggregate = summary["aggregate"]
    best_train = summary["best_train_global"]
    best_enroll = summary["best_enrollment_only"]
    best_mix = summary["best_train_plus_enrollment"]
    best_deploy = summary["best_deploy_overall"]
    print("\ntrain_global 最佳结果:", flush=True)
    print_agg("train_global", best_train, agg_match(aggregate, best_train, "large_seed"))
    print("\nenrollment_only 最佳结果:", flush=True)
    print_agg("enrollment_only", best_enroll, agg_match(aggregate, best_enroll, "large_seed"))
    print("\ntrain_plus_enrollment 最佳结果:", flush=True)
    print_agg("train_plus_enrollment", best_mix, agg_match(aggregate, best_mix, "large_seed"))
    print("\nbest deploy vs B diagnostic:", flush=True)
    print_agg("best_deploy", best_deploy, agg_match(aggregate, best_deploy, "large_seed"))
    print_agg("B_diagnostic", summary["best_diagnostic"], agg_match(aggregate, summary["best_diagnostic"], "large_seed"))
    d = summary["deploy_vs_diagnostic"]
    print(f"  delta_core={d['delta_core_stolen']} delta_large={d['delta_large_stolen']}", flush=True)

    flags = summary["decision_flags"]
    print("\n判定:", flush=True)
    print(f"  是否通过 deploy 判定: {flags['best_deploy_passes']}", flush=True)
    print(f"  是否 strong deploy candidate: {flags['strong_deploy_candidate']}", flush=True)
    print(f"  是否 acceptable deploy candidate: {flags['acceptable_deploy_candidate']}", flush=True)
    print(f"  是否建议把 B-best 升级为 deployable 主方案: {flags['upgrade_B_best_to_deployable_main_scheme']}", flush=True)
    print(f"  一句话结论: {summary['recommendation']}", flush=True)


def main() -> None:
    print(MODE_LINE, flush=True)
    if "--report-only" in sys.argv:
        with open(SUMMARY_JSON, "r", encoding="utf-8") as handle:
            print_final_report(json.load(handle))
        return

    ensure_dirs()
    test_path = resolve_test_embedding()
    source = B.load_embedding_source(BASE_NAME, test_path)
    bundles, audit = build_reliability_bundles(source, test_path)
    configs = make_configs(bundles)
    settings = make_settings(configs, include_large50=("--large-50" in sys.argv))
    b_diag_config = next(config for config in configs if config["group_name"] == "D3_B_best_test_global_diagnostic")
    input_embeddings = {
        "base_embedding_name": BASE_NAME,
        "test_embedding_path": str(test_path),
        "train_embedding_path": audit.get("train_embedding_path"),
    }

    if "--dry-run" not in sys.argv:
        write_config_payload(input_embeddings, configs, settings, audit)
        write_json_no_overwrite(audit, AUDIT_JSON)

    full_metrics = B.compute_full1024_metrics(source)
    rows: list[dict[str, Any]] = []
    total_rows = len(configs) * len(settings)
    max_rows = parse_max_rows()
    if max_rows is not None:
        total_rows = min(total_rows, max_rows)
    print(f"B_deploy_rows={total_rows} configs={len(configs)} settings={len(settings)}", flush=True)

    done = 0
    stop = False
    for setting in settings:
        print(
            f"\nsetting {setting['eval_scope']} {setting['scope_label']} "
            f"prefix={setting['seed_prefix']} seeds={seed_ids_to_string(setting['ctm_seed_ids'])}",
            flush=True,
        )
        for config in configs:
            row = evaluate_config_setting(source, full_metrics, config, setting, b_diag_config)
            rows.append(row)
            done += 1
            print(
                f"  [{done:03d}/{total_rows}] {row['group_name']} {row['scope_label']} "
                f"stolen={row.get('stolen_key_eer', math.nan):.6f} "
                f"unknown={row.get('unknown_key_eer', math.nan):.6f} "
                f"rev={row.get('revocation_unlinkability', math.nan):.6f}",
                flush=True,
            )
            if max_rows is not None and done >= max_rows:
                stop = True
                break
        if stop:
            break

    add_deltas_and_pass_flags(rows)
    if max_rows is not None:
        print("\nmax-rows dry evaluation complete; outputs were not written.", flush=True)
        return

    aggregate = aggregate_rows(rows)
    summary = build_summary(rows, aggregate, input_embeddings, audit)
    planned_outputs = [SUMMARY_CSV, SUMMARY_JSON, AGG_CSV, AGG_JSON, AUDIT_JSON, CONFIG_JSON]
    summary["new_files"] = sorted(set(collect_file_list() + [str(path) for path in planned_outputs]))
    csv_status = write_csv_no_overwrite(rows, SUMMARY_CSV, SUMMARY_FIELDS)
    json_status = write_json_no_overwrite(summary, SUMMARY_JSON)
    agg_csv_status = write_csv_no_overwrite(aggregate, AGG_CSV, AGG_FIELDS)
    agg_json_status = write_json_no_overwrite({"aggregate": aggregate}, AGG_JSON)
    print(f"\nsummary_csv={SUMMARY_CSV} ({csv_status})", flush=True)
    print(f"summary_json={SUMMARY_JSON} ({json_status})", flush=True)
    print(f"aggregate_csv={AGG_CSV} ({agg_csv_status})", flush=True)
    print(f"aggregate_json={AGG_JSON} ({agg_json_status})", flush=True)
    print_final_report(summary)


if __name__ == "__main__":
    main()

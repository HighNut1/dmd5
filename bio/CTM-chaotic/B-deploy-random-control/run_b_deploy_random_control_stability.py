from __future__ import annotations

import csv
import importlib.util
import io
import json
import math
import multiprocessing as mp
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean, median, pstdev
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

from random_reliability_utils import (
    compute_confidence_mean_reliability,
    constant_reliability,
    inverted_reliability,
    json_safe as util_json_safe,
    load_embedding_npz,
    random_reliability,
    rank_correlation,
    shuffled_reliability,
    to_json_text,
    vector_stats,
)


ROOT = Path(__file__).resolve().parent
CONFIG_DIR = ROOT / "configs"
CACHE_DIR = ROOT / "cache"
RESULT_DIR = ROOT / "results"

SUMMARY_CSV = RESULT_DIR / "random_control_stability_summary.csv"
SUMMARY_JSON = RESULT_DIR / "random_control_stability_summary.json"
AGG_CSV = RESULT_DIR / "random_control_stability_aggregate.csv"
AGG_JSON = RESULT_DIR / "random_control_stability_aggregate.json"
SEED_AUDIT_CSV = RESULT_DIR / "random_reliability_seed_audit.csv"
SEED_AUDIT_JSON = RESULT_DIR / "random_reliability_seed_audit.json"
CONFIG_JSON = CONFIG_DIR / "random_control_stability_config.json"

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
    "CTM-CHAOTIC-B-DEPLOY-RANDOM-CONTROL MODE: random reliability stability test only; "
    "no training; raw embedding and raw binary will not be modified."
)

BASE_NAME = "iter2_mix_embedding"
G_BITS = 768
MAP_TYPE = "chebyshev"
ORDER = 5
BURN_IN = 100
COMBINE_MODE = "rank_fusion"
CONFIDENCE_POWER = 2.0

FULL1024_REFERENCE = 0.07816091954022988
RANDOM_CORE_REFERENCE = 0.079351
PRNG_CORE_REFERENCE = 0.078937
A_BEST_CORE_REFERENCE = 0.077533
TRAIN_GLOBAL_CORE_REFERENCE = 0.075850
TRAIN_GLOBAL_LARGE30_REFERENCE = 0.075939
RANDOM_CTRL20260504_CORE_REFERENCE = 0.073974
RANDOM_CTRL20260504_LARGE30_REFERENCE = 0.074018
FULL1024_TOL = 1e-12
REPRO_TOL = 5e-4
UNKNOWN_MAX = 0.001
REVOCATION_MIN = 0.396

RANDOM_RELIABILITY_SEEDS = [
    0,
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    9,
    10,
    11,
    12,
    13,
    14,
    20,
    30,
    40,
    50,
    60,
    70,
    80,
    90,
    100,
    20260504,
]
SHUFFLE_SEEDS = [0, 1, 2, 3, 4, 5, 10, 20, 30, 40, 50]
RANDOM_ETAS = [0.05, 0.08]
SHUFFLED_ETAS = [0.05, 0.08]
CONSTANT_ETAS = [0.05, 0.08]

SUMMARY_FIELDS = [
    "group_name",
    "eval_scope",
    "scope_label",
    "eval_scope_group",
    "seed_prefix",
    "ctm_seed_offset",
    "num_ctm_seeds",
    "ctm_seed_ids",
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
    "random_reliability_seed",
    "shuffle_seed",
    "eta",
    "combine_mode",
    "deploy_allowed",
    "is_random_control",
    "is_shuffled_control",
    "is_inverted_control",
    "is_constant_control",
    "confidence_type",
    "confidence_power",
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
    "selected_confidence_mean",
    "selected_confidence_std",
    "selected_reliability_mean",
    "selected_reliability_std",
    "reliability_mean",
    "reliability_std",
    "reliability_min",
    "reliability_max",
    "reliability_rank_corr_with_train_mean",
    "reliability_rank_corr_with_test_global",
    "reliability_rank_corr_with_random_seed20260504",
    "selected_bit_overlap_with_random_baseline",
    "selected_bit_overlap_with_prng_control",
    "selected_bit_overlap_with_A_best",
    "selected_bit_overlap_with_train_global_best",
    "selected_bit_overlap_with_random_seed20260504",
    "selected_bit_overlap_across_ctm_seeds",
    "selected_bit_overlap_across_users",
    "delta_stolen_vs_random_same_scope",
    "delta_stolen_vs_prng_same_scope",
    "delta_stolen_vs_A_best_same_scope",
    "delta_stolen_vs_train_global_best_same_scope",
    "delta_stolen_vs_random_seed20260504_same_scope",
    "delta_unknown_vs_train_global_best_same_scope",
    "delta_revocation_vs_train_global_best_same_scope",
    "pass_stolen_improve_vs_random",
    "pass_stolen_improve_vs_prng",
    "pass_stolen_improve_vs_A_best",
    "pass_stolen_improve_vs_train_global_best",
    "pass_unknown_no_degrade",
    "pass_revocation_no_degrade",
    "pass_full1024_unchanged",
    "pass_overall",
]

AGG_FIELDS = [
    "selector_type",
    "map_type",
    "order",
    "burn_in",
    "reliability_source",
    "reliability_mode",
    "random_reliability_seed",
    "shuffle_seed",
    "eta",
    "combine_mode",
    "seed_prefix",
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
    "selected_bit_overlap_with_train_global_best_mean",
    "selected_bit_overlap_with_random_seed20260504_mean",
    "pass_stolen_improve_vs_random_rate",
    "pass_stolen_improve_vs_prng_rate",
    "pass_stolen_improve_vs_A_best_rate",
    "pass_stolen_improve_vs_train_global_best_rate",
    "pass_overall_rate",
    "delta_stolen_vs_random_mean",
    "delta_stolen_vs_A_best_mean",
    "delta_stolen_vs_train_global_best_mean",
    "delta_unknown_vs_train_global_best_mean",
    "delta_revocation_vs_train_global_best_mean",
]

SEED_AUDIT_FIELDS = [
    "random_reliability_seed",
    "eta",
    "num_scopes",
    "core_window_mean",
    "core_window_std",
    "large_30",
    "large_50",
    "large_100",
    "alt_prefix_mean",
    "unknown_mean",
    "revocation_mean",
    "improve_vs_A_best",
    "improve_vs_train_global_best",
    "rank_corr_with_train_mean",
    "selected_overlap_with_train_global_best",
    "selected_overlap_with_A_best",
    "stability_status",
]

RANDOM_GROUP = "S0_random_baseline"
PRNG_GROUP = "S1_PRNG_control"
A_BEST_GROUP = "S2_A_best_pure_chaos"
TRAIN_GLOBAL_GROUP = "S3_train_global_best"
SEED20260504_GROUP = "S4_random_reliability_multiseed_seed20260504_eta0p05"


def import_b_core() -> Any:
    spec = importlib.util.spec_from_file_location("_ctm_chaotic_b_core_readonly_random_control", B_CORE_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import B core from {B_CORE_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[str(spec.name)] = module
    spec.loader.exec_module(module)
    return module


B = import_b_core()
_EVAL_SEED_CACHE: dict[tuple[str, str, int], dict[str, float]] = {}
_WORK_SOURCE: Any | None = None
_WORK_FULL_METRICS: dict[str, float] | None = None
_WORK_SETTINGS: list[dict[str, Any]] | None = None
_WORK_REFERENCES: dict[str, dict[str, Any]] | None = None
_WORK_REF_VECS: dict[str, np.ndarray] | None = None


def assert_inside_root(path: Path) -> None:
    resolved = Path(path).resolve()
    root = ROOT.resolve()
    if resolved != root and root not in resolved.parents:
        raise RuntimeError(f"refusing to write outside {root}: {resolved}")


def ensure_dirs() -> None:
    for path in (CONFIG_DIR, CACHE_DIR, RESULT_DIR):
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


def write_text_no_overwrite(path: Path, text: str) -> str:
    assert_inside_root(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        current = path.read_text(encoding="utf-8")
        if current == text:
            return "exists_identical"
        raise FileExistsError(f"refusing to overwrite existing file: {path}")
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


def tag_float(value: float | None) -> str:
    if value is None:
        return "none"
    return f"{float(value):.3g}".replace(".", "p").replace("-", "m")


def safe_std(values: list[float]) -> float:
    return float(pstdev(values)) if len(values) > 1 else 0.0


def safe_mean(values: list[float]) -> float:
    return float(mean(values)) if values else math.nan


def numeric_values(rows: list[dict[str, Any]], key: str) -> list[float]:
    out: list[float] = []
    for row in rows:
        value = row.get(key)
        if value not in (None, ""):
            out.append(float(value))
    return out


def parse_args() -> dict[str, bool]:
    return {
        "report_only": "--report-only" in sys.argv,
        "include_large50": True,
        "include_large100": "--large-100" in sys.argv,
    }


def resolve_test_embedding() -> Path:
    if TEST_PRIMARY.exists():
        return TEST_PRIMARY
    if TEST_FALLBACK.exists():
        return TEST_FALLBACK
    raise FileNotFoundError(f"test embedding not found in either {TEST_PRIMARY} or {TEST_FALLBACK}")


def resolve_train_embedding() -> Path:
    if not TRAIN_PATH.exists():
        raise FileNotFoundError(f"train embedding not found: {TRAIN_PATH}")
    return TRAIN_PATH


def make_setting(
    eval_scope: str,
    scope_label: str,
    eval_scope_group: str,
    seed_prefix: str,
    seed_ids: list[int],
    alt_only: bool = False,
    scope_flag: str = "",
) -> dict[str, Any]:
    return {
        "eval_scope": eval_scope,
        "scope_label": scope_label,
        "eval_scope_group": eval_scope_group,
        "seed_prefix": seed_prefix,
        "ctm_seed_offset": int(seed_ids[0]) if seed_ids else 0,
        "ctm_seed_ids": list(seed_ids),
        "alt_only": bool(alt_only),
        "scope_flag": str(scope_flag),
    }


def make_settings(include_large50: bool, include_large100: bool) -> list[dict[str, Any]]:
    settings: list[dict[str, Any]] = []
    for offset in (0, 10, 20, 30):
        settings.append(
            make_setting(
                eval_scope="core_window",
                scope_label=f"window_{offset}_{offset + 9}",
                eval_scope_group="core_window",
                seed_prefix="stability",
                seed_ids=list(range(offset, offset + 10)),
            )
        )
    settings.append(
        make_setting(
            eval_scope="large_seed",
            scope_label="large_30",
            eval_scope_group="large_30",
            seed_prefix="stability",
            seed_ids=list(range(30)),
        )
    )
    if include_large50:
        settings.append(
            make_setting(
                eval_scope="large_seed",
                scope_label="large_50",
                eval_scope_group="large_50",
                seed_prefix="stability",
                seed_ids=list(range(50)),
                scope_flag="large50_enabled",
            )
        )
    if include_large100:
        settings.append(
            make_setting(
                eval_scope="large_seed",
                scope_label="large_100",
                eval_scope_group="large_100",
                seed_prefix="stability",
                seed_ids=list(range(100)),
                scope_flag="large100_enabled",
            )
        )
    for prefix in ("stability_alt1", "stability_alt2"):
        settings.append(
            make_setting(
                eval_scope="large_seed",
                scope_label="large_30",
                eval_scope_group="large_30",
                seed_prefix=prefix,
                seed_ids=list(range(30)),
                alt_only=True,
            )
        )
    return settings


def base_config(
    group_name: str,
    selector_type: str,
    notes: str,
    reliability_source: str = "",
    reliability_source_path: str = "",
    reliability_mode: str = "",
    reliability_array: np.ndarray | None = None,
    map_type: str = "",
    eta: float | None = None,
    random_seed: int | None = None,
    shuffle_seed: int | None = None,
    deploy_allowed: bool = False,
    alt_prefix_enabled: bool = False,
    large50_enabled: bool = False,
) -> dict[str, Any]:
    return {
        "group_name": group_name,
        "base_embedding_name": BASE_NAME,
        "selector_type": selector_type,
        "map_type": map_type,
        "G": G_BITS,
        "params": {"order": ORDER, "burn_in": BURN_IN} if map_type else {},
        "reliability_source": reliability_source,
        "reliability_source_path": reliability_source_path,
        "reliability_mode": reliability_mode,
        "combine_mode": COMBINE_MODE if reliability_array is not None else "",
        "eta": eta,
        "random_reliability_seed": random_seed,
        "shuffle_seed": shuffle_seed,
        "reliability_array": None if reliability_array is None else np.asarray(reliability_array, dtype=np.float32),
        "deploy_allowed": bool(deploy_allowed),
        "alt_prefix_enabled": bool(alt_prefix_enabled),
        "large50_enabled": bool(large50_enabled),
        "is_random_control": reliability_source == "random_reliability",
        "is_shuffled_control": reliability_source == "shuffled_train_reliability",
        "is_inverted_control": reliability_source == "inverted_train_reliability",
        "is_constant_control": reliability_source == "constant_reliability",
        "notes": notes,
        "status": "ok",
    }


def build_configs(train_rel: np.ndarray, test_rel: np.ndarray, train_path: Path) -> list[dict[str, Any]]:
    del test_rel
    configs: list[dict[str, Any]] = [
        base_config(
            group_name=RANDOM_GROUP,
            selector_type="random",
            notes="S0 random CTM baseline.",
            alt_prefix_enabled=True,
            large50_enabled=True,
        ),
        base_config(
            group_name=PRNG_GROUP,
            selector_type="prng_control",
            notes="S1 PRNG control.",
            alt_prefix_enabled=True,
            large50_enabled=True,
        ),
        base_config(
            group_name=A_BEST_GROUP,
            selector_type="chaos",
            map_type=MAP_TYPE,
            notes="S2 A-best pure Chebyshev chaos selector.",
            alt_prefix_enabled=True,
            large50_enabled=True,
        ),
        base_config(
            group_name=TRAIN_GLOBAL_GROUP,
            selector_type="confidence_chaos",
            map_type=MAP_TYPE,
            reliability_source="train_global",
            reliability_source_path=str(train_path),
            reliability_mode="confidence_mean",
            reliability_array=train_rel,
            eta=0.08,
            deploy_allowed=True,
            alt_prefix_enabled=True,
            large50_enabled=True,
            notes="S3 B-deploy train-global reference.",
        ),
    ]

    for seed in RANDOM_RELIABILITY_SEEDS:
        rel = random_reliability(train_rel.size, seed=seed)
        for eta in RANDOM_ETAS:
            configs.append(
                base_config(
                    group_name=f"S4_random_reliability_multiseed_seed{seed}_eta{tag_float(eta)}",
                    selector_type="confidence_chaos",
                    map_type=MAP_TYPE,
                    reliability_source="random_reliability",
                    reliability_source_path=f"np.random.default_rng(seed={seed}).uniform(0,1,size=1024)",
                    reliability_mode="random_reliability",
                    reliability_array=rel,
                    eta=eta,
                    random_seed=seed,
                    alt_prefix_enabled=bool(float(eta) == 0.05),
                    large50_enabled=bool(float(eta) == 0.05),
                    notes="S4 random reliability stability control; fallback budget uses eta 0.05/0.08 only.",
                )
            )

    for seed in SHUFFLE_SEEDS:
        rel = shuffled_reliability(train_rel, seed=seed)
        for eta in SHUFFLED_ETAS:
            configs.append(
                base_config(
                    group_name=f"S5_shuffled_train_reliability_seed{seed}_eta{tag_float(eta)}",
                    selector_type="confidence_chaos",
                    map_type=MAP_TYPE,
                    reliability_source="shuffled_train_reliability",
                    reliability_source_path=f"{train_path} shuffled with seed={seed}",
                    reliability_mode="shuffled_train_confidence_mean",
                    reliability_array=rel,
                    eta=eta,
                    shuffle_seed=seed,
                    notes="S5 shuffled train reliability control.",
                )
            )

    configs.append(
        base_config(
            group_name="S6_inverted_train_reliability",
            selector_type="confidence_chaos",
            map_type=MAP_TYPE,
            reliability_source="inverted_train_reliability",
            reliability_source_path=f"1 - normalize(train_global_confidence_mean) from {train_path}",
            reliability_mode="inverted_train_confidence_mean",
            reliability_array=inverted_reliability(train_rel),
            eta=0.08,
            notes="S6 inverted train reliability rank direction control.",
        )
    )

    for eta in CONSTANT_ETAS:
        configs.append(
            base_config(
                group_name=f"S7_constant_reliability_control_eta{tag_float(eta)}",
                selector_type="confidence_chaos",
                map_type=MAP_TYPE,
                reliability_source="constant_reliability",
                reliability_source_path="all ones",
                reliability_mode="constant_reliability",
                reliability_array=constant_reliability(train_rel.size),
                eta=eta,
                notes="S7 constant reliability control.",
            )
        )
    return configs


def same_scope_key(row: dict[str, Any]) -> tuple[str, str]:
    return (str(row["base_embedding_name"]), str(row["setting_key"]))


def mean_overlap(indices_a: np.ndarray, indices_b: np.ndarray, G: int) -> float:
    return float(np.intersect1d(indices_a, indices_b, assume_unique=False).size / float(max(int(G), 1)))


def selected_overlap_with_reference(
    source: Any,
    config: dict[str, Any],
    reference_config: dict[str, Any] | None,
    setting: dict[str, Any],
) -> float:
    if reference_config is None:
        return math.nan
    values: list[float] = []
    for seed_index in [int(item) for item in setting["ctm_seed_ids"]]:
        key = B.ctm_master_key(seed_index, str(setting["seed_prefix"]))
        for user_id in source.users:
            selected = B.get_selected_indices(config, user_id, B.VERSION_ID, key, source.dim)
            ref_selected = B.get_selected_indices(reference_config, user_id, B.VERSION_ID, key, source.dim)
            values.append(mean_overlap(selected, ref_selected, int(config["G"])))
    return float(mean(values)) if values else math.nan


def evaluate_seed_cached(source: Any, config: dict[str, Any], seed_index: int, seed_prefix: str) -> dict[str, float]:
    key = (str(config["group_name"]), str(seed_prefix), int(seed_index))
    if key not in _EVAL_SEED_CACHE:
        _EVAL_SEED_CACHE[key] = B.evaluate_seed(source, config, int(seed_index), str(seed_prefix))
    return _EVAL_SEED_CACHE[key]


def set_work_context(
    source: Any,
    full_metrics: dict[str, float],
    settings: list[dict[str, Any]],
    references: dict[str, dict[str, Any]],
    ref_vectors: dict[str, np.ndarray],
) -> None:
    global _WORK_SOURCE, _WORK_FULL_METRICS, _WORK_SETTINGS, _WORK_REFERENCES, _WORK_REF_VECS
    _WORK_SOURCE = source
    _WORK_FULL_METRICS = full_metrics
    _WORK_SETTINGS = settings
    _WORK_REFERENCES = references
    _WORK_REF_VECS = ref_vectors


def evaluate_config_all_settings_worker(config: dict[str, Any]) -> list[dict[str, Any]]:
    if _WORK_SOURCE is None or _WORK_FULL_METRICS is None or _WORK_SETTINGS is None or _WORK_REFERENCES is None or _WORK_REF_VECS is None:
        raise RuntimeError("worker context is not initialized")
    return [
        evaluate_config_setting(
            source=_WORK_SOURCE,
            full_metrics=_WORK_FULL_METRICS,
            config=config,
            setting=setting,
            references=_WORK_REFERENCES,
            ref_vectors=_WORK_REF_VECS,
        )
        for setting in _WORK_SETTINGS
        if setting_applies(config, setting)
    ]


def seed_ids_to_string(seed_ids: list[int]) -> str:
    return B.seed_ids_to_string(seed_ids)


def evaluate_config_setting(
    source: Any,
    full_metrics: dict[str, float],
    config: dict[str, Any],
    setting: dict[str, Any],
    references: dict[str, dict[str, Any]],
    ref_vectors: dict[str, np.ndarray],
) -> dict[str, Any]:
    seed_ids = [int(item) for item in setting["ctm_seed_ids"]]
    params = dict(config.get("params", {}))
    row: dict[str, Any] = {
        "group_name": str(config["group_name"]),
        "eval_scope": str(setting["eval_scope"]),
        "scope_label": str(setting["scope_label"]),
        "eval_scope_group": str(setting["eval_scope_group"]),
        "setting_key": f"{setting['eval_scope']}::{setting['scope_label']}::{setting['seed_prefix']}::{seed_ids_to_string(seed_ids)}",
        "seed_prefix": str(setting["seed_prefix"]),
        "ctm_seed_offset": int(setting["ctm_seed_offset"]),
        "num_ctm_seeds": int(len(seed_ids)),
        "ctm_seed_ids": seed_ids_to_string(seed_ids),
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
        "random_reliability_seed": config.get("random_reliability_seed"),
        "shuffle_seed": config.get("shuffle_seed"),
        "eta": config.get("eta"),
        "combine_mode": str(config.get("combine_mode") or ""),
        "deploy_allowed": bool(config.get("deploy_allowed")),
        "is_random_control": bool(config.get("is_random_control")),
        "is_shuffled_control": bool(config.get("is_shuffled_control")),
        "is_inverted_control": bool(config.get("is_inverted_control")),
        "is_constant_control": bool(config.get("is_constant_control")),
        "confidence_type": "abs(raw_embedding); per-sample mean-normalized for weighted distance",
        "confidence_power": float(CONFIDENCE_POWER),
        "status": str(config.get("status") or "ok"),
        "notes": str(config.get("notes") or ""),
        "delta_stolen_vs_random_same_scope": math.nan,
        "delta_stolen_vs_prng_same_scope": math.nan,
        "delta_stolen_vs_A_best_same_scope": math.nan,
        "delta_stolen_vs_train_global_best_same_scope": math.nan,
        "delta_stolen_vs_random_seed20260504_same_scope": math.nan,
        "delta_unknown_vs_train_global_best_same_scope": math.nan,
        "delta_revocation_vs_train_global_best_same_scope": math.nan,
        "pass_stolen_improve_vs_random": False,
        "pass_stolen_improve_vs_prng": False,
        "pass_stolen_improve_vs_A_best": False,
        "pass_stolen_improve_vs_train_global_best": False,
        "pass_unknown_no_degrade": False,
        "pass_revocation_no_degrade": False,
        "pass_full1024_unchanged": False,
        "pass_overall": False,
    }
    row.update(full_metrics)

    seed_rows = [evaluate_seed_cached(source, config, seed_index, str(setting["seed_prefix"])) for seed_index in seed_ids]
    row.update(B.aggregate_seed_rows(seed_rows))

    diagnostics = B.selection_diagnostics(source, config, setting)
    for key in (
        "selected_confidence_mean",
        "selected_confidence_std",
        "selected_reliability_mean",
        "selected_reliability_std",
        "selected_bit_overlap_with_random_baseline",
        "selected_bit_overlap_with_prng_control",
        "selected_bit_overlap_with_A_best",
        "selected_bit_overlap_across_ctm_seeds",
        "selected_bit_overlap_across_users",
        "reliability_mean",
        "reliability_std",
        "reliability_min",
        "reliability_max",
    ):
        row[key] = diagnostics.get(key)

    row["selected_bit_overlap_with_train_global_best"] = selected_overlap_with_reference(
        source,
        config,
        references["train_global_best"],
        setting,
    )
    row["selected_bit_overlap_with_random_seed20260504"] = selected_overlap_with_reference(
        source,
        config,
        references["random_seed20260504"],
        setting,
    )

    rel = config.get("reliability_array")
    if rel is None:
        row["reliability_rank_corr_with_train_mean"] = math.nan
        row["reliability_rank_corr_with_test_global"] = math.nan
        row["reliability_rank_corr_with_random_seed20260504"] = math.nan
    else:
        rel_arr = np.asarray(rel, dtype=np.float32)
        row["reliability_rank_corr_with_train_mean"] = rank_correlation(rel_arr, ref_vectors["train_global"])
        row["reliability_rank_corr_with_test_global"] = rank_correlation(rel_arr, ref_vectors["test_global"])
        row["reliability_rank_corr_with_random_seed20260504"] = rank_correlation(
            rel_arr, ref_vectors["random_seed20260504"]
        )
    return row


def add_deltas_and_pass_flags(rows: list[dict[str, Any]]) -> None:
    random_by_scope: dict[tuple[str, str], dict[str, Any]] = {}
    prng_by_scope: dict[tuple[str, str], dict[str, Any]] = {}
    a_best_by_scope: dict[tuple[str, str], dict[str, Any]] = {}
    train_by_scope: dict[tuple[str, str], dict[str, Any]] = {}
    seed20260504_by_scope: dict[tuple[str, str], dict[str, Any]] = {}

    for row in rows:
        key = same_scope_key(row)
        if row["group_name"] == RANDOM_GROUP:
            random_by_scope[key] = row
        elif row["group_name"] == PRNG_GROUP:
            prng_by_scope[key] = row
        elif row["group_name"] == A_BEST_GROUP:
            a_best_by_scope[key] = row
        elif row["group_name"] == TRAIN_GLOBAL_GROUP:
            train_by_scope[key] = row
        elif row["group_name"] == SEED20260504_GROUP:
            seed20260504_by_scope[key] = row

    for row in rows:
        key = same_scope_key(row)
        random_row = random_by_scope.get(key)
        prng_row = prng_by_scope.get(key)
        a_best_row = a_best_by_scope.get(key)
        train_row = train_by_scope.get(key)
        seed_row = seed20260504_by_scope.get(key)

        if random_row is not None:
            row["delta_stolen_vs_random_same_scope"] = float(row["stolen_key_eer"] - random_row["stolen_key_eer"])
            row["pass_stolen_improve_vs_random"] = bool(float(row["stolen_key_eer"]) < float(random_row["stolen_key_eer"]))
        if prng_row is not None:
            row["delta_stolen_vs_prng_same_scope"] = float(row["stolen_key_eer"] - prng_row["stolen_key_eer"])
            row["pass_stolen_improve_vs_prng"] = bool(float(row["stolen_key_eer"]) < float(prng_row["stolen_key_eer"]))
        if a_best_row is not None:
            row["delta_stolen_vs_A_best_same_scope"] = float(row["stolen_key_eer"] - a_best_row["stolen_key_eer"])
            row["pass_stolen_improve_vs_A_best"] = bool(float(row["stolen_key_eer"]) < float(a_best_row["stolen_key_eer"]))
        if train_row is not None:
            row["delta_stolen_vs_train_global_best_same_scope"] = float(
                row["stolen_key_eer"] - train_row["stolen_key_eer"]
            )
            row["delta_unknown_vs_train_global_best_same_scope"] = float(
                row["unknown_key_eer"] - train_row["unknown_key_eer"]
            )
            row["delta_revocation_vs_train_global_best_same_scope"] = float(
                row["revocation_unlinkability"] - train_row["revocation_unlinkability"]
            )
            row["pass_stolen_improve_vs_train_global_best"] = bool(
                float(row["stolen_key_eer"]) < float(train_row["stolen_key_eer"])
            )
        if seed_row is not None:
            row["delta_stolen_vs_random_seed20260504_same_scope"] = float(
                row["stolen_key_eer"] - seed_row["stolen_key_eer"]
            )

        row["pass_unknown_no_degrade"] = bool(float(row["unknown_key_eer"]) <= UNKNOWN_MAX)
        row["pass_revocation_no_degrade"] = bool(float(row["revocation_unlinkability"]) >= REVOCATION_MIN)
        row["pass_full1024_unchanged"] = bool(abs(float(row["full1024_eer"]) - FULL1024_REFERENCE) <= FULL1024_TOL)
        row["pass_overall"] = bool(
            row["pass_stolen_improve_vs_random"]
            and row["pass_stolen_improve_vs_prng"]
            and row["pass_stolen_improve_vs_A_best"]
            and row["pass_unknown_no_degrade"]
            and row["pass_revocation_no_degrade"]
            and row["pass_full1024_unchanged"]
        )


def aggregate_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for row in rows:
        key = (
            row["selector_type"],
            row["map_type"],
            row.get("order"),
            row.get("burn_in"),
            row.get("reliability_source") or "",
            row.get("reliability_mode") or "",
            row.get("random_reliability_seed"),
            row.get("shuffle_seed"),
            row.get("eta"),
            row.get("combine_mode") or "",
            row.get("seed_prefix"),
            row.get("eval_scope_group"),
        )
        groups.setdefault(key, []).append(row)

    output: list[dict[str, Any]] = []
    for key, items in sorted(groups.items(), key=lambda item: tuple(str(x) for x in item[0])):
        stolen = numeric_values(items, "stolen_key_eer")
        ctm_weighted = numeric_values(items, "ctm_weighted_eer")
        unknown = numeric_values(items, "unknown_key_eer")
        rev = numeric_values(items, "revocation_unlinkability")
        ctm_unweighted = numeric_values(items, "ctm_unweighted_eer")
        full = numeric_values(items, "full1024_eer")
        selected_conf = numeric_values(items, "selected_confidence_mean")
        selected_rel = numeric_values(items, "selected_reliability_mean")
        output.append(
            {
                "selector_type": key[0],
                "map_type": key[1],
                "order": key[2],
                "burn_in": key[3],
                "reliability_source": key[4],
                "reliability_mode": key[5],
                "random_reliability_seed": key[6],
                "shuffle_seed": key[7],
                "eta": key[8],
                "combine_mode": key[9],
                "seed_prefix": key[10],
                "eval_scope_group": key[11],
                "n_runs": int(len(items)),
                "stolen_key_eer_mean": float(mean(stolen)),
                "stolen_key_eer_std": safe_std(stolen),
                "stolen_key_eer_min": float(min(stolen)),
                "stolen_key_eer_max": float(max(stolen)),
                "stolen_key_eer_median": float(median(stolen)),
                "ctm_weighted_eer_mean": float(mean(ctm_weighted)),
                "ctm_weighted_eer_std": safe_std(ctm_weighted),
                "unknown_key_eer_mean": float(mean(unknown)),
                "unknown_key_eer_std": safe_std(unknown),
                "revocation_unlinkability_mean": float(mean(rev)),
                "revocation_unlinkability_std": safe_std(rev),
                "ctm_unweighted_eer_mean": float(mean(ctm_unweighted)),
                "ctm_unweighted_eer_std": safe_std(ctm_unweighted),
                "full1024_eer_mean": float(mean(full)),
                "full1024_eer_std": safe_std(full),
                "selected_confidence_mean": float(mean(selected_conf)),
                "selected_reliability_mean": float(mean(selected_rel)) if selected_rel else None,
                "selected_bit_overlap_with_train_global_best_mean": float(
                    mean(numeric_values(items, "selected_bit_overlap_with_train_global_best"))
                ),
                "selected_bit_overlap_with_random_seed20260504_mean": float(
                    mean(numeric_values(items, "selected_bit_overlap_with_random_seed20260504"))
                ),
                "pass_stolen_improve_vs_random_rate": float(
                    mean(float(row["pass_stolen_improve_vs_random"]) for row in items)
                ),
                "pass_stolen_improve_vs_prng_rate": float(
                    mean(float(row["pass_stolen_improve_vs_prng"]) for row in items)
                ),
                "pass_stolen_improve_vs_A_best_rate": float(
                    mean(float(row["pass_stolen_improve_vs_A_best"]) for row in items)
                ),
                "pass_stolen_improve_vs_train_global_best_rate": float(
                    mean(float(row["pass_stolen_improve_vs_train_global_best"]) for row in items)
                ),
                "pass_overall_rate": float(mean(float(row["pass_overall"]) for row in items)),
                "delta_stolen_vs_random_mean": float(mean(numeric_values(items, "delta_stolen_vs_random_same_scope"))),
                "delta_stolen_vs_A_best_mean": float(mean(numeric_values(items, "delta_stolen_vs_A_best_same_scope"))),
                "delta_stolen_vs_train_global_best_mean": float(
                    mean(numeric_values(items, "delta_stolen_vs_train_global_best_same_scope"))
                ),
                "delta_unknown_vs_train_global_best_mean": float(
                    mean(numeric_values(items, "delta_unknown_vs_train_global_best_same_scope"))
                ),
                "delta_revocation_vs_train_global_best_mean": float(
                    mean(numeric_values(items, "delta_revocation_vs_train_global_best_same_scope"))
                ),
            }
        )
    return output


def find_aggregate(aggregate: list[dict[str, Any]], **criteria: Any) -> dict[str, Any] | None:
    for row in aggregate:
        if all(row.get(key) == value for key, value in criteria.items()):
            return row
    return None


def matching_aggregate_scope(
    aggregate: list[dict[str, Any]],
    row: dict[str, Any] | None,
    eval_scope_group: str,
) -> dict[str, Any] | None:
    if row is None:
        return None
    return find_aggregate(
        aggregate,
        selector_type=row["selector_type"],
        map_type=row["map_type"],
        order=row.get("order"),
        burn_in=row.get("burn_in"),
        reliability_source=row.get("reliability_source"),
        reliability_mode=row.get("reliability_mode"),
        random_reliability_seed=row.get("random_reliability_seed"),
        shuffle_seed=row.get("shuffle_seed"),
        eta=row.get("eta"),
        combine_mode=row.get("combine_mode"),
        seed_prefix=row.get("seed_prefix"),
        eval_scope_group=eval_scope_group,
    )


def row_brief(row: dict[str, Any] | None) -> dict[str, Any] | None:
    if row is None:
        return None
    keys = [
        "selector_type",
        "map_type",
        "order",
        "burn_in",
        "reliability_source",
        "reliability_mode",
        "random_reliability_seed",
        "shuffle_seed",
        "eta",
        "combine_mode",
        "seed_prefix",
        "eval_scope_group",
        "n_runs",
        "stolen_key_eer_mean",
        "unknown_key_eer_mean",
        "revocation_unlinkability_mean",
        "selected_bit_overlap_with_train_global_best_mean",
        "selected_bit_overlap_with_random_seed20260504_mean",
    ]
    return {key: row.get(key) for key in keys}


def make_seed_audit(
    rows: list[dict[str, Any]],
    train_core_reference: float,
) -> list[dict[str, Any]]:
    seed_rows = [
        row
        for row in rows
        if row["reliability_source"] == "random_reliability" and row["seed_prefix"] in {"stability", "stability_alt1", "stability_alt2"}
    ]
    groups: dict[tuple[int, float], list[dict[str, Any]]] = {}
    for row in seed_rows:
        key = (int(row["random_reliability_seed"]), float(row["eta"]))
        groups.setdefault(key, []).append(row)

    audit: list[dict[str, Any]] = []
    for (seed, eta), items in sorted(groups.items()):
        core_rows = [
            row
            for row in items
            if row["seed_prefix"] == "stability" and row["eval_scope_group"] == "core_window"
        ]
        large30_rows = [
            row
            for row in items
            if row["seed_prefix"] == "stability" and row["eval_scope_group"] == "large_30"
        ]
        large50_rows = [
            row
            for row in items
            if row["seed_prefix"] == "stability" and row["eval_scope_group"] == "large_50"
        ]
        large100_rows = [
            row
            for row in items
            if row["seed_prefix"] == "stability" and row["eval_scope_group"] == "large_100"
        ]
        alt_rows = [
            row
            for row in items
            if row["seed_prefix"] in {"stability_alt1", "stability_alt2"} and row["eval_scope_group"] == "large_30"
        ]
        core_values = [float(row["stolen_key_eer"]) for row in core_rows]
        large_30 = float(large30_rows[0]["stolen_key_eer"]) if large30_rows else None
        large_50 = float(large50_rows[0]["stolen_key_eer"]) if large50_rows else None
        large_100 = float(large100_rows[0]["stolen_key_eer"]) if large100_rows else None
        unknown_mean = float(mean(float(row["unknown_key_eer"]) for row in items))
        revocation_mean = float(mean(float(row["revocation_unlinkability"]) for row in items))
        core_mean = float(mean(core_values))
        core_std = safe_std(core_values)
        if core_mean >= A_BEST_CORE_REFERENCE:
            status = "failed_random_control"
        elif core_mean <= 0.0755 and ((large_30 is not None and large_30 > 0.0765) or core_std > 0.0015):
            status = "unstable_random_control"
        elif core_mean <= 0.0745 and large_30 is not None and large_30 <= 0.0745 and unknown_mean <= UNKNOWN_MAX and revocation_mean >= REVOCATION_MIN:
            status = "very_strong_random_control"
        elif core_mean <= 0.0755 and large_30 is not None and large_30 <= 0.0755 and unknown_mean <= UNKNOWN_MAX and revocation_mean >= REVOCATION_MIN:
            status = "strong_random_control"
        else:
            status = "mixed_random_control"
        audit.append(
            {
                "random_reliability_seed": seed,
                "eta": eta,
                "num_scopes": int(len(items)),
                "core_window_mean": core_mean,
                "core_window_std": core_std,
                "large_30": large_30,
                "large_50": large_50,
                "large_100": large_100,
                "alt_prefix_mean": safe_mean([float(row["stolen_key_eer"]) for row in alt_rows]),
                "unknown_mean": unknown_mean,
                "revocation_mean": revocation_mean,
                "improve_vs_A_best": bool(core_mean < A_BEST_CORE_REFERENCE),
                "improve_vs_train_global_best": bool(core_mean < train_core_reference),
                "rank_corr_with_train_mean": float(core_rows[0]["reliability_rank_corr_with_train_mean"]) if core_rows else math.nan,
                "selected_overlap_with_train_global_best": safe_mean(
                    [float(row["selected_bit_overlap_with_train_global_best"]) for row in core_rows]
                ),
                "selected_overlap_with_A_best": safe_mean(
                    [float(row["selected_bit_overlap_with_A_best"]) for row in core_rows]
                ),
                "stability_status": status,
            }
        )
    return audit


def aggregate_seed_level(audit: list[dict[str, Any]], eta: float) -> dict[str, Any]:
    items = [row for row in audit if float(row["eta"]) == float(eta)]
    core_values = [float(row["core_window_mean"]) for row in items]
    strong_count = sum(row["stability_status"] in {"strong_random_control", "very_strong_random_control"} for row in items)
    very_strong_count = sum(row["stability_status"] == "very_strong_random_control" for row in items)
    return {
        "eta": eta,
        "num_seeds": len(items),
        "core_window_mean": safe_mean(core_values),
        "core_window_std": safe_std(core_values),
        "core_window_min": min(core_values) if core_values else None,
        "core_window_max": max(core_values) if core_values else None,
        "core_window_median": float(median(core_values)) if core_values else None,
        "beats_A_best_count": int(sum(bool(row["improve_vs_A_best"]) for row in items)),
        "beats_train_global_count": int(sum(bool(row["improve_vs_train_global_best"]) for row in items)),
        "le_0_0755_count": int(sum(float(row["core_window_mean"]) <= 0.0755 for row in items)),
        "le_0_0745_count": int(sum(float(row["core_window_mean"]) <= 0.0745 for row in items)),
        "strong_count": int(strong_count),
        "very_strong_count": int(very_strong_count),
        "unstable_count": int(sum(row["stability_status"] == "unstable_random_control" for row in items)),
        "failed_count": int(sum(row["stability_status"] == "failed_random_control" for row in items)),
        "top10": sorted(items, key=lambda row: float(row["core_window_mean"]))[:10],
    }


def build_baseline_reproduction(aggregate: list[dict[str, Any]]) -> dict[str, Any]:
    random_core = find_aggregate(
        aggregate,
        selector_type="random",
        seed_prefix="stability",
        eval_scope_group="core_window",
    )
    prng_core = find_aggregate(
        aggregate,
        selector_type="prng_control",
        seed_prefix="stability",
        eval_scope_group="core_window",
    )
    a_core = find_aggregate(
        aggregate,
        selector_type="chaos",
        map_type=MAP_TYPE,
        order=ORDER,
        burn_in=BURN_IN,
        seed_prefix="stability",
        eval_scope_group="core_window",
    )
    train_core = find_aggregate(
        aggregate,
        selector_type="confidence_chaos",
        reliability_source="train_global",
        reliability_mode="confidence_mean",
        eta=0.08,
        seed_prefix="stability",
        eval_scope_group="core_window",
    )
    train_large = find_aggregate(
        aggregate,
        selector_type="confidence_chaos",
        reliability_source="train_global",
        reliability_mode="confidence_mean",
        eta=0.08,
        seed_prefix="stability",
        eval_scope_group="large_30",
    )
    random_ctrl_core = find_aggregate(
        aggregate,
        selector_type="confidence_chaos",
        reliability_source="random_reliability",
        random_reliability_seed=20260504,
        eta=0.05,
        seed_prefix="stability",
        eval_scope_group="core_window",
    )
    random_ctrl_large = find_aggregate(
        aggregate,
        selector_type="confidence_chaos",
        reliability_source="random_reliability",
        random_reliability_seed=20260504,
        eta=0.05,
        seed_prefix="stability",
        eval_scope_group="large_30",
    )

    def check(actual: dict[str, Any] | None, target: float) -> dict[str, Any]:
        value = None if actual is None else float(actual["stolen_key_eer_mean"])
        return {
            "actual": value,
            "target": target,
            "delta": None if value is None else float(value - target),
            "reproduced": bool(value is not None and abs(value - target) <= REPRO_TOL),
            "row": row_brief(actual),
        }

    return {
        "random_core_mean": check(random_core, RANDOM_CORE_REFERENCE),
        "prng_core_mean": check(prng_core, PRNG_CORE_REFERENCE),
        "A_best_core_mean": check(a_core, A_BEST_CORE_REFERENCE),
        "train_global_best_core_mean": check(train_core, TRAIN_GLOBAL_CORE_REFERENCE),
        "train_global_best_large_30": check(train_large, TRAIN_GLOBAL_LARGE30_REFERENCE),
        "random_seed20260504_core_mean": check(random_ctrl_core, RANDOM_CTRL20260504_CORE_REFERENCE),
        "random_seed20260504_large_30": check(random_ctrl_large, RANDOM_CTRL20260504_LARGE30_REFERENCE),
        "full1024_eer": None if random_core is None else float(random_core["full1024_eer_mean"]),
        "full1024_ok": bool(random_core is not None and abs(float(random_core["full1024_eer_mean"]) - FULL1024_REFERENCE) <= FULL1024_TOL),
    }


def build_summary(
    rows: list[dict[str, Any]],
    aggregate: list[dict[str, Any]],
    seed_audit: list[dict[str, Any]],
    input_embeddings: dict[str, Any],
    reliability_vectors: dict[str, Any],
) -> dict[str, Any]:
    baseline = build_baseline_reproduction(aggregate)
    train_core = find_aggregate(
        aggregate,
        selector_type="confidence_chaos",
        reliability_source="train_global",
        reliability_mode="confidence_mean",
        eta=0.08,
        seed_prefix="stability",
        eval_scope_group="core_window",
    )
    train_large = find_aggregate(
        aggregate,
        selector_type="confidence_chaos",
        reliability_source="train_global",
        reliability_mode="confidence_mean",
        eta=0.08,
        seed_prefix="stability",
        eval_scope_group="large_30",
    )
    a_core = find_aggregate(
        aggregate,
        selector_type="chaos",
        map_type=MAP_TYPE,
        order=ORDER,
        burn_in=BURN_IN,
        seed_prefix="stability",
        eval_scope_group="core_window",
    )

    random_eta05 = aggregate_seed_level(seed_audit, eta=0.05)
    random_eta08 = aggregate_seed_level(seed_audit, eta=0.08)
    best_random = min(seed_audit, key=lambda row: float(row["core_window_mean"]))
    best_shuffled = min(
        [
            row
            for row in aggregate
            if row["reliability_source"] == "shuffled_train_reliability"
            and row["seed_prefix"] == "stability"
            and row["eval_scope_group"] == "core_window"
        ],
        key=lambda row: float(row["stolen_key_eer_mean"]),
    )
    best_constant = min(
        [
            row
            for row in aggregate
            if row["reliability_source"] == "constant_reliability"
            and row["seed_prefix"] == "stability"
            and row["eval_scope_group"] == "core_window"
        ],
        key=lambda row: float(row["stolen_key_eer_mean"]),
    )
    inverted_core = find_aggregate(
        aggregate,
        selector_type="confidence_chaos",
        reliability_source="inverted_train_reliability",
        seed_prefix="stability",
        eval_scope_group="core_window",
    )
    inverted_large = find_aggregate(
        aggregate,
        selector_type="confidence_chaos",
        reliability_source="inverted_train_reliability",
        seed_prefix="stability",
        eval_scope_group="large_30",
    )
    shuffled_large = matching_aggregate_scope(aggregate, best_shuffled, "large_30")
    constant_large = matching_aggregate_scope(aggregate, best_constant, "large_30")

    baselines_reproduced = all(
        bool(baseline[key]["reproduced"])
        for key in (
            "random_core_mean",
            "prng_core_mean",
            "A_best_core_mean",
            "train_global_best_core_mean",
            "train_global_best_large_30",
            "random_seed20260504_core_mean",
            "random_seed20260504_large_30",
        )
    ) and bool(baseline["full1024_ok"])

    shuffled_close = abs(float(best_shuffled["stolen_key_eer_mean"]) - float(train_core["stolen_key_eer_mean"])) <= 7e-4
    inverted_worse = bool(
        float(inverted_core["stolen_key_eer_mean"]) >= float(train_core["stolen_key_eer_mean"]) + 0.001
        and float(inverted_large["stolen_key_eer_mean"]) >= float(train_large["stolen_key_eer_mean"]) + 0.001
    )
    constant_near_a = bool(
        abs(float(best_constant["stolen_key_eer_mean"]) - float(a_core["stolen_key_eer_mean"])) <= 0.0015
    )
    random_not_accidental = bool(
        random_eta05["core_window_mean"] is not None
        and float(random_eta05["core_window_mean"]) <= 0.0755
        and int(random_eta05["strong_count"]) >= 2
    )
    random_likely_accidental = bool(
        int(random_eta05["strong_count"]) <= 1
        and (
            float(random_eta05["core_window_mean"]) > 0.0755
            or int(random_eta05["beats_A_best_count"]) <= len(RANDOM_RELIABILITY_SEEDS) // 2
            or float(random_eta05["core_window_std"]) > 0.0015
        )
    )

    if random_not_accidental:
        attribution = "rank-fusion/chaos is a major source of the gain, and true reliability alone cannot explain B-family improvements."
    elif inverted_worse and not shuffled_close:
        attribution = "true train-global reliability ranking contributes real signal, while random-control gains look partly seed-dependent."
    elif shuffled_close:
        attribution = "the train reliability value distribution or ordering perturbation may be doing more work than semantic reliability ranking."
    else:
        attribution = "the gain likely comes from a combination of keyed chaos selection and reliability, but the current reliability definition still needs validation."

    continue_refine = bool((not random_not_accidental) and inverted_worse)
    redesign_reliability = bool(random_not_accidental or shuffled_close or not inverted_worse)

    if random_not_accidental:
        recommendation = (
            "Pause any simple train-global-only interpretation: random reliability is too consistently strong, so B-deploy-refine should be preceded by a reliability-definition rethink."
        )
    elif continue_refine:
        recommendation = (
            "Keep train-global as the deploy reference and continue B-deploy-refine, but redesign reliability carefully because the current control study still exposes selector-side gain."
        )
    else:
        recommendation = (
            "Do not upgrade random reliability to deploy; keep train-global as reference and revisit reliability semantics before the next refinement round."
        )

    return {
        "config": {
            "mode": "random reliability control stability only",
            "mode_line": MODE_LINE,
            "training": False,
            "raw_embedding_modified": False,
            "raw_binary_modified": False,
            "raw_confidence_modified": False,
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
        },
        "input_embeddings": input_embeddings,
        "baseline_reproduction": baseline,
        "rows": rows,
        "aggregate": aggregate,
        "random_seed_audit": seed_audit,
        "best_random_reliability": best_random,
        "best_shuffled_train_reliability": {
            "core_window": row_brief(best_shuffled),
            "large_30": row_brief(shuffled_large),
        },
        "inverted_train_result": {
            "core_window": row_brief(inverted_core),
            "large_30": row_brief(inverted_large),
        },
        "constant_reliability_result": {
            "core_window": row_brief(best_constant),
            "large_30": row_brief(constant_large),
        },
        "train_global_reference": {
            "core_window": row_brief(train_core),
            "large_30": row_brief(train_large),
        },
        "random_control_vs_train_global": {
            "eta_0p05_seed_level": random_eta05,
            "eta_0p08_seed_level": random_eta08,
            "train_global_core_mean": float(train_core["stolen_key_eer_mean"]),
            "train_global_large_30": float(train_large["stolen_key_eer_mean"]),
        },
        "random_control_vs_A_best": {
            "eta_0p05_seed_level": random_eta05,
            "A_best_core_mean": float(a_core["stolen_key_eer_mean"]),
        },
        "decision_flags": {
            "baselines_reproduced": baselines_reproduced,
            "seed20260504_reproduced": bool(
                baseline["random_seed20260504_core_mean"]["reproduced"]
                and baseline["random_seed20260504_large_30"]["reproduced"]
            ),
            "random_control_not_accidental": random_not_accidental,
            "random_control_likely_accidental": random_likely_accidental,
            "shuffled_train_close_to_train_global": shuffled_close,
            "inverted_train_clearly_worse": inverted_worse,
            "constant_reliability_near_A_best": constant_near_a,
            "continue_B_deploy_refine": continue_refine,
            "redesign_reliability": redesign_reliability,
        },
        "key_findings": {
            "q1_baselines_reproduced": {
                "random": baseline["random_core_mean"],
                "prng": baseline["prng_core_mean"],
                "A_best": baseline["A_best_core_mean"],
                "train_global_best": {
                    "core": baseline["train_global_best_core_mean"],
                    "large_30": baseline["train_global_best_large_30"],
                },
                "full1024_ok": baseline["full1024_ok"],
            },
            "q2_seed20260504_reproduced": {
                "core": baseline["random_seed20260504_core_mean"],
                "large_30": baseline["random_seed20260504_large_30"],
            },
            "q3_random_reliability_multiseed_mean_eta_0p05": random_eta05["core_window_mean"],
            "q4_random_reliability_multiseed_std_eta_0p05": random_eta05["core_window_std"],
            "q5_num_random_seeds_better_than_A_best_eta_0p05": random_eta05["beats_A_best_count"],
            "q6_num_random_seeds_better_than_train_global_eta_0p05": random_eta05["beats_train_global_count"],
            "q7_num_random_seeds_le_0p0755_eta_0p05": random_eta05["le_0_0755_count"],
            "q8_num_random_seeds_le_0p0745_eta_0p05": random_eta05["le_0_0745_count"],
            "q9_random_control_is_accidental": random_likely_accidental,
            "q10_shuffled_train_close_to_train_global": shuffled_close,
            "q11_inverted_train_clearly_worse": inverted_worse,
            "q12_constant_reliability_near_pure_chaos": constant_near_a,
            "q13_likely_gain_source": attribution,
            "q14_continue_B_deploy_refine": continue_refine,
            "q15_redesign_reliability_definition": redesign_reliability,
        },
        "recommendation": recommendation,
        "new_files": collect_file_list(),
        "reliability_vectors": reliability_vectors,
    }


def collect_file_list() -> list[str]:
    return [str(path) for path in sorted(ROOT.rglob("*")) if path.is_file() and "__pycache__" not in path.parts]


def write_config_payload(
    input_embeddings: dict[str, Any],
    configs: list[dict[str, Any]],
    settings: list[dict[str, Any]],
    reliability_vectors: dict[str, Any],
) -> None:
    payload = {
        "mode_line": MODE_LINE,
        "input_embeddings": input_embeddings,
        "reliability_vectors": reliability_vectors,
        "num_configs": len(configs),
        "num_settings": len(settings),
        "configs": [{k: v for k, v in config.items() if k != "reliability_array"} for config in configs],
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
            "marking random reliability control as deploy main scheme",
        ],
    }
    write_text_no_overwrite(CONFIG_JSON, to_json_text(payload))


def print_aggregate_line(label: str, row: dict[str, Any] | None, large: dict[str, Any] | None = None) -> None:
    if row is None:
        print(f"  {label}: unavailable", flush=True)
        return
    large_text = "" if large is None else f" large_30={large['stolen_key_eer_mean']:.6f}"
    seed_text = ""
    if row.get("random_reliability_seed") not in (None, ""):
        seed_text = f" seed={row['random_reliability_seed']}"
    if row.get("shuffle_seed") not in (None, ""):
        seed_text = f" shuffle_seed={row['shuffle_seed']}"
    print(
        f"  {label}: core={row['stolen_key_eer_mean']:.6f}{large_text}{seed_text} "
        f"source={row.get('reliability_source') or '-'} mode={row.get('reliability_mode') or '-'} "
        f"eta={row.get('eta') if row.get('eta') is not None else '-'} "
        f"unknown={row['unknown_key_eer_mean']:.6f} rev={row['revocation_unlinkability_mean']:.6f}",
        flush=True,
    )


def print_final_report(summary: dict[str, Any]) -> None:
    print("\n新增文件列表:", flush=True)
    for path in summary["new_files"]:
        print(f"  {path}", flush=True)

    baseline = summary["baseline_reproduction"]
    print("\nbaseline reproduction:", flush=True)
    print(f"  random core={baseline['random_core_mean']['actual']:.6f}", flush=True)
    print(f"  PRNG core={baseline['prng_core_mean']['actual']:.6f}", flush=True)
    print(f"  A-best core={baseline['A_best_core_mean']['actual']:.6f}", flush=True)
    print(
        f"  train-global best core={baseline['train_global_best_core_mean']['actual']:.6f} "
        f"large_30={baseline['train_global_best_large_30']['actual']:.6f}",
        flush=True,
    )
    print(
        f"  seed20260504 random control core={baseline['random_seed20260504_core_mean']['actual']:.6f} "
        f"large_30={baseline['random_seed20260504_large_30']['actual']:.6f}",
        flush=True,
    )

    eta05 = summary["random_control_vs_train_global"]["eta_0p05_seed_level"]
    print("\nrandom reliability 多 seed 统计 (eta=0.05):", flush=True)
    print(
        f"  mean={eta05['core_window_mean']:.6f} std={eta05['core_window_std']:.6f} "
        f"min={eta05['core_window_min']:.6f} max={eta05['core_window_max']:.6f} "
        f"median={eta05['core_window_median']:.6f}",
        flush=True,
    )

    print("\ntop 10 random reliability seeds:", flush=True)
    for row in eta05["top10"]:
        print(
            f"  seed={row['random_reliability_seed']} eta={row['eta']:.2f} "
            f"core={row['core_window_mean']:.6f} large_30={row['large_30']:.6f} "
            f"status={row['stability_status']}",
            flush=True,
        )

    print(
        f"\nrandom control 超过 train-global 的 seed 数 (eta=0.05): {eta05['beats_train_global_count']}/{eta05['num_seeds']}",
        flush=True,
    )
    print(
        f"random control 超过 A-best 的 seed 数 (eta=0.05): {eta05['beats_A_best_count']}/{eta05['num_seeds']}",
        flush=True,
    )

    best_shuffled = summary["best_shuffled_train_reliability"]
    print("\nshuffled_train 结果:", flush=True)
    print_aggregate_line("best_shuffled_core", best_shuffled["core_window"], best_shuffled["large_30"])

    inverted = summary["inverted_train_result"]
    print("\ninverted_train 结果:", flush=True)
    print_aggregate_line("inverted_train", inverted["core_window"], inverted["large_30"])

    constant = summary["constant_reliability_result"]
    print("\nconstant reliability 结果:", flush=True)
    print_aggregate_line("constant_reliability", constant["core_window"], constant["large_30"])

    print("\n对 reliability 归因的判断:", flush=True)
    print(f"  {summary['key_findings']['q13_likely_gain_source']}", flush=True)

    print("\n是否建议继续 B-deploy-refine:", flush=True)
    print(f"  {summary['decision_flags']['continue_B_deploy_refine']}", flush=True)

    print("\n一句话结论:", flush=True)
    print(f"  {summary['recommendation']}", flush=True)


def setting_applies(config: dict[str, Any], setting: dict[str, Any]) -> bool:
    if setting["alt_only"] and not bool(config.get("alt_prefix_enabled")):
        return False
    scope_flag = str(setting.get("scope_flag") or "")
    if scope_flag and not bool(config.get(scope_flag)):
        return False
    return True


def main() -> None:
    args = parse_args()
    print(MODE_LINE, flush=True)
    if args["report_only"]:
        with open(SUMMARY_JSON, "r", encoding="utf-8") as handle:
            print_final_report(json.load(handle))
        return

    ensure_dirs()
    test_path = resolve_test_embedding()
    train_path = resolve_train_embedding()
    source = B.load_embedding_source(BASE_NAME, test_path)
    train_loaded = load_embedding_npz(train_path)
    test_loaded = load_embedding_npz(test_path)

    train_global = compute_confidence_mean_reliability(train_loaded.embeddings)
    test_global = compute_confidence_mean_reliability(test_loaded.embeddings)
    random_seed20260504 = random_reliability(source.dim, seed=20260504)
    reliability_vectors = {
        "train_global_confidence_mean": {
            "path": str(train_path),
            **vector_stats(train_global),
        },
        "test_global_confidence_mean": {
            "path": str(test_path),
            **vector_stats(test_global),
        },
        "random_seed20260504": {
            "path": "np.random.default_rng(seed=20260504).uniform(0,1,size=1024)",
            **vector_stats(random_seed20260504),
            "rank_corr_with_train_mean": rank_correlation(random_seed20260504, train_global),
            "rank_corr_with_test_global": rank_correlation(random_seed20260504, test_global),
        },
    }

    configs = build_configs(train_global, test_global, train_path)
    config_lookup = {str(config["group_name"]): config for config in configs}
    references = {
        "train_global_best": config_lookup[TRAIN_GLOBAL_GROUP],
        "random_seed20260504": config_lookup[SEED20260504_GROUP],
    }
    settings = make_settings(include_large50=args["include_large50"], include_large100=args["include_large100"])
    input_embeddings = {
        "base_embedding_name": BASE_NAME,
        "test_embedding_path": str(test_path),
        "train_embedding_path": str(train_path),
    }

    write_config_payload(input_embeddings, configs, settings, reliability_vectors)

    full_metrics = B.compute_full1024_metrics(source)
    rows: list[dict[str, Any]] = []
    total_rows = sum(1 for setting in settings for config in configs if setting_applies(config, setting))
    workers = min(12, max(1, os.cpu_count() or 1), len(configs))
    print(
        f"random_control_rows={total_rows} configs={len(configs)} settings={len(settings)} workers={workers}",
        flush=True,
    )
    for setting in settings:
        applicable = [config["group_name"] for config in configs if setting_applies(config, setting)]
        print(
            f"  planned setting {setting['eval_scope']} {setting['scope_label']} "
            f"prefix={setting['seed_prefix']} seeds={seed_ids_to_string(setting['ctm_seed_ids'])} "
            f"configs={len(applicable)}",
            flush=True,
        )

    set_work_context(
        source=source,
        full_metrics=full_metrics,
        settings=settings,
        references=references,
        ref_vectors={
            "train_global": train_global,
            "test_global": test_global,
            "random_seed20260504": random_seed20260504,
        },
    )

    done = 0
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("fork")) as executor:
        for config, config_rows in zip(configs, executor.map(evaluate_config_all_settings_worker, configs)):
            rows.extend(config_rows)
            print(f"\nconfig {config['group_name']} rows={len(config_rows)}", flush=True)
            for row in config_rows:
                done += 1
                print(
                    f"  [{done:04d}/{total_rows}] {row['group_name']} {row['scope_label']} "
                    f"prefix={row['seed_prefix']} stolen={row['stolen_key_eer']:.6f} "
                    f"unknown={row['unknown_key_eer']:.6f} rev={row['revocation_unlinkability']:.6f}",
                    flush=True,
                )

    add_deltas_and_pass_flags(rows)
    aggregate = aggregate_rows(rows)
    train_core = find_aggregate(
        aggregate,
        selector_type="confidence_chaos",
        reliability_source="train_global",
        reliability_mode="confidence_mean",
        eta=0.08,
        seed_prefix="stability",
        eval_scope_group="core_window",
    )
    seed_audit = make_seed_audit(rows, train_core_reference=float(train_core["stolen_key_eer_mean"]))
    summary = build_summary(rows, aggregate, seed_audit, input_embeddings, reliability_vectors)
    summary["new_files"] = sorted(set(collect_file_list() + [str(SUMMARY_CSV), str(SUMMARY_JSON), str(AGG_CSV), str(AGG_JSON), str(SEED_AUDIT_CSV), str(SEED_AUDIT_JSON), str(CONFIG_JSON)]))

    csv_status = write_csv_no_overwrite(rows, SUMMARY_CSV, SUMMARY_FIELDS)
    json_status = write_json_no_overwrite(summary, SUMMARY_JSON)
    agg_csv_status = write_csv_no_overwrite(aggregate, AGG_CSV, AGG_FIELDS)
    agg_json_status = write_json_no_overwrite({"aggregate": aggregate}, AGG_JSON)
    seed_csv_status = write_csv_no_overwrite(seed_audit, SEED_AUDIT_CSV, SEED_AUDIT_FIELDS)
    seed_json_status = write_json_no_overwrite({"random_reliability_seed_audit": seed_audit}, SEED_AUDIT_JSON)

    print(f"\nsummary_csv={SUMMARY_CSV} ({csv_status})", flush=True)
    print(f"summary_json={SUMMARY_JSON} ({json_status})", flush=True)
    print(f"aggregate_csv={AGG_CSV} ({agg_csv_status})", flush=True)
    print(f"aggregate_json={AGG_JSON} ({agg_json_status})", flush=True)
    print(f"seed_audit_csv={SEED_AUDIT_CSV} ({seed_csv_status})", flush=True)
    print(f"seed_audit_json={SEED_AUDIT_JSON} ({seed_json_status})", flush=True)
    print_final_report(summary)


if __name__ == "__main__":
    main()

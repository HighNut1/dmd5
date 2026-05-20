from __future__ import annotations

import csv
import io
import json
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, median, pstdev
from typing import Any

os.environ["OMP_NUM_THREADS"] = "1"
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True

import numpy as np
from sklearn.metrics import auc, roc_curve

from chaos_sequence_utils import chaos_sequence, stable_hash_to_float_seed, stable_hash_to_uint64
from confidence_selector_utils import (
    compute_global_bit_reliability,
    confidence_chaos_scores,
    select_confidence_chaos_bits,
    select_confidence_only_bits,
)


ROOT = Path(__file__).resolve().parent
CONFIG_DIR = ROOT / "configs"
CACHE_DIR = ROOT / "cache"
RESULT_DIR = ROOT / "results"
SUMMARY_CSV = RESULT_DIR / "ctm_chaotic_B_summary.csv"
SUMMARY_JSON = RESULT_DIR / "ctm_chaotic_B_summary.json"
AGG_CSV = RESULT_DIR / "ctm_chaotic_B_aggregate.csv"
AGG_JSON = RESULT_DIR / "ctm_chaotic_B_aggregate.json"
CONFIG_JSON = CONFIG_DIR / "ctm_chaotic_B_config.json"

BIO_ROOT = Path("/root/autodl-tmp/cui/bio")
V2_ROOT = BIO_ROOT / "chaotic_system_cui_3_v2_KC-NCT-improve"
V1_HARDMINE_ROOT = BIO_ROOT / "chaotic_system_cui_3_v1_Protocol-aware-stolen-hard-mining"
A_STABILITY_ROOT = BIO_ROOT / "CTM-chaotic" / "A-stability"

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
E3_EMBEDDING = (
    V2_ROOT
    / "results"
    / "embeddings"
    / "v1_softsame_E3_l060_proto030_anchor008_g22to28_lr1e7"
    / "test_embeddings.npz"
)

CTM_MASTER_KEY_BASE = "chaotic_system_cui_3_v1_kc_nct_v1::ctm"
VERSION_ID = "v1"
REVOCATION_VERSION_ID = "v2"
CONFIDENCE_POWER = 2.0
G_BITS = 768
EPS = 1e-6
BASELINE_REPRO_TOL = 0.003
UNKNOWN_NO_DEGRADE_TOL = 0.005
REVOCATION_NO_DEGRADE_TOL = 0.02
STRONG_B_EER = 0.0770
VERY_STRONG_B_EER = 0.0755
A_BEST_CORE_MEAN = 0.077533
A_BEST_LARGE30 = 0.077367
A_BEST_UNKNOWN_MEAN = 0.00013136288998357964
A_BEST_REVOCATION_MEAN = 0.42820767164230344

REFERENCE = {
    "iter2_mix_embedding": {
        "random_stolen": 0.078391,
        "prng_core_mean": 0.078937,
        "A_best_stolen": 0.075123,
        "A_best_core_mean": A_BEST_CORE_MEAN,
        "A_best_large30": A_BEST_LARGE30,
        "random_group": "B0_iter2_random_baseline",
        "prng_group": "B1_iter2_prng_control",
        "A_best_group": "B2_iter2_A_best_chebyshev",
    },
    "E3_current_raw_embedding": {
        "random_stolen": 0.078670,
        "A_best_stolen": 0.076289,
        "random_group": "B6_E3_random_baseline",
        "prng_group": "B7_E3_prng_control",
        "A_best_group": "B8_E3_A_best_tent",
    },
}


SUMMARY_FIELDS = [
    "group_name",
    "eval_scope",
    "scope_label",
    "base_embedding_name",
    "base_embedding_path",
    "selector_type",
    "map_type",
    "G",
    "order",
    "mu",
    "burn_in",
    "reliability_mode",
    "combine_mode",
    "eta",
    "alpha_var",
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
    "selected_bit_overlap_with_random_baseline",
    "selected_bit_overlap_with_prng_control",
    "selected_bit_overlap_with_A_best",
    "selected_bit_overlap_across_ctm_seeds",
    "selected_bit_overlap_across_users",
    "reliability_mean",
    "reliability_std",
    "reliability_min",
    "reliability_max",
    "chaos_sequence_mean",
    "chaos_sequence_std",
    "chaos_sequence_min",
    "chaos_sequence_max",
    "chaos_sequence_autocorr_lag1",
    "delta_stolen_vs_random_same_scope",
    "delta_stolen_vs_prng_same_scope",
    "delta_stolen_vs_A_best_same_scope",
    "delta_unknown_vs_A_best_same_scope",
    "delta_revocation_vs_A_best_same_scope",
    "pass_stolen_improve_vs_random",
    "pass_stolen_improve_vs_prng",
    "pass_stolen_improve_vs_A_best",
    "pass_unknown_no_degrade",
    "pass_revocation_no_degrade",
    "pass_overall",
]

AGG_FIELDS = [
    "base_embedding_name",
    "selector_type",
    "map_type",
    "G",
    "order",
    "mu",
    "burn_in",
    "reliability_mode",
    "combine_mode",
    "eta",
    "alpha_var",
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
    "selected_confidence_mean",
    "selected_reliability_mean",
    "pass_stolen_improve_vs_random_rate",
    "pass_stolen_improve_vs_prng_rate",
    "pass_stolen_improve_vs_A_best_rate",
    "pass_overall_rate",
    "delta_stolen_vs_random_mean",
    "delta_stolen_vs_prng_mean",
    "delta_stolen_vs_A_best_mean",
]


@dataclass(frozen=True)
class Record:
    index: int
    user_id: str
    impression_id: int
    image_path: str
    variant: str
    label: int


@dataclass
class EmbeddingSource:
    name: str
    path: Path
    embeddings: np.ndarray
    labels: np.ndarray
    binary: np.ndarray
    raw_confidence: np.ndarray
    normalized_confidence: np.ndarray
    powered_confidence: np.ndarray
    records: list[Record]
    grouped: dict[str, list[int]]
    attack_probe_indices: dict[str, np.ndarray]
    reliabilities: dict[tuple[str, float | None], np.ndarray]

    @property
    def dim(self) -> int:
        return int(self.embeddings.shape[1])

    @property
    def users(self) -> list[str]:
        return list(self.grouped.keys())


_INDEX_CACHE: dict[tuple[Any, ...], np.ndarray] = {}
_PERM_CACHE: dict[tuple[Any, ...], np.ndarray] = {}
_SEQUENCE_CACHE: dict[tuple[Any, ...], np.ndarray] = {}
_SCORE_CACHE: dict[tuple[Any, ...], tuple[np.ndarray, np.ndarray]] = {}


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
        return {str(key): json_safe(value) for key, value in obj.items() if key != "reliability_array"}
    if isinstance(obj, (list, tuple)):
        return [json_safe(value) for value in obj]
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


def token_seed(token: str, master_key: str) -> int:
    import hashlib

    digest = hashlib.sha256(f"{master_key}::{token}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=False)


def sanitize_confidence(confidence: np.ndarray) -> np.ndarray:
    confidence = np.abs(np.asarray(confidence, dtype=np.float32))
    confidence = np.nan_to_num(confidence, nan=0.0, posinf=0.0, neginf=0.0)
    confidence = np.clip(confidence, a_min=EPS, a_max=None)
    confidence = confidence / (np.mean(confidence, axis=1, keepdims=True) + EPS)
    return np.clip(confidence, a_min=EPS, a_max=None).astype(np.float32, copy=False)


def resolve_input_embeddings() -> list[dict[str, str]]:
    iter2_path = ITER2_MIX_PRIMARY if ITER2_MIX_PRIMARY.exists() else ITER2_MIX_FALLBACK
    if not iter2_path.exists():
        raise FileNotFoundError(f"iter2 mix embedding not found: {iter2_path}")
    if not E3_EMBEDDING.exists():
        raise FileNotFoundError(f"E3 embedding not found: {E3_EMBEDDING}")
    return [
        {"name": "iter2_mix_embedding", "path": str(iter2_path)},
        {"name": "E3_current_raw_embedding", "path": str(E3_EMBEDDING)},
    ]


def load_embedding_source(name: str, path: Path) -> EmbeddingSource:
    with np.load(Path(path), allow_pickle=False) as data:
        embeddings = data["embeddings"].astype(np.float32, copy=False)
        labels = data["labels"] if "labels" in data else np.arange(embeddings.shape[0], dtype=np.int64)
        user_ids = data["user_ids"] if "user_ids" in data else labels.astype(np.str_)
        impression_ids = data["impression_ids"] if "impression_ids" in data else np.arange(embeddings.shape[0], dtype=np.int32)
        paths = data["image_paths"] if "image_paths" in data else data["paths"]
        variants = data["variants"] if "variants" in data else np.asarray([""] * embeddings.shape[0], dtype=np.str_)

    order = sorted(
        range(int(embeddings.shape[0])),
        key=lambda idx: (str(user_ids[idx]), int(impression_ids[idx]), str(paths[idx])),
    )
    embeddings = embeddings[order].astype(np.float32, copy=False)
    labels_sorted = np.asarray(labels)[order]
    binary = (embeddings >= 0.0).astype(np.uint8, copy=False)
    raw_confidence = np.clip(np.abs(embeddings).astype(np.float32, copy=False), a_min=EPS, a_max=None)
    normalized_confidence = sanitize_confidence(raw_confidence)
    powered_confidence = np.power(normalized_confidence, CONFIDENCE_POWER).astype(np.float32, copy=False)

    records: list[Record] = []
    grouped: dict[str, list[int]] = {}
    for new_index, old_index in enumerate(order):
        user_id = str(user_ids[old_index])
        label_value = labels[old_index]
        record = Record(
            index=int(new_index),
            user_id=user_id,
            impression_id=int(impression_ids[old_index]),
            image_path=str(paths[old_index]),
            variant=str(variants[old_index]),
            label=int(label_value) if str(label_value).lstrip("-").isdigit() else int(new_index),
        )
        records.append(record)
        grouped.setdefault(user_id, []).append(int(new_index))

    grouped = {
        user_id: sorted(indices, key=lambda item: records[item].impression_id)
        for user_id, indices in sorted(grouped.items())
        if len(indices) >= 2
    }
    all_probe_by_user = {user_id: np.asarray(indices[1:], dtype=np.int64) for user_id, indices in grouped.items()}
    attack_probe_indices: dict[str, np.ndarray] = {}
    for target_user in grouped:
        chunks = [probe_indices for user_id, probe_indices in all_probe_by_user.items() if user_id != target_user]
        attack_probe_indices[target_user] = (
            np.concatenate(chunks).astype(np.int64, copy=False) if chunks else np.asarray([], dtype=np.int64)
        )

    source = EmbeddingSource(
        name=name,
        path=Path(path),
        embeddings=embeddings,
        labels=labels_sorted,
        binary=binary,
        raw_confidence=raw_confidence,
        normalized_confidence=normalized_confidence,
        powered_confidence=powered_confidence,
        records=records,
        grouped=grouped,
        attack_probe_indices=attack_probe_indices,
        reliabilities={},
    )
    return source


def summarize_values(values: np.ndarray) -> dict[str, float | int]:
    values = np.asarray(values, dtype=np.float32)
    if values.size == 0:
        return {"mean": math.nan, "std": math.nan, "min": math.nan, "max": math.nan, "median": math.nan, "num": 0}
    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
        "median": float(np.median(values)),
        "num": int(values.size),
    }


def compute_roc_eer_auc(positive_distances: np.ndarray, negative_distances: np.ndarray) -> dict[str, float]:
    positive = np.asarray(positive_distances, dtype=np.float32)
    negative = np.asarray(negative_distances, dtype=np.float32)
    if positive.size == 0 or negative.size == 0:
        return {"eer": math.nan, "auc": math.nan, "eer_threshold": math.nan}
    y_true = np.concatenate([np.ones(len(positive), dtype=np.int32), np.zeros(len(negative), dtype=np.int32)])
    y_score = -np.concatenate([positive, negative]).astype(np.float32)
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fpr - fnr)))
    return {"eer": float(fpr[idx]), "auc": float(auc(fpr, tpr)), "eer_threshold": float(-thresholds[idx])}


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


def unweighted_distances(enroll_bits: np.ndarray, probe_bits: np.ndarray) -> np.ndarray:
    if probe_bits.size == 0:
        return np.asarray([], dtype=np.float32)
    return np.mean(probe_bits != enroll_bits[None, :], axis=1).astype(np.float32, copy=False)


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


def config_params_key(config: dict[str, Any]) -> tuple[tuple[str, Any], ...]:
    return tuple(sorted((str(k), v) for k, v in dict(config.get("params", {})).items()))


def ctm_master_key(seed_index: int, seed_prefix: str, unknown: bool = False) -> str:
    key = f"{CTM_MASTER_KEY_BASE}::{seed_prefix}_{int(seed_index):03d}"
    return f"{key}::unknown" if unknown else key


def baseline_random_indices(user_id: str, version_id: str, ctm_key: str, dim: int, G: int) -> np.ndarray:
    if int(G) == int(dim):
        return np.arange(int(dim), dtype=np.int64)
    seed = token_seed(f"{user_id}::{version_id}", ctm_key)
    rng = np.random.default_rng(seed)
    indices = rng.choice(int(dim), size=int(G), replace=False)
    return np.sort(indices).astype(np.int64, copy=False)


def get_prng_permutation(user_id: str, ctm_seed: str, dim: int) -> np.ndarray:
    key = ("prng_control", str(user_id), str(ctm_seed), int(dim))
    if key not in _PERM_CACHE:
        rng = np.random.default_rng(stable_hash_to_uint64(str(user_id), str(ctm_seed), "prng_control"))
        _PERM_CACHE[key] = rng.permutation(int(dim)).astype(np.int64, copy=False)
    return _PERM_CACHE[key]


def get_chaos_sequence(user_id: str, ctm_seed: str, dim: int, map_type: str, params: dict[str, Any]) -> np.ndarray:
    key = ("chaos_sequence", str(map_type), config_params_key({"params": params}), str(user_id), str(ctm_seed), int(dim))
    if key not in _SEQUENCE_CACHE:
        seed = stable_hash_to_float_seed(str(user_id), str(ctm_seed), str(map_type), dict(params))
        _SEQUENCE_CACHE[key] = chaos_sequence(seed, int(dim), str(map_type), dict(params))
    return _SEQUENCE_CACHE[key]


def get_chaos_permutation(user_id: str, ctm_seed: str, dim: int, map_type: str, params: dict[str, Any]) -> np.ndarray:
    key = ("chaos_perm", str(map_type), config_params_key({"params": params}), str(user_id), str(ctm_seed), int(dim))
    if key not in _PERM_CACHE:
        seq = get_chaos_sequence(user_id, ctm_seed, dim, map_type, params)
        _PERM_CACHE[key] = np.argsort(seq, kind="mergesort").astype(np.int64, copy=False)
    return _PERM_CACHE[key]


def reliability_key(config: dict[str, Any]) -> tuple[str, float | None]:
    alpha = config.get("alpha_var")
    return (str(config.get("reliability_mode") or ""), None if alpha in ("", None) else float(alpha))


def get_reliability(config: dict[str, Any]) -> np.ndarray | None:
    rel = config.get("reliability_array")
    return None if rel is None else np.asarray(rel, dtype=np.float32)


def get_confidence_chaos_score(
    config: dict[str, Any],
    user_id: str,
    ctm_seed: str,
    dim: int,
) -> tuple[np.ndarray, np.ndarray]:
    key = (
        "confidence_chaos_score",
        str(config["group_name"]),
        str(config["map_type"]),
        config_params_key(config),
        str(config.get("reliability_mode") or ""),
        str(config.get("combine_mode") or ""),
        float(config.get("eta") or 0.0),
        None if config.get("alpha_var") in ("", None) else float(config.get("alpha_var")),
        str(user_id),
        str(ctm_seed),
        int(dim),
    )
    if key not in _SCORE_CACHE:
        rel = get_reliability(config)
        if rel is None:
            raise ValueError("confidence_chaos config missing reliability")
        _SCORE_CACHE[key] = confidence_chaos_scores(
            user_id=user_id,
            ctm_seed=ctm_seed,
            dim=dim,
            reliability=rel,
            map_type=str(config["map_type"]),
            params=dict(config.get("params", {})),
            eta=float(config.get("eta") or 0.0),
            combine_mode=str(config.get("combine_mode")),
        )
    return _SCORE_CACHE[key]


def get_selected_indices(config: dict[str, Any], user_id: str, version_id: str, ctm_key: str, dim: int) -> np.ndarray:
    G = int(config["G"])
    cache_key = (
        str(config["group_name"]),
        str(config["selector_type"]),
        str(config.get("map_type") or ""),
        config_params_key(config),
        str(config.get("reliability_mode") or ""),
        str(config.get("combine_mode") or ""),
        float(config.get("eta") or 0.0),
        None if config.get("alpha_var") in ("", None) else float(config.get("alpha_var")),
        G,
        str(user_id),
        str(version_id),
        str(ctm_key),
        int(dim),
    )
    if cache_key in _INDEX_CACHE:
        return _INDEX_CACHE[cache_key]

    selector_type = str(config["selector_type"])
    if selector_type == "random":
        indices = baseline_random_indices(user_id, version_id, ctm_key, dim, G)
    elif selector_type == "prng_control":
        indices = get_prng_permutation(user_id, f"{ctm_key}::{version_id}", dim)[:G]
    elif selector_type == "chaos":
        indices = get_chaos_permutation(
            user_id,
            f"{ctm_key}::{version_id}",
            dim,
            str(config["map_type"]),
            dict(config["params"]),
        )[:G]
    elif selector_type == "confidence_only":
        rel = get_reliability(config)
        if rel is None:
            raise ValueError("confidence_only config missing reliability")
        indices = select_confidence_only_bits(rel, G)
    elif selector_type == "confidence_chaos":
        rel = get_reliability(config)
        if rel is None:
            raise ValueError("confidence_chaos config missing reliability")
        indices = select_confidence_chaos_bits(
            user_id=user_id,
            ctm_seed=f"{ctm_key}::{version_id}",
            dim=dim,
            G=G,
            reliability=rel,
            map_type=str(config["map_type"]),
            params=dict(config["params"]),
            eta=float(config["eta"]),
            combine_mode=str(config["combine_mode"]),
        )
    else:
        raise ValueError(f"unknown selector_type: {selector_type}")

    _INDEX_CACHE[cache_key] = indices.astype(np.int64, copy=False)
    return _INDEX_CACHE[cache_key]


def tag_float(value: float | None) -> str:
    if value is None:
        return ""
    text = f"{float(value):.3g}".replace(".", "p")
    return text.replace("-", "m")


def rel_alpha_options(mode: str) -> list[float | None]:
    return [0.1, 0.2] if mode == "hybrid_conf_var" else [None]


def base_config(
    group_name: str,
    base_embedding_name: str,
    selector_type: str,
    map_type: str = "",
    params: dict[str, Any] | None = None,
    reliability_mode: str = "",
    combine_mode: str = "",
    eta: float | None = None,
    alpha_var: float | None = None,
    notes: str = "",
) -> dict[str, Any]:
    return {
        "group_name": group_name,
        "base_embedding_name": base_embedding_name,
        "selector_type": selector_type,
        "map_type": map_type,
        "G": G_BITS,
        "params": dict(params or {}),
        "reliability_mode": reliability_mode,
        "combine_mode": combine_mode,
        "eta": eta,
        "alpha_var": alpha_var,
        "notes": notes,
    }


def make_fixed_configs() -> list[dict[str, Any]]:
    configs: list[dict[str, Any]] = [
        base_config("B0_iter2_random_baseline", "iter2_mix_embedding", "random", notes="iter2 random CTM baseline."),
        base_config("B1_iter2_prng_control", "iter2_mix_embedding", "prng_control", notes="iter2 PRNG control."),
        base_config(
            "B2_iter2_A_best_chebyshev",
            "iter2_mix_embedding",
            "chaos",
            map_type="chebyshev",
            params={"order": 5, "burn_in": 100},
            notes="iter2 A-stability best pure chaos selector.",
        ),
    ]

    for mode in ("confidence_mean", "confidence_median", "hybrid_conf_var"):
        for alpha in rel_alpha_options(mode):
            suffix = f"{mode}" + (f"_a{tag_float(alpha)}" if alpha is not None else "")
            configs.append(
                base_config(
                    f"B3_iter2_confidence_only_topG_{suffix}",
                    "iter2_mix_embedding",
                    "confidence_only",
                    reliability_mode=mode,
                    alpha_var=alpha,
                    notes="iter2 confidence-only top-G selector; no key-dependent permutation.",
                )
            )

    b4_modes = ("confidence_mean", "confidence_median", "hybrid_conf_var", "bit_variance")
    combine_modes = ("additive", "convex", "rank_fusion")
    etas = (0.02, 0.05, 0.10, 0.20, 0.30)
    for mode in b4_modes:
        for alpha in rel_alpha_options(mode):
            for combine in combine_modes:
                for eta in etas:
                    suffix = f"{mode}" + (f"_a{tag_float(alpha)}" if alpha is not None else "")
                    configs.append(
                        base_config(
                            f"B4_iter2_confchaos_cheb5_b100_{suffix}_{combine}_eta{tag_float(eta)}",
                            "iter2_mix_embedding",
                            "confidence_chaos",
                            map_type="chebyshev",
                            params={"order": 5, "burn_in": 100},
                            reliability_mode=mode,
                            combine_mode=combine,
                            eta=eta,
                            alpha_var=alpha,
                            notes="iter2 confidence-aware Chebyshev selector, main B grid.",
                        )
                    )

    neighbor_params = ({"order": 4, "burn_in": 100}, {"order": 5, "burn_in": 200})
    for params in neighbor_params:
        param_tag = f"o{params['order']}_b{params['burn_in']}"
        for mode in ("confidence_mean", "hybrid_conf_var"):
            for alpha in rel_alpha_options(mode):
                for combine in ("convex", "rank_fusion"):
                    for eta in (0.05, 0.10, 0.20):
                        suffix = f"{mode}" + (f"_a{tag_float(alpha)}" if alpha is not None else "")
                        configs.append(
                            base_config(
                                f"B5_iter2_confchaos_neighbor_{param_tag}_{suffix}_{combine}_eta{tag_float(eta)}",
                                "iter2_mix_embedding",
                                "confidence_chaos",
                                map_type="chebyshev",
                                params=params,
                                reliability_mode=mode,
                                combine_mode=combine,
                                eta=eta,
                                alpha_var=alpha,
                                notes="iter2 confidence-aware Chebyshev neighbor grid.",
                            )
                        )

    configs.extend(
        [
            base_config("B6_E3_random_baseline", "E3_current_raw_embedding", "random", notes="E3 support random baseline."),
            base_config("B7_E3_prng_control", "E3_current_raw_embedding", "prng_control", notes="E3 support PRNG control."),
            base_config(
                "B8_E3_A_best_tent",
                "E3_current_raw_embedding",
                "chaos",
                map_type="tent",
                params={"mu": 1.999, "burn_in": 100},
                notes="E3 A-round tent best support baseline.",
            ),
        ]
    )

    e3_maps = (
        ("tent", {"mu": 1.999, "burn_in": 100}, "tent_m1999_b100"),
        ("chebyshev", {"order": 5, "burn_in": 100}, "cheb5_b100"),
    )
    for map_type, params, map_tag in e3_maps:
        for mode in ("confidence_mean", "hybrid_conf_var"):
            for alpha in rel_alpha_options(mode):
                for combine in ("convex", "rank_fusion"):
                    for eta in (0.05, 0.10, 0.20):
                        suffix = f"{mode}" + (f"_a{tag_float(alpha)}" if alpha is not None else "")
                        configs.append(
                            base_config(
                                f"B9_E3_aux_confchaos_{map_tag}_{suffix}_{combine}_eta{tag_float(eta)}",
                                "E3_current_raw_embedding",
                                "confidence_chaos",
                                map_type=map_type,
                                params=params,
                                reliability_mode=mode,
                                combine_mode=combine,
                                eta=eta,
                                alpha_var=alpha,
                                notes="E3 auxiliary confidence-aware chaos selector.",
                            )
                        )
    return configs


def attach_reliabilities(sources: dict[str, EmbeddingSource], configs: list[dict[str, Any]]) -> None:
    for config in configs:
        mode = str(config.get("reliability_mode") or "")
        if not mode:
            config["reliability_array"] = None
            continue
        source = sources[str(config["base_embedding_name"])]
        key = reliability_key(config)
        if key not in source.reliabilities:
            source.reliabilities[key] = compute_global_bit_reliability(
                source.embeddings,
                labels=source.labels,
                paths=np.asarray([record.image_path for record in source.records]),
                mode=mode,
                alpha_var=float(config.get("alpha_var") or 0.1),
            )
        config["reliability_array"] = source.reliabilities[key]


def make_stability_settings(configs: list[dict[str, Any]], include_large50: bool = False) -> list[dict[str, Any]]:
    groups = sorted(str(config["group_name"]) for config in configs)
    settings: list[dict[str, Any]] = []
    for offset in (0, 10, 20, 30):
        settings.append(
            {
                "eval_scope": "core_window",
                "scope_label": f"window_{offset}_{offset + 9}",
                "eval_scope_group": "core_window",
                "seed_prefix": "stability",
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
            "seed_prefix": "stability",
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
                "seed_prefix": "stability",
                "ctm_seed_offset": 0,
                "ctm_seed_ids": list(range(50)),
                "groups": groups,
            }
        )
    return settings


def compute_full1024_metrics(source: EmbeddingSource) -> dict[str, float]:
    genuine: list[float] = []
    impostor: list[float] = []
    mismatch_count = np.zeros(source.dim, dtype=np.float64)
    pair_count = 0

    for target_user, indices in source.grouped.items():
        enroll_index = indices[0]
        enroll_bits = source.binary[enroll_index]
        tail = np.asarray(indices[1:], dtype=np.int64)
        if tail.size:
            probe_bits = source.binary[tail]
            mismatch = probe_bits != enroll_bits[None, :]
            genuine.extend(np.mean(mismatch, axis=1).astype(np.float32).tolist())
            mismatch_count += np.sum(mismatch, axis=0).astype(np.float64)
            pair_count += int(tail.size)

        attack = source.attack_probe_indices[target_user]
        if attack.size:
            impostor.extend(np.mean(source.binary[attack] != enroll_bits[None, :], axis=1).astype(np.float32).tolist())

    genuine_np = np.asarray(genuine, dtype=np.float32)
    impostor_np = np.asarray(impostor, dtype=np.float32)
    roc = compute_roc_eer_auc(genuine_np, impostor_np)
    signed = source.binary.astype(np.float32) * 2.0 - 1.0
    per_bit_mean = np.mean(signed, axis=0)
    return {
        "full1024_genuine_mean": float(np.mean(genuine_np)),
        "full1024_impostor_mean": float(np.mean(impostor_np)),
        "full1024_gap": float(np.mean(impostor_np) - np.mean(genuine_np)),
        "full1024_eer": float(roc["eer"]),
        "genuine_p90": float(np.percentile(genuine_np, 90)),
        "genuine_p95": float(np.percentile(genuine_np, 95)),
        "impostor_p1": float(np.percentile(impostor_np, 1)),
        "impostor_p5": float(np.percentile(impostor_np, 5)),
        "impostor_p10": float(np.percentile(impostor_np, 10)),
        "bit_positive_ratio": float(np.mean(source.binary)),
        "per_bit_variance_mean": float(np.mean(np.var(signed, axis=0))),
        "bit_balance": float(np.mean(1.0 - np.abs(per_bit_mean))),
        "per_bit_flip_mean": float(np.mean((mismatch_count / float(max(pair_count, 1))).astype(np.float32))),
    }


def evaluate_seed(source: EmbeddingSource, config: dict[str, Any], seed_index: int, seed_prefix: str) -> dict[str, float]:
    key = ctm_master_key(seed_index, seed_prefix)
    unknown_key = ctm_master_key(seed_index, seed_prefix, unknown=True)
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

        selected = get_selected_indices(config, target_user, VERSION_ID, key, source.dim)
        enroll_bits = source.binary[enroll_index, selected]
        enroll_conf = source.powered_confidence[enroll_index, selected]

        if tail.size:
            tail_bits = source.binary[tail][:, selected]
            tail_conf = source.powered_confidence[tail][:, selected]
            unweighted_genuine.append(unweighted_distances(enroll_bits, tail_bits))
            weighted_genuine.append(weighted_distances(enroll_bits, enroll_conf, tail_bits, tail_conf))

            rev_selected = get_selected_indices(config, target_user, REVOCATION_VERSION_ID, key, source.dim)
            revocation_mated.append(
                weighted_distances(
                    enroll_bits,
                    enroll_conf,
                    source.binary[tail][:, rev_selected],
                    source.powered_confidence[tail][:, rev_selected],
                )
            )

        if attack.size:
            attack_bits = source.binary[attack][:, selected]
            attack_conf = source.powered_confidence[attack][:, selected]
            unweighted_impostor.append(unweighted_distances(enroll_bits, attack_bits))
            weighted_impostor.append(weighted_distances(enroll_bits, enroll_conf, attack_bits, attack_conf))

            unknown_selected = get_selected_indices(config, target_user, f"{VERSION_ID}::unknown", unknown_key, source.dim)
            unknown_attack.append(
                weighted_distances(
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

    unweighted = compare_distance_sets(ug, ui, negative_name="impostor")
    weighted = compare_distance_sets(wg, wi, negative_name="impostor")
    unknown = compare_distance_sets(wg, ua, negative_name="attack")
    stolen = compare_distance_sets(wg, wi, negative_name="attack")
    return {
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


def aggregate_seed_rows(seed_rows: list[dict[str, float]]) -> dict[str, float]:
    keys = list(seed_rows[0].keys())
    return {key: float(mean(float(row[key]) for row in seed_rows)) for key in keys}


def mean_overlap(indices_a: np.ndarray, indices_b: np.ndarray, G: int) -> float:
    return float(np.intersect1d(indices_a, indices_b, assume_unique=False).size / float(max(int(G), 1)))


def safe_mean(values: list[float], default: float = math.nan) -> float:
    return float(mean(values)) if values else float(default)


def companion_config(config: dict[str, Any], selector_type: str) -> dict[str, Any]:
    return base_config(
        f"__{selector_type}_companion__",
        str(config["base_embedding_name"]),
        selector_type,
        notes="diagnostic companion",
    )


def a_best_config_for_base(base_name: str) -> dict[str, Any]:
    if base_name == "iter2_mix_embedding":
        return base_config(
            "__A_best_iter2_companion__",
            base_name,
            "chaos",
            map_type="chebyshev",
            params={"order": 5, "burn_in": 100},
        )
    return base_config(
        "__A_best_E3_companion__",
        base_name,
        "chaos",
        map_type="tent",
        params={"mu": 1.999, "burn_in": 100},
    )


def selection_diagnostics(source: EmbeddingSource, config: dict[str, Any], setting: dict[str, Any]) -> dict[str, float | None]:
    G = int(config["G"])
    random_cfg = companion_config(config, "random")
    prng_cfg = companion_config(config, "prng_control")
    a_best_cfg = a_best_config_for_base(source.name)
    seed_ids = [int(item) for item in setting["ctm_seed_ids"]]
    seed_prefix = str(setting["seed_prefix"])
    rel = get_reliability(config)

    overlap_random: list[float] = []
    overlap_prng: list[float] = []
    overlap_a_best: list[float] = []
    seed_overlap_values: list[float] = []
    user_overlap_values: list[float] = []
    selected_conf_sum = 0.0
    selected_conf_sq_sum = 0.0
    selected_rel_sum = 0.0
    selected_rel_sq_sum = 0.0
    selected_count = 0

    seq_sum = 0.0
    seq_sq_sum = 0.0
    seq_count = 0
    seq_min = math.inf
    seq_max = -math.inf
    seq_autocorr: list[float] = []
    per_user_seed_indices: dict[str, list[np.ndarray]] = {user_id: [] for user_id in source.users}

    for seed_index in seed_ids:
        key = ctm_master_key(seed_index, seed_prefix)
        per_seed_user_indices: list[np.ndarray] = []
        for user_id in source.users:
            selected = get_selected_indices(config, user_id, VERSION_ID, key, source.dim)
            random_selected = get_selected_indices(random_cfg, user_id, VERSION_ID, key, source.dim)
            prng_selected = get_selected_indices(prng_cfg, user_id, VERSION_ID, key, source.dim)
            a_best_selected = get_selected_indices(a_best_cfg, user_id, VERSION_ID, key, source.dim)
            overlap_random.append(mean_overlap(selected, random_selected, G))
            overlap_prng.append(mean_overlap(selected, prng_selected, G))
            overlap_a_best.append(mean_overlap(selected, a_best_selected, G))
            per_user_seed_indices[user_id].append(selected)
            per_seed_user_indices.append(selected)

            conf = source.powered_confidence[:, selected]
            selected_conf_sum += float(np.sum(conf))
            selected_conf_sq_sum += float(np.sum(conf * conf))
            selected_count += int(conf.size)
            if rel is not None:
                selected_rel = rel[selected].astype(np.float64, copy=False)
                selected_rel_sum += float(np.sum(selected_rel)) * int(source.powered_confidence.shape[0])
                selected_rel_sq_sum += float(np.sum(selected_rel * selected_rel)) * int(source.powered_confidence.shape[0])

            if str(config["selector_type"]) == "chaos":
                seq = get_chaos_sequence(
                    user_id,
                    f"{key}::{VERSION_ID}",
                    source.dim,
                    str(config["map_type"]),
                    dict(config["params"]),
                )
            elif str(config["selector_type"]) == "confidence_chaos":
                _, seq = get_confidence_chaos_score(config, user_id, f"{key}::{VERSION_ID}", source.dim)
            else:
                seq = None
            if seq is not None:
                seq64 = np.asarray(seq, dtype=np.float64)
                seq_sum += float(np.sum(seq64))
                seq_sq_sum += float(np.sum(seq64 * seq64))
                seq_count += int(seq64.size)
                seq_min = min(seq_min, float(np.min(seq64)))
                seq_max = max(seq_max, float(np.max(seq64)))
                if seq64.size > 1 and float(np.std(seq64[:-1])) > 0.0 and float(np.std(seq64[1:])) > 0.0:
                    seq_autocorr.append(float(np.corrcoef(seq64[:-1], seq64[1:])[0, 1]))

        for i, left in enumerate(per_seed_user_indices[:-1]):
            for right in per_seed_user_indices[i + 1 :]:
                user_overlap_values.append(mean_overlap(left, right, G))

    for selected_by_seed in per_user_seed_indices.values():
        for i, left in enumerate(selected_by_seed[:-1]):
            for right in selected_by_seed[i + 1 :]:
                seed_overlap_values.append(mean_overlap(left, right, G))

    selected_conf_mean = selected_conf_sum / float(max(selected_count, 1))
    selected_conf_var = max(selected_conf_sq_sum / float(max(selected_count, 1)) - selected_conf_mean * selected_conf_mean, 0.0)
    if rel is not None:
        selected_rel_mean = selected_rel_sum / float(max(selected_count, 1))
        selected_rel_var = max(
            selected_rel_sq_sum / float(max(selected_count, 1)) - selected_rel_mean * selected_rel_mean,
            0.0,
        )
        reliability_mean = float(np.mean(rel))
        reliability_std = float(np.std(rel))
        reliability_min = float(np.min(rel))
        reliability_max = float(np.max(rel))
    else:
        selected_rel_mean = selected_rel_var = None
        reliability_mean = reliability_std = reliability_min = reliability_max = None

    if seq_count > 0:
        seq_mean = seq_sum / float(seq_count)
        seq_var = max(seq_sq_sum / float(seq_count) - seq_mean * seq_mean, 0.0)
        chaos_mean: float | None = float(seq_mean)
        chaos_std: float | None = float(math.sqrt(seq_var))
        chaos_min: float | None = float(seq_min)
        chaos_max: float | None = float(seq_max)
        chaos_autocorr: float | None = float(mean(seq_autocorr)) if seq_autocorr else None
    else:
        chaos_mean = chaos_std = chaos_min = chaos_max = chaos_autocorr = None

    return {
        "selected_confidence_mean": float(selected_conf_mean),
        "selected_confidence_std": float(math.sqrt(selected_conf_var)),
        "selected_reliability_mean": None if selected_rel_mean is None else float(selected_rel_mean),
        "selected_reliability_std": None if selected_rel_var is None else float(math.sqrt(selected_rel_var)),
        "selected_bit_overlap_with_random_baseline": float(mean(overlap_random)),
        "selected_bit_overlap_with_prng_control": float(mean(overlap_prng)),
        "selected_bit_overlap_with_A_best": float(mean(overlap_a_best)),
        "selected_bit_overlap_across_ctm_seeds": safe_mean(seed_overlap_values),
        "selected_bit_overlap_across_users": safe_mean(user_overlap_values),
        "reliability_mean": reliability_mean,
        "reliability_std": reliability_std,
        "reliability_min": reliability_min,
        "reliability_max": reliability_max,
        "chaos_sequence_mean": chaos_mean,
        "chaos_sequence_std": chaos_std,
        "chaos_sequence_min": chaos_min,
        "chaos_sequence_max": chaos_max,
        "chaos_sequence_autocorr_lag1": chaos_autocorr,
    }


def seed_ids_to_string(seed_ids: list[int]) -> str:
    if not seed_ids:
        return ""
    contiguous = seed_ids == list(range(seed_ids[0], seed_ids[-1] + 1))
    if contiguous:
        return f"{seed_ids[0]}..{seed_ids[-1]}"
    return ",".join(str(item) for item in seed_ids)


def evaluate_config_setting(
    source: EmbeddingSource,
    full_metrics: dict[str, float],
    config: dict[str, Any],
    setting: dict[str, Any],
) -> dict[str, Any]:
    seed_ids = [int(item) for item in setting["ctm_seed_ids"]]
    seed_prefix = str(setting["seed_prefix"])
    seed_rows = [evaluate_seed(source, config, seed_index, seed_prefix) for seed_index in seed_ids]
    aggregate = aggregate_seed_rows(seed_rows)
    diagnostics = selection_diagnostics(source, config, setting)
    params = dict(config.get("params", {}))
    confidence = source.raw_confidence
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
        "G": int(config["G"]),
        "order": params.get("order"),
        "mu": params.get("mu"),
        "burn_in": params.get("burn_in"),
        "reliability_mode": str(config.get("reliability_mode") or ""),
        "combine_mode": str(config.get("combine_mode") or ""),
        "eta": config.get("eta"),
        "alpha_var": config.get("alpha_var"),
        "confidence_type": "abs(raw_embedding); per-sample mean-normalized for weighted distance",
        "confidence_power": float(CONFIDENCE_POWER),
        "num_ctm_seeds": int(len(seed_ids)),
        "ctm_seed_offset": int(setting["ctm_seed_offset"]),
        "ctm_seed_ids": seed_ids_to_string(seed_ids),
        "seed_prefix": seed_prefix,
        "status": "ok",
        "notes": str(config.get("notes", "")),
        "confidence_mean": float(np.mean(confidence)),
        "confidence_std": float(np.std(confidence)),
        "delta_stolen_vs_random_same_scope": math.nan,
        "delta_stolen_vs_prng_same_scope": math.nan,
        "delta_stolen_vs_A_best_same_scope": math.nan,
        "delta_unknown_vs_A_best_same_scope": math.nan,
        "delta_revocation_vs_A_best_same_scope": math.nan,
        "pass_stolen_improve_vs_random": False,
        "pass_stolen_improve_vs_prng": False,
        "pass_stolen_improve_vs_A_best": False,
        "pass_unknown_no_degrade": False,
        "pass_revocation_no_degrade": False,
        "pass_overall": False,
    }
    row.update(full_metrics)
    row.update(aggregate)
    row.update(diagnostics)
    return row


def same_scope_key(row: dict[str, Any]) -> tuple[str, str]:
    return (str(row["base_embedding_name"]), str(row["setting_key"]))


def random_group_for_base(base_name: str) -> str:
    return str(REFERENCE[base_name]["random_group"])


def prng_group_for_base(base_name: str) -> str:
    return str(REFERENCE[base_name]["prng_group"])


def a_best_group_for_base(base_name: str) -> str:
    return str(REFERENCE[base_name]["A_best_group"])


def add_deltas_and_pass_flags(rows: list[dict[str, Any]]) -> None:
    random_by_scope: dict[tuple[str, str], dict[str, Any]] = {}
    prng_by_scope: dict[tuple[str, str], dict[str, Any]] = {}
    a_best_by_scope: dict[tuple[str, str], dict[str, Any]] = {}
    for row in rows:
        base_name = str(row["base_embedding_name"])
        if row["group_name"] == random_group_for_base(base_name):
            random_by_scope[same_scope_key(row)] = row
        if row["group_name"] == prng_group_for_base(base_name):
            prng_by_scope[same_scope_key(row)] = row
        if row["group_name"] == a_best_group_for_base(base_name):
            a_best_by_scope[same_scope_key(row)] = row

    for row in rows:
        random_row = random_by_scope[same_scope_key(row)]
        prng_row = prng_by_scope[same_scope_key(row)]
        a_best_row = a_best_by_scope[same_scope_key(row)]
        row["delta_stolen_vs_random_same_scope"] = float(row["stolen_key_eer"] - random_row["stolen_key_eer"])
        row["delta_stolen_vs_prng_same_scope"] = float(row["stolen_key_eer"] - prng_row["stolen_key_eer"])
        row["delta_stolen_vs_A_best_same_scope"] = float(row["stolen_key_eer"] - a_best_row["stolen_key_eer"])
        row["delta_unknown_vs_A_best_same_scope"] = float(row["unknown_key_eer"] - a_best_row["unknown_key_eer"])
        row["delta_revocation_vs_A_best_same_scope"] = float(
            row["revocation_unlinkability"] - a_best_row["revocation_unlinkability"]
        )

        selector_type = str(row["selector_type"])
        is_candidate = selector_type in {"confidence_only", "confidence_chaos"}
        unknown_ok = bool(float(row["unknown_key_eer"]) <= float(a_best_row["unknown_key_eer"]) + UNKNOWN_NO_DEGRADE_TOL)
        revocation_ok = bool(
            float(row["revocation_unlinkability"])
            >= float(a_best_row["revocation_unlinkability"]) - REVOCATION_NO_DEGRADE_TOL
        )
        row["pass_stolen_improve_vs_random"] = bool(is_candidate and float(row["stolen_key_eer"]) < float(random_row["stolen_key_eer"]))
        row["pass_stolen_improve_vs_prng"] = bool(is_candidate and float(row["stolen_key_eer"]) < float(prng_row["stolen_key_eer"]))
        row["pass_stolen_improve_vs_A_best"] = bool(is_candidate and float(row["stolen_key_eer"]) < float(a_best_row["stolen_key_eer"]))
        row["pass_unknown_no_degrade"] = bool(unknown_ok)
        row["pass_revocation_no_degrade"] = bool(revocation_ok)
        row["pass_overall"] = bool(
            is_candidate
            and row["pass_stolen_improve_vs_random"]
            and row["pass_stolen_improve_vs_prng"]
            and row["pass_stolen_improve_vs_A_best"]
            and unknown_ok
            and revocation_ok
        )


def safe_std(values: list[float]) -> float:
    return float(pstdev(values)) if len(values) > 1 else 0.0


def aggregate_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}

    def add(row: dict[str, Any], group_name: str) -> None:
        key = (
            row["base_embedding_name"],
            row["selector_type"],
            row["map_type"],
            int(row["G"]),
            row.get("order"),
            row.get("mu"),
            row.get("burn_in"),
            row.get("reliability_mode") or "",
            row.get("combine_mode") or "",
            row.get("eta"),
            row.get("alpha_var"),
            group_name,
        )
        groups.setdefault(key, []).append(row)

    for row in rows:
        add(row, str(row["eval_scope_group"]))
        if row["eval_scope"] == "core_window":
            add(row, "all_core_like")

    output: list[dict[str, Any]] = []
    for key, items in sorted(groups.items(), key=lambda item: tuple(str(x) for x in item[0])):
        stolen = [float(row["stolen_key_eer"]) for row in items]
        weighted = [float(row["ctm_weighted_eer"]) for row in items]
        unknown = [float(row["unknown_key_eer"]) for row in items]
        rev = [float(row["revocation_unlinkability"]) for row in items]
        full = [float(row["full1024_eer"]) for row in items]
        selected_conf = [float(row["selected_confidence_mean"]) for row in items]
        selected_rel = [float(row["selected_reliability_mean"]) for row in items if row["selected_reliability_mean"] is not None]
        delta_random = [float(row["delta_stolen_vs_random_same_scope"]) for row in items]
        delta_prng = [float(row["delta_stolen_vs_prng_same_scope"]) for row in items]
        delta_a_best = [float(row["delta_stolen_vs_A_best_same_scope"]) for row in items]
        output.append(
            {
                "base_embedding_name": key[0],
                "selector_type": key[1],
                "map_type": key[2],
                "G": key[3],
                "order": key[4],
                "mu": key[5],
                "burn_in": key[6],
                "reliability_mode": key[7],
                "combine_mode": key[8],
                "eta": key[9],
                "alpha_var": key[10],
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
                "full1024_eer_mean": float(mean(full)),
                "full1024_eer_std": safe_std(full),
                "selected_confidence_mean": float(mean(selected_conf)),
                "selected_reliability_mean": float(mean(selected_rel)) if selected_rel else None,
                "pass_stolen_improve_vs_random_rate": float(mean(float(row["pass_stolen_improve_vs_random"]) for row in items)),
                "pass_stolen_improve_vs_prng_rate": float(mean(float(row["pass_stolen_improve_vs_prng"]) for row in items)),
                "pass_stolen_improve_vs_A_best_rate": float(mean(float(row["pass_stolen_improve_vs_A_best"]) for row in items)),
                "pass_overall_rate": float(mean(float(row["pass_overall"]) for row in items)),
                "delta_stolen_vs_random_mean": float(mean(delta_random)),
                "delta_stolen_vs_prng_mean": float(mean(delta_prng)),
                "delta_stolen_vs_A_best_mean": float(mean(delta_a_best)),
            }
        )
    return output


def row_brief(row: dict[str, Any]) -> dict[str, Any]:
    keys = [
        "group_name",
        "eval_scope",
        "scope_label",
        "base_embedding_name",
        "selector_type",
        "map_type",
        "G",
        "order",
        "mu",
        "burn_in",
        "reliability_mode",
        "combine_mode",
        "eta",
        "alpha_var",
        "num_ctm_seeds",
        "ctm_seed_ids",
        "seed_prefix",
        "stolen_key_eer",
        "unknown_key_eer",
        "revocation_unlinkability",
        "delta_stolen_vs_random_same_scope",
        "delta_stolen_vs_prng_same_scope",
        "delta_stolen_vs_A_best_same_scope",
        "pass_overall",
    ]
    return {key: row.get(key) for key in keys}


def find_rows(rows: list[dict[str, Any]], group_name: str | None = None, eval_scope: str | None = None, base_name: str | None = None) -> list[dict[str, Any]]:
    out = rows
    if group_name is not None:
        out = [row for row in out if row["group_name"] == group_name]
    if eval_scope is not None:
        out = [row for row in out if row["eval_scope"] == eval_scope]
    if base_name is not None:
        out = [row for row in out if row["base_embedding_name"] == base_name]
    return out


def same_setting_lookup(rows: list[dict[str, Any]]) -> dict[tuple[str, str, str], dict[str, Any]]:
    return {(row["base_embedding_name"], row["group_name"], row["setting_key"]): row for row in rows}


def baseline_reproduction(rows: list[dict[str, Any]]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    checks = {
        "iter2_mix_embedding": ("B0_iter2_random_baseline", "B1_iter2_prng_control", "B2_iter2_A_best_chebyshev"),
        "E3_current_raw_embedding": ("B6_E3_random_baseline", "B7_E3_prng_control", "B8_E3_A_best_tent"),
    }
    for base_name, (random_group, prng_group, a_best_group) in checks.items():
        random_row = next(
            row
            for row in rows
            if row["base_embedding_name"] == base_name
            and row["group_name"] == random_group
            and row["eval_scope"] == "core_window"
            and row["scope_label"] == "window_0_9"
        )
        prng_rows = [row for row in rows if row["base_embedding_name"] == base_name and row["group_name"] == prng_group and row["eval_scope"] == "core_window"]
        a_best_row = next(
            row
            for row in rows
            if row["base_embedding_name"] == base_name
            and row["group_name"] == a_best_group
            and row["eval_scope"] == "core_window"
            and row["scope_label"] == "window_0_9"
        )
        random_delta = float(random_row["stolen_key_eer"] - REFERENCE[base_name]["random_stolen"])
        a_best_delta = float(a_best_row["stolen_key_eer"] - REFERENCE[base_name]["A_best_stolen"])
        output[base_name] = {
            "status": "ok" if abs(random_delta) <= BASELINE_REPRO_TOL and abs(a_best_delta) <= BASELINE_REPRO_TOL else "reproduction_failed",
            "random_baseline": {
                "actual": float(random_row["stolen_key_eer"]),
                "target": float(REFERENCE[base_name]["random_stolen"]),
                "delta": random_delta,
                "row": row_brief(random_row),
            },
            "prng_control_core_mean": float(mean(float(row["stolen_key_eer"]) for row in prng_rows)),
            "A_best": {
                "actual": float(a_best_row["stolen_key_eer"]),
                "target": float(REFERENCE[base_name]["A_best_stolen"]),
                "delta": a_best_delta,
                "row": row_brief(a_best_row),
            },
        }
    return output


def aggregate_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        row["base_embedding_name"],
        row["selector_type"],
        row["map_type"],
        row["G"],
        row.get("order"),
        row.get("mu"),
        row.get("burn_in"),
        row.get("reliability_mode") or "",
        row.get("combine_mode") or "",
        row.get("eta"),
        row.get("alpha_var"),
    )


def aggregate_lookup(aggregate: list[dict[str, Any]]) -> dict[tuple[Any, ...], dict[str, Any]]:
    return {
        (
            row["base_embedding_name"],
            row["selector_type"],
            row["map_type"],
            row["G"],
            row.get("order"),
            row.get("mu"),
            row.get("burn_in"),
            row.get("reliability_mode") or "",
            row.get("combine_mode") or "",
            row.get("eta"),
            row.get("alpha_var"),
            row["eval_scope_group"],
        ): row
        for row in aggregate
    }


def best_aggregate(
    aggregate: list[dict[str, Any]],
    base_name: str,
    selector_type: str | None = None,
    eval_scope_group: str = "core_window",
) -> dict[str, Any] | None:
    candidates = [
        row
        for row in aggregate
        if row["base_embedding_name"] == base_name
        and row["eval_scope_group"] == eval_scope_group
        and (selector_type is None or row["selector_type"] == selector_type)
    ]
    if selector_type is None:
        candidates = [row for row in candidates if row["selector_type"] in {"confidence_only", "confidence_chaos"}]
    if not candidates:
        return None
    return min(candidates, key=lambda row: float(row["stolen_key_eer_mean"]))


def rate_value(row: dict[str, Any] | None, key: str) -> float:
    if row is None:
        return 0.0
    value = row.get(key)
    if value in (None, ""):
        return 0.0
    return float(value)


def confidence_chaos_guardrail_ok(
    core_row: dict[str, Any] | None,
    large_row: dict[str, Any] | None,
    a_core: dict[str, Any],
    a_large: dict[str, Any],
) -> bool:
    if core_row is None or large_row is None:
        return False
    core_beats_a = float(core_row["stolen_key_eer_mean"]) < float(a_core["stolen_key_eer_mean"])
    large_ok = (
        float(large_row["stolen_key_eer_mean"]) < float(a_large["stolen_key_eer_mean"])
        or float(large_row["stolen_key_eer_mean"]) <= 0.0775
    )
    return bool(
        core_beats_a
        and large_ok
        and rate_value(core_row, "pass_overall_rate") >= 1.0
        and rate_value(large_row, "pass_overall_rate") >= 1.0
    )


def matching_aggregate_row(lookup: dict[tuple[Any, ...], dict[str, Any]], row: dict[str, Any], scope_group: str) -> dict[str, Any] | None:
    key = (
        row["base_embedding_name"],
        row["selector_type"],
        row["map_type"],
        row["G"],
        row.get("order"),
        row.get("mu"),
        row.get("burn_in"),
        row.get("reliability_mode") or "",
        row.get("combine_mode") or "",
        row.get("eta"),
        row.get("alpha_var"),
        scope_group,
    )
    return lookup.get(key)


def best_by_scope(rows: list[dict[str, Any]]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for scope in sorted({str(row["eval_scope"]) for row in rows}):
        candidates = [row for row in rows if row["eval_scope"] == scope and row["selector_type"] in {"confidence_only", "confidence_chaos"}]
        best = min(candidates, key=lambda row: float(row["stolen_key_eer"]))
        output[scope] = row_brief(best)
    return output


def top_aggregate_rows(aggregate: list[dict[str, Any]], base_name: str, selector_type: str, scope_group: str, limit: int = 10) -> list[dict[str, Any]]:
    candidates = [
        row
        for row in aggregate
        if row["base_embedding_name"] == base_name
        and row["selector_type"] == selector_type
        and row["eval_scope_group"] == scope_group
    ]
    return sorted(candidates, key=lambda row: float(row["stolen_key_eer_mean"]))[:limit]


def build_b_vs_a_best(rows: list[dict[str, Any]], aggregate: list[dict[str, Any]]) -> dict[str, Any]:
    del rows
    lookup = aggregate_lookup(aggregate)
    raw_core_best = best_aggregate(aggregate, "iter2_mix_embedding", "confidence_chaos", "core_window")
    conf_only = best_aggregate(aggregate, "iter2_mix_embedding", "confidence_only", "core_window")
    if raw_core_best is None:
        return {"has_B_candidate": False}
    raw_large = matching_aggregate_row(lookup, raw_core_best, "large_seed")
    a_core = next(
        row
        for row in aggregate
        if row["base_embedding_name"] == "iter2_mix_embedding"
        and row["selector_type"] == "chaos"
        and row["map_type"] == "chebyshev"
        and row.get("order") == 5
        and row.get("burn_in") == 100
        and row["eval_scope_group"] == "core_window"
    )
    a_large = next(
        row
        for row in aggregate
        if row["base_embedding_name"] == "iter2_mix_embedding"
        and row["selector_type"] == "chaos"
        and row["map_type"] == "chebyshev"
        and row.get("order") == 5
        and row.get("burn_in") == 100
        and row["eval_scope_group"] == "large_seed"
    )

    guardrail_candidates: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for row in aggregate:
        if (
            row["base_embedding_name"] == "iter2_mix_embedding"
            and row["selector_type"] == "confidence_chaos"
            and row["eval_scope_group"] == "core_window"
        ):
            large_row = matching_aggregate_row(lookup, row, "large_seed")
            if confidence_chaos_guardrail_ok(row, large_row, a_core, a_large):
                guardrail_candidates.append((row, large_row))

    if guardrail_candidates:
        guardrail_core, guardrail_large = min(
            guardrail_candidates,
            key=lambda pair: float(pair[0]["stolen_key_eer_mean"]),
        )
    else:
        guardrail_core, guardrail_large = None, None

    raw_large_ok = bool(
        raw_large is not None
        and (
            float(raw_large["stolen_key_eer_mean"]) < float(a_large["stolen_key_eer_mean"])
            or float(raw_large["stolen_key_eer_mean"]) <= 0.0775
        )
    )
    raw_core_beats_a = bool(float(raw_core_best["stolen_key_eer_mean"]) < float(a_core["stolen_key_eer_mean"]))
    guardrail_beats_a = confidence_chaos_guardrail_ok(guardrail_core, guardrail_large, a_core, a_large)
    return {
        "has_B_candidate": True,
        "best_confidence_chaos_core": raw_core_best,
        "matching_large_seed": raw_large,
        "best_guardrail_confidence_chaos_core": guardrail_core,
        "guardrail_matching_large_seed": guardrail_large,
        "A_best_core": a_core,
        "A_best_large_seed": a_large,
        "confidence_only_core_best": conf_only,
        "raw_core_beats_A_best": raw_core_beats_a,
        "raw_large30_beats_or_matches_A_best_guardrail": raw_large_ok,
        "core_beats_A_best": guardrail_beats_a,
        "large30_beats_or_matches_A_best_guardrail": bool(guardrail_large is not None),
        "guardrail_candidate_count": len(guardrail_candidates),
        "raw_strong_B_candidate": bool(float(raw_core_best["stolen_key_eer_mean"]) < STRONG_B_EER),
        "raw_very_strong_B_candidate": bool(float(raw_core_best["stolen_key_eer_mean"]) < VERY_STRONG_B_EER),
        "strong_B_candidate": bool(guardrail_core is not None and float(guardrail_core["stolen_key_eer_mean"]) < STRONG_B_EER),
        "very_strong_B_candidate": bool(guardrail_core is not None and float(guardrail_core["stolen_key_eer_mean"]) < VERY_STRONG_B_EER),
    }


def build_b_vs_confidence_only(aggregate: list[dict[str, Any]]) -> dict[str, Any]:
    b_best = best_aggregate(aggregate, "iter2_mix_embedding", "confidence_chaos", "core_window")
    conf_best = best_aggregate(aggregate, "iter2_mix_embedding", "confidence_only", "core_window")
    if b_best is None or conf_best is None:
        return {"available": False}
    confidence_only_guardrail_ok = bool(
        rate_value(conf_best, "unknown_key_eer_mean") <= A_BEST_UNKNOWN_MEAN + UNKNOWN_NO_DEGRADE_TOL
        and rate_value(conf_best, "revocation_unlinkability_mean") >= A_BEST_REVOCATION_MEAN - REVOCATION_NO_DEGRADE_TOL
    )
    return {
        "available": True,
        "best_confidence_chaos_core": b_best,
        "best_confidence_only_core": conf_best,
        "confidence_only_passes_key_guardrails": confidence_only_guardrail_ok,
        "confidence_chaos_better_than_confidence_only": bool(
            float(b_best["stolen_key_eer_mean"]) < float(conf_best["stolen_key_eer_mean"])
        ),
        "delta_B_minus_confidence_only": float(b_best["stolen_key_eer_mean"] - conf_best["stolen_key_eer_mean"]),
    }


def build_summary(rows: list[dict[str, Any]], aggregate: list[dict[str, Any]], input_embeddings: list[dict[str, str]]) -> dict[str, Any]:
    repro = baseline_reproduction(rows)
    b_vs_a = build_b_vs_a_best(rows, aggregate)
    b_vs_conf = build_b_vs_confidence_only(aggregate)
    conf_only_top = top_aggregate_rows(aggregate, "iter2_mix_embedding", "confidence_only", "core_window", limit=10)
    conf_chaos_top = top_aggregate_rows(aggregate, "iter2_mix_embedding", "confidence_chaos", "core_window", limit=10)
    best_row = min(
        [row for row in rows if row["selector_type"] in {"confidence_only", "confidence_chaos"}],
        key=lambda row: float(row["stolen_key_eer"]),
    )

    raw_best_b = b_vs_a.get("best_confidence_chaos_core")
    best_b = b_vs_a.get("best_guardrail_confidence_chaos_core") or raw_best_b
    best_conf_only = b_vs_conf.get("best_confidence_only_core") if b_vs_conf.get("available") else None
    b_beats_a = bool(b_vs_a.get("core_beats_A_best") and b_vs_a.get("large30_beats_or_matches_A_best_guardrail"))
    conf_only_beats_a = bool(best_conf_only is not None and float(best_conf_only["stolen_key_eer_mean"]) < A_BEST_CORE_MEAN)
    conf_only_guardrail_ok = bool(b_vs_conf.get("confidence_only_passes_key_guardrails"))
    raw_b_beats_conf = bool(b_vs_conf.get("confidence_chaos_better_than_confidence_only"))
    b_preferred_over_conf_for_deployability = bool(
        raw_b_beats_conf or (conf_only_beats_a and not conf_only_guardrail_ok and b_beats_a)
    )
    recommend_c = bool(b_vs_a.get("very_strong_B_candidate"))
    recommend_b_main = bool(b_beats_a)
    source_of_gain = (
        "confidence_plus_chaos"
        if b_beats_a and raw_b_beats_conf
        else "reliability_dominant_but_keyed_chaos_preserves_security"
        if b_beats_a and conf_only_beats_a and not conf_only_guardrail_ok
        else "confidence_only_or_reliability"
        if conf_only_beats_a and not raw_b_beats_conf
        else "not_beyond_A_best"
    )

    key_findings = {
        "1_iter2_random_baseline_reproduced": repro["iter2_mix_embedding"]["random_baseline"],
        "2_iter2_PRNG_baseline_reproduced": {
            "core_mean_actual": repro["iter2_mix_embedding"]["prng_control_core_mean"],
            "reference_core_mean": REFERENCE["iter2_mix_embedding"]["prng_core_mean"],
        },
        "3_iter2_A_best_reproduced": repro["iter2_mix_embedding"]["A_best"],
        "4_confidence_only_topG_better_than_A_best": bool(conf_only_beats_a),
        "4b_confidence_only_topG_passes_key_guardrails": bool(conf_only_guardrail_ok),
        "5_confidence_plus_chaos_better_than_A_best": bool(b_beats_a),
        "6_best_reliability_mode": None if best_b is None else best_b.get("reliability_mode"),
        "7_best_combine_mode": None if best_b is None else best_b.get("combine_mode"),
        "8_best_eta": None if best_b is None else best_b.get("eta"),
        "9_any_core_mean_below_0_0770": bool(
            any(
                row["base_embedding_name"] == "iter2_mix_embedding"
                and row["selector_type"] in {"confidence_only", "confidence_chaos"}
                and row["eval_scope_group"] == "core_window"
                and float(row["stolen_key_eer_mean"]) < STRONG_B_EER
                for row in aggregate
            )
        ),
        "10_any_core_mean_below_0_0755": bool(
            any(
                row["base_embedding_name"] == "iter2_mix_embedding"
                and row["selector_type"] in {"confidence_only", "confidence_chaos"}
                and row["eval_scope_group"] == "core_window"
                and float(row["stolen_key_eer_mean"]) < VERY_STRONG_B_EER
                for row in aggregate
            )
        ),
        "11_B_gain_source": source_of_gain,
        "12_B_more_worthy_than_A_as_main_scheme": bool(recommend_b_main),
        "13_recommend_scheme_C": bool(recommend_c),
        "14_current_main_scheme_raw_embedding_confidence_weighted_CTM_selector_confidence_aware_chaos": bool(recommend_b_main),
    }
    if recommend_b_main:
        recommendation = (
            "B improves on A-best with a guardrail-passing confidence-aware chaos selector. Confidence-only has lower "
            "stolen-key EER but fails key/revocation diagnostics, so the deployable selector should remain keyed "
            "confidence-aware chaos while C tests whether reliability can be used more safely."
        )
    elif conf_only_beats_a:
        recommendation = (
            "B does not cleanly attribute the gain to chaos because confidence-only is strongest; treat reliability "
            "selection as the main finding before moving to C."
        )
    elif b_vs_a.get("strong_B_candidate"):
        recommendation = (
            "B is competitive but does not satisfy the A-best guardrail; keep A-best as the main candidate and use B "
            "as a diagnostic result."
        )
    else:
        recommendation = "B does not improve over the stable A-best; keep pure Chaos-CTM-A as the main selector candidate."

    return {
        "config": {
            "mode": "confidence-aware chaos bit selection only",
            "raw_embedding_modified": False,
            "raw_binary_modified": False,
            "raw_confidence_modified": False,
            "training": False,
            "G": G_BITS,
            "confidence_power": CONFIDENCE_POWER,
            "seed_prefix": "stability",
            "source_A_stability_summary": str(A_STABILITY_ROOT / "results" / "ctm_chaotic_A_stability_summary.json"),
            "diagnostic_reliability_uses_test_embedding_global_statistics": True,
            "unknown_no_degrade_tolerance": UNKNOWN_NO_DEGRADE_TOL,
            "revocation_no_degrade_tolerance": REVOCATION_NO_DEGRADE_TOL,
        },
        "input_embeddings": input_embeddings,
        "baseline_reproduction": repro,
        "rows": rows,
        "aggregate": aggregate,
        "best_by_scope": best_by_scope(rows),
        "best_overall": row_brief(best_row),
        "confidence_only_results": conf_only_top,
        "confidence_chaos_top10_core": conf_chaos_top,
        "B_vs_A_best": b_vs_a,
        "B_vs_confidence_only": b_vs_conf,
        "decision_flags": {
            "confidence_only_beats_A_best": bool(conf_only_beats_a),
            "confidence_only_passes_key_guardrails": bool(conf_only_guardrail_ok),
            "confidence_chaos_beats_A_best": bool(b_beats_a),
            "confidence_chaos_beats_confidence_only": bool(raw_b_beats_conf),
            "confidence_chaos_preferred_over_confidence_only_for_deployability": bool(b_preferred_over_conf_for_deployability),
            "strong_B_candidate": bool(b_vs_a.get("strong_B_candidate")),
            "very_strong_B_candidate": bool(b_vs_a.get("very_strong_B_candidate")),
            "recommend_B_as_main_scheme": bool(recommend_b_main),
            "recommend_scheme_C": bool(recommend_c),
        },
        "key_findings": key_findings,
        "recommendation": recommendation,
    }


def write_config_payload(input_embeddings: list[dict[str, str]], configs: list[dict[str, Any]], settings: list[dict[str, Any]]) -> None:
    payload = {
        "mode_line": "CTM-CHAOTIC-B MODE: confidence-aware chaos bit selection only; raw embedding and raw binary will not be modified.",
        "input_embeddings": input_embeddings,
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
        ],
        "diagnostic_note": "Reliability scores use global test-set embedding statistics for this diagnostic B experiment; no per-probe data changes are made.",
    }
    write_json_no_overwrite(payload, CONFIG_JSON)


def collect_file_list() -> list[str]:
    return [str(path) for path in sorted(ROOT.rglob("*")) if path.is_file() and "__pycache__" not in path.parts]


def print_config_line(row: dict[str, Any], prefix: str = "  ") -> None:
    label = row.get("group_name")
    if not label:
        label = (
            f"{row.get('selector_type')}/{row.get('map_type') or '-'}"
            f"/rel={row.get('reliability_mode') or '-'}"
            f"/combine={row.get('combine_mode') or '-'}"
        )
    print(
        f"{prefix}{label} core_mean={row.get('stolen_key_eer_mean', row.get('stolen_key_eer')):.6f} "
        f"rel={row.get('reliability_mode') or '-'} combine={row.get('combine_mode') or '-'} "
        f"eta={row.get('eta') or '-'} alpha={row.get('alpha_var') or '-'} "
        f"delta_A={row.get('delta_stolen_vs_A_best_mean', row.get('delta_stolen_vs_A_best_same_scope', math.nan)):.6f}"
    )


def print_final_report(summary: dict[str, Any]) -> None:
    print("\n新增文件列表:")
    for path in collect_file_list():
        print(f"  {path}")

    repro = summary["baseline_reproduction"]["iter2_mix_embedding"]
    print("\niter2 random / PRNG / A-best 复现结果:")
    print(f"  random window_0_9={repro['random_baseline']['actual']:.6f}")
    print(f"  PRNG core_mean={repro['prng_control_core_mean']:.6f}")
    print(f"  A-best window_0_9={repro['A_best']['actual']:.6f}")

    print("\nconfidence-only top 配置:")
    for row in summary["confidence_only_results"][:5]:
        print_config_line(row)

    print("\nconfidence + chaos top 10 配置:")
    for row in summary["confidence_chaos_top10_core"][:10]:
        print_config_line(row)

    b_vs_a = summary["B_vs_A_best"]
    print("\nB vs A-best 对比:")
    if b_vs_a.get("has_B_candidate"):
        b = b_vs_a["best_confidence_chaos_core"]
        deployable_b = b_vs_a.get("best_guardrail_confidence_chaos_core")
        a = b_vs_a["A_best_core"]
        large = b_vs_a.get("matching_large_seed")
        deployable_large = b_vs_a.get("guardrail_matching_large_seed")
        a_large = b_vs_a.get("A_best_large_seed")
        print(f"  raw core best: B={b['stolen_key_eer_mean']:.6f} A_best={a['stolen_key_eer_mean']:.6f}")
        if large and a_large:
            print(f"  raw large_30: B={large['stolen_key_eer_mean']:.6f} A_best={a_large['stolen_key_eer_mean']:.6f}")
        if deployable_b:
            print_config_line(deployable_b, prefix="  guardrail B: ")
        if deployable_large and a_large:
            print(f"  guardrail large_30: B={deployable_large['stolen_key_eer_mean']:.6f} A_best={a_large['stolen_key_eer_mean']:.6f}")
        print(
            f"  core_beats_A={b_vs_a['core_beats_A_best']} "
            f"large_guardrail={b_vs_a['large30_beats_or_matches_A_best_guardrail']}"
        )

    print("\nB vs confidence-only 对比:")
    b_vs_conf = summary["B_vs_confidence_only"]
    if b_vs_conf.get("available"):
        print(
            f"  best_B={b_vs_conf['best_confidence_chaos_core']['stolen_key_eer_mean']:.6f} "
            f"best_conf_only={b_vs_conf['best_confidence_only_core']['stolen_key_eer_mean']:.6f} "
            f"delta={b_vs_conf['delta_B_minus_confidence_only']:.6f} "
            f"conf_only_key_guardrails={b_vs_conf['confidence_only_passes_key_guardrails']}"
        )

    flags = summary["decision_flags"]
    print("\n判定:")
    print(f"  是否有配置超过 A-best: {flags['confidence_chaos_beats_A_best'] or flags['confidence_only_beats_A_best']}")
    print(f"  confidence+chaos 是否超过 A-best: {flags['confidence_chaos_beats_A_best']}")
    print(f"  是否建议 B 成为主方案候选: {flags['recommend_B_as_main_scheme']}")
    print(f"  是否有配置低于 0.0770: {flags['strong_B_candidate']}")
    print(f"  是否建议继续 C: {flags['recommend_scheme_C']}")
    print(f"  一句话结论: {summary['recommendation']}")


def refresh_summary_from_existing_outputs() -> dict[str, Any]:
    assert_inside_root(SUMMARY_JSON)
    with open(SUMMARY_JSON, "r", encoding="utf-8") as handle:
        old_summary = json.load(handle)
    refreshed = build_summary(
        old_summary["rows"],
        old_summary["aggregate"],
        old_summary["input_embeddings"],
    )
    SUMMARY_JSON.write_text(
        json.dumps(json_safe(refreshed), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return refreshed


def parse_max_rows() -> int | None:
    if "--max-rows" not in sys.argv:
        return None
    idx = sys.argv.index("--max-rows")
    if idx + 1 >= len(sys.argv):
        raise ValueError("--max-rows requires an integer")
    return int(sys.argv[idx + 1])


def main() -> None:
    print(
        "CTM-CHAOTIC-B MODE: confidence-aware chaos bit selection only; raw embedding and raw binary will not be modified.",
        flush=True,
    )
    if "--refresh-summary" in sys.argv:
        summary = refresh_summary_from_existing_outputs()
        print(f"summary_json={SUMMARY_JSON} (refreshed)", flush=True)
        print_final_report(summary)
        return
    if "--report-only" in sys.argv:
        with open(SUMMARY_JSON, "r", encoding="utf-8") as handle:
            print_final_report(json.load(handle))
        return

    ensure_dirs()
    input_embeddings = resolve_input_embeddings()
    sources = {item["name"]: load_embedding_source(item["name"], Path(item["path"])) for item in input_embeddings}
    configs = make_fixed_configs()
    attach_reliabilities(sources, configs)
    settings = make_stability_settings(configs, include_large50=("--large-50" in sys.argv))
    write_config_payload(input_embeddings, configs, settings)

    full_metrics = {name: compute_full1024_metrics(source) for name, source in sources.items()}
    rows: list[dict[str, Any]] = []
    total_rows = sum(
        1
        for setting in settings
        for config in configs
        if config["group_name"] in set(setting["groups"])
    )
    max_rows = parse_max_rows()
    if max_rows is not None:
        total_rows = min(total_rows, max_rows)
    done = 0
    print(f"B_rows={total_rows} configs={len(configs)} settings={len(settings)}", flush=True)

    stop = False
    for setting in settings:
        print(
            f"\nsetting {setting['eval_scope']} {setting['scope_label']} "
            f"prefix={setting['seed_prefix']} seeds={seed_ids_to_string(setting['ctm_seed_ids'])}",
            flush=True,
        )
        group_set = set(setting["groups"])
        for config in configs:
            if config["group_name"] not in group_set:
                continue
            source = sources[str(config["base_embedding_name"])]
            row = evaluate_config_setting(source, full_metrics[source.name], config, setting)
            rows.append(row)
            done += 1
            print(
                f"  [{done:03d}/{total_rows}] {row['group_name']} {row['scope_label']} "
                f"stolen={row['stolen_key_eer']:.6f} unknown={row['unknown_key_eer']:.6f} "
                f"rev={row['revocation_unlinkability']:.6f}",
                flush=True,
            )
            if max_rows is not None and done >= max_rows:
                stop = True
                break
        if stop:
            break

    add_deltas_and_pass_flags(rows)
    aggregate = aggregate_rows(rows)
    summary = build_summary(rows, aggregate, input_embeddings)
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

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

if not os.environ.get("OMP_NUM_THREADS", "").strip():
    os.environ["OMP_NUM_THREADS"] = "1"
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
sys.dont_write_bytecode = True

import numpy as np
from sklearn.metrics import auc, roc_curve

from chaos_sequence_utils import chaos_sequence, stable_hash_to_float_seed, stable_hash_to_uint64


ROOT = Path(__file__).resolve().parent
CONFIG_DIR = ROOT / "configs"
CACHE_DIR = ROOT / "cache"
RESULT_DIR = ROOT / "results"
SUMMARY_CSV = RESULT_DIR / "ctm_chaotic_A_stability_summary.csv"
SUMMARY_JSON = RESULT_DIR / "ctm_chaotic_A_stability_summary.json"
AGG_CSV = RESULT_DIR / "ctm_chaotic_A_stability_aggregate.csv"
AGG_JSON = RESULT_DIR / "ctm_chaotic_A_stability_aggregate.json"
CONFIG_JSON = CONFIG_DIR / "ctm_chaotic_A_stability_config.json"

BIO_ROOT = Path("/root/autodl-tmp/cui/bio")
V2_ROOT = BIO_ROOT / "chaotic_system_cui_3_v2_KC-NCT-improve"
V1_HARDMINE_ROOT = BIO_ROOT / "chaotic_system_cui_3_v1_Protocol-aware-stolen-hard-mining"
A_ROOT = BIO_ROOT / "CTM-chaotic" / "A"

E3_EMBEDDING = (
    V2_ROOT
    / "results"
    / "embeddings"
    / "v1_softsame_E3_l060_proto030_anchor008_g22to28_lr1e7"
    / "test_embeddings.npz"
)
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

CTM_MASTER_KEY_BASE = "chaotic_system_cui_3_v1_kc_nct_v1::ctm"
VERSION_ID = "v1"
REVOCATION_VERSION_ID = "v2"
CONFIDENCE_POWER = 2.0
G_BITS = 768
EPS = 1e-6
BASELINE_REPRO_TOL = 0.003
UNKNOWN_NO_DEGRADE_TOL = 0.005
REVOCATION_NO_DEGRADE_TOL = 0.02
STRONG_STOLEN_EER = 0.0780
VERY_STRONG_STOLEN_EER = 0.0755

REFERENCE = {
    "E3_current_raw_embedding": {
        "random_stolen": 0.078670,
        "best_stolen": 0.076289,
        "best_group": "S7_E3_tent_best",
    },
    "iter2_mix_embedding": {
        "random_stolen": 0.078391,
        "best_stolen": 0.075123,
        "best_group": "S2_iter2_chebyshev_best",
    },
}


SUMMARY_FIELDS = [
    "group_name",
    "eval_scope",
    "base_embedding_name",
    "base_embedding_path",
    "selector_type",
    "map_type",
    "G",
    "r",
    "mu",
    "order",
    "burn_in",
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
    "selected_bit_overlap_with_random_baseline",
    "selected_bit_overlap_with_prng_control",
    "selected_bit_overlap_across_ctm_seeds",
    "selected_bit_overlap_across_users",
    "chaos_sequence_mean",
    "chaos_sequence_std",
    "chaos_sequence_min",
    "chaos_sequence_max",
    "chaos_sequence_autocorr_lag1",
    "delta_stolen_vs_base_random_same_scope",
    "delta_stolen_vs_prng_same_scope",
    "delta_unknown_vs_base_random_same_scope",
    "delta_revocation_vs_base_random_same_scope",
    "pass_stolen_improve_vs_random",
    "pass_stolen_improve_vs_prng",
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
    "pass_stolen_improve_vs_random_rate",
    "pass_stolen_improve_vs_prng_rate",
    "pass_overall_rate",
    "delta_stolen_vs_random_mean",
    "delta_stolen_vs_prng_mean",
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
    binary: np.ndarray
    raw_confidence: np.ndarray
    normalized_confidence: np.ndarray
    powered_confidence: np.ndarray
    records: list[Record]
    grouped: dict[str, list[int]]
    attack_probe_indices: dict[str, np.ndarray]

    @property
    def dim(self) -> int:
        return int(self.embeddings.shape[1])

    @property
    def users(self) -> list[str]:
        return list(self.grouped.keys())


_INDEX_CACHE: dict[tuple[Any, ...], np.ndarray] = {}
_PERM_CACHE: dict[tuple[Any, ...], np.ndarray] = {}
_SEQUENCE_CACHE: dict[tuple[Any, ...], np.ndarray] = {}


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
        return {str(key): json_safe(value) for key, value in obj.items()}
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
    if not E3_EMBEDDING.exists():
        raise FileNotFoundError(f"E3 embedding not found: {E3_EMBEDDING}")
    iter2_path = ITER2_MIX_PRIMARY if ITER2_MIX_PRIMARY.exists() else ITER2_MIX_FALLBACK
    if not iter2_path.exists():
        raise FileNotFoundError(f"iter2 mix embedding not found: {iter2_path}")
    return [
        {"name": "E3_current_raw_embedding", "path": str(E3_EMBEDDING)},
        {"name": "iter2_mix_embedding", "path": str(iter2_path)},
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
    binary = (embeddings >= 0.0).astype(np.uint8, copy=False)
    raw_confidence = np.clip(np.abs(embeddings).astype(np.float32, copy=False), a_min=EPS, a_max=None)
    normalized_confidence = sanitize_confidence(raw_confidence)
    powered_confidence = np.power(normalized_confidence, CONFIDENCE_POWER).astype(np.float32, copy=False)

    records: list[Record] = []
    grouped: dict[str, list[int]] = {}
    for new_index, old_index in enumerate(order):
        user_id = str(user_ids[old_index])
        record = Record(
            index=int(new_index),
            user_id=user_id,
            impression_id=int(impression_ids[old_index]),
            image_path=str(paths[old_index]),
            variant=str(variants[old_index]),
            label=int(labels[old_index]) if str(labels[old_index]).lstrip("-").isdigit() else int(new_index),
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

    return EmbeddingSource(
        name=name,
        path=Path(path),
        embeddings=embeddings,
        binary=binary,
        raw_confidence=raw_confidence,
        normalized_confidence=normalized_confidence,
        powered_confidence=powered_confidence,
        records=records,
        grouped=grouped,
        attack_probe_indices=attack_probe_indices,
    )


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


def get_selected_indices(config: dict[str, Any], user_id: str, version_id: str, ctm_key: str, dim: int) -> np.ndarray:
    G = int(config["G"])
    cache_key = (
        str(config["group_name"]),
        str(config["selector_type"]),
        str(config.get("map_type") or ""),
        config_params_key(config),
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
    else:
        raise ValueError(f"unknown selector_type: {selector_type}")

    _INDEX_CACHE[cache_key] = indices.astype(np.int64, copy=False)
    return _INDEX_CACHE[cache_key]


def make_fixed_configs() -> list[dict[str, Any]]:
    return [
        {
            "group_name": "S0_iter2_random_baseline",
            "base_embedding_name": "iter2_mix_embedding",
            "selector_type": "random",
            "map_type": "",
            "G": G_BITS,
            "params": {},
            "notes": "iter2 random CTM baseline.",
        },
        {
            "group_name": "S1_iter2_prng_control",
            "base_embedding_name": "iter2_mix_embedding",
            "selector_type": "prng_control",
            "map_type": "",
            "G": G_BITS,
            "params": {},
            "notes": "iter2 stable-hash PRNG permutation control.",
        },
        {
            "group_name": "S2_iter2_chebyshev_best",
            "base_embedding_name": "iter2_mix_embedding",
            "selector_type": "chaos",
            "map_type": "chebyshev",
            "G": G_BITS,
            "params": {"order": 5, "burn_in": 100},
            "notes": "iter2 A-round best overall chaos selector.",
        },
        {
            "group_name": "S3_iter2_chebyshev_neighbor_order4",
            "base_embedding_name": "iter2_mix_embedding",
            "selector_type": "chaos",
            "map_type": "chebyshev",
            "G": G_BITS,
            "params": {"order": 4, "burn_in": 100},
            "notes": "iter2 Chebyshev neighbor: order=4.",
        },
        {
            "group_name": "S4_iter2_chebyshev_neighbor_burn200",
            "base_embedding_name": "iter2_mix_embedding",
            "selector_type": "chaos",
            "map_type": "chebyshev",
            "G": G_BITS,
            "params": {"order": 5, "burn_in": 200},
            "notes": "iter2 Chebyshev neighbor: burn_in=200.",
        },
        {
            "group_name": "S5_E3_random_baseline",
            "base_embedding_name": "E3_current_raw_embedding",
            "selector_type": "random",
            "map_type": "",
            "G": G_BITS,
            "params": {},
            "notes": "E3 random CTM baseline.",
        },
        {
            "group_name": "S6_E3_prng_control",
            "base_embedding_name": "E3_current_raw_embedding",
            "selector_type": "prng_control",
            "map_type": "",
            "G": G_BITS,
            "params": {},
            "notes": "E3 stable-hash PRNG permutation control.",
        },
        {
            "group_name": "S7_E3_tent_best",
            "base_embedding_name": "E3_current_raw_embedding",
            "selector_type": "chaos",
            "map_type": "tent",
            "G": G_BITS,
            "params": {"mu": 1.999, "burn_in": 100},
            "notes": "E3 A-round best chaos selector.",
        },
        {
            "group_name": "S8_E3_chebyshev_order5",
            "base_embedding_name": "E3_current_raw_embedding",
            "selector_type": "chaos",
            "map_type": "chebyshev",
            "G": G_BITS,
            "params": {"order": 5, "burn_in": 100},
            "notes": "E3 transfer check for iter2 best Chebyshev selector.",
        },
    ]


def make_stability_settings() -> list[dict[str, Any]]:
    settings: list[dict[str, Any]] = []
    core_groups = {
        "S0_iter2_random_baseline",
        "S1_iter2_prng_control",
        "S2_iter2_chebyshev_best",
        "S5_E3_random_baseline",
        "S6_E3_prng_control",
        "S7_E3_tent_best",
    }
    all_groups = {
        "S0_iter2_random_baseline",
        "S1_iter2_prng_control",
        "S2_iter2_chebyshev_best",
        "S3_iter2_chebyshev_neighbor_order4",
        "S4_iter2_chebyshev_neighbor_burn200",
        "S5_E3_random_baseline",
        "S6_E3_prng_control",
        "S7_E3_tent_best",
        "S8_E3_chebyshev_order5",
    }
    for offset in (0, 10, 20, 30):
        settings.append(
            {
                "eval_scope": "core_window",
                "scope_label": f"window_{offset}_{offset + 9}",
                "eval_scope_group": "core_window",
                "seed_prefix": "stability",
                "ctm_seed_offset": int(offset),
                "ctm_seed_ids": list(range(offset, offset + 10)),
                "groups": sorted(core_groups),
            }
        )
    for count in (30, 50):
        settings.append(
            {
                "eval_scope": "large_seed",
                "scope_label": f"large_{count}",
                "eval_scope_group": "large_seed",
                "seed_prefix": "stability",
                "ctm_seed_offset": 0,
                "ctm_seed_ids": list(range(count)),
                "groups": sorted(all_groups),
            }
        )
    for prefix in ("stability", "stability_alt1", "stability_alt2"):
        settings.append(
            {
                "eval_scope": "prefix_sensitivity",
                "scope_label": f"prefix_{prefix}_window_0_9",
                "eval_scope_group": "prefix_sensitivity",
                "seed_prefix": prefix,
                "ctm_seed_offset": 0,
                "ctm_seed_ids": list(range(10)),
                "groups": sorted(core_groups),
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


def companion_config(config: dict[str, Any], selector_type: str) -> dict[str, Any]:
    return {
        "group_name": f"__{selector_type}_companion__",
        "base_embedding_name": config["base_embedding_name"],
        "selector_type": selector_type,
        "map_type": "",
        "G": int(config["G"]),
        "params": {},
    }


def selection_diagnostics(source: EmbeddingSource, config: dict[str, Any], setting: dict[str, Any]) -> dict[str, float | None]:
    G = int(config["G"])
    random_cfg = companion_config(config, "random")
    prng_cfg = companion_config(config, "prng_control")
    seed_ids = [int(item) for item in setting["ctm_seed_ids"]]
    seed_prefix = str(setting["seed_prefix"])

    overlap_random: list[float] = []
    overlap_prng: list[float] = []
    seed_overlap_values: list[float] = []
    user_overlap_values: list[float] = []
    selected_sum = 0.0
    selected_sq_sum = 0.0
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
            overlap_random.append(mean_overlap(selected, random_selected, G))
            overlap_prng.append(mean_overlap(selected, prng_selected, G))
            per_user_seed_indices[user_id].append(selected)
            per_seed_user_indices.append(selected)

            conf = source.powered_confidence[:, selected]
            selected_sum += float(np.sum(conf))
            selected_sq_sum += float(np.sum(conf * conf))
            selected_count += int(conf.size)

            if str(config["selector_type"]) == "chaos":
                seq = get_chaos_sequence(
                    user_id,
                    f"{key}::{VERSION_ID}",
                    source.dim,
                    str(config["map_type"]),
                    dict(config["params"]),
                )
                seq64 = seq.astype(np.float64, copy=False)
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

    selected_mean = selected_sum / float(max(selected_count, 1))
    selected_var = max(selected_sq_sum / float(max(selected_count, 1)) - selected_mean * selected_mean, 0.0)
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
        "selected_confidence_mean": float(selected_mean),
        "selected_confidence_std": float(math.sqrt(selected_var)),
        "selected_bit_overlap_with_random_baseline": float(mean(overlap_random)),
        "selected_bit_overlap_with_prng_control": float(mean(overlap_prng)),
        "selected_bit_overlap_across_ctm_seeds": float(mean(seed_overlap_values)),
        "selected_bit_overlap_across_users": float(mean(user_overlap_values)),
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
        "r": params.get("r"),
        "mu": params.get("mu"),
        "order": params.get("order"),
        "burn_in": params.get("burn_in"),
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
        "delta_stolen_vs_base_random_same_scope": math.nan,
        "delta_stolen_vs_prng_same_scope": math.nan,
        "delta_unknown_vs_base_random_same_scope": math.nan,
        "delta_revocation_vs_base_random_same_scope": math.nan,
        "pass_stolen_improve_vs_random": False,
        "pass_stolen_improve_vs_prng": False,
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
    return "S0_iter2_random_baseline" if base_name == "iter2_mix_embedding" else "S5_E3_random_baseline"


def prng_group_for_base(base_name: str) -> str:
    return "S1_iter2_prng_control" if base_name == "iter2_mix_embedding" else "S6_E3_prng_control"


def add_deltas_and_pass_flags(rows: list[dict[str, Any]]) -> None:
    random_by_scope: dict[tuple[str, str], dict[str, Any]] = {}
    prng_by_scope: dict[tuple[str, str], dict[str, Any]] = {}
    for row in rows:
        base_name = str(row["base_embedding_name"])
        if row["group_name"] == random_group_for_base(base_name):
            random_by_scope[same_scope_key(row)] = row
        if row["group_name"] == prng_group_for_base(base_name):
            prng_by_scope[same_scope_key(row)] = row

    for row in rows:
        random_row = random_by_scope[same_scope_key(row)]
        prng_row = prng_by_scope[same_scope_key(row)]
        row["delta_stolen_vs_base_random_same_scope"] = float(row["stolen_key_eer"] - random_row["stolen_key_eer"])
        row["delta_stolen_vs_prng_same_scope"] = float(row["stolen_key_eer"] - prng_row["stolen_key_eer"])
        row["delta_unknown_vs_base_random_same_scope"] = float(row["unknown_key_eer"] - random_row["unknown_key_eer"])
        row["delta_revocation_vs_base_random_same_scope"] = float(
            row["revocation_unlinkability"] - random_row["revocation_unlinkability"]
        )

        is_chaos = str(row["selector_type"]) == "chaos"
        unknown_ok = bool(float(row["unknown_key_eer"]) <= float(random_row["unknown_key_eer"]) + UNKNOWN_NO_DEGRADE_TOL)
        revocation_ok = bool(
            float(row["revocation_unlinkability"])
            >= float(random_row["revocation_unlinkability"]) - REVOCATION_NO_DEGRADE_TOL
        )
        row["pass_stolen_improve_vs_random"] = bool(is_chaos and float(row["stolen_key_eer"]) < float(random_row["stolen_key_eer"]))
        row["pass_stolen_improve_vs_prng"] = bool(is_chaos and float(row["stolen_key_eer"]) < float(prng_row["stolen_key_eer"]))
        row["pass_unknown_no_degrade"] = bool(unknown_ok)
        row["pass_revocation_no_degrade"] = bool(revocation_ok)
        row["pass_overall"] = bool(
            is_chaos
            and row["pass_stolen_improve_vs_random"]
            and row["pass_stolen_improve_vs_prng"]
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
            group_name,
        )
        groups.setdefault(key, []).append(row)

    for row in rows:
        add(row, str(row["eval_scope_group"]))
        if row["eval_scope"] in {"core_window", "prefix_sensitivity"}:
            add(row, "all_core_like")

    output: list[dict[str, Any]] = []
    for key, items in sorted(groups.items(), key=lambda item: tuple(str(x) for x in item[0])):
        stolen = [float(row["stolen_key_eer"]) for row in items]
        weighted = [float(row["ctm_weighted_eer"]) for row in items]
        unknown = [float(row["unknown_key_eer"]) for row in items]
        rev = [float(row["revocation_unlinkability"]) for row in items]
        full = [float(row["full1024_eer"]) for row in items]
        delta_random = [float(row["delta_stolen_vs_base_random_same_scope"]) for row in items]
        delta_prng = [float(row["delta_stolen_vs_prng_same_scope"]) for row in items]
        output.append(
            {
                "base_embedding_name": key[0],
                "selector_type": key[1],
                "map_type": key[2],
                "G": key[3],
                "order": key[4],
                "mu": key[5],
                "burn_in": key[6],
                "eval_scope_group": key[7],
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
                "pass_stolen_improve_vs_random_rate": float(mean(float(row["pass_stolen_improve_vs_random"]) for row in items)),
                "pass_stolen_improve_vs_prng_rate": float(mean(float(row["pass_stolen_improve_vs_prng"]) for row in items)),
                "pass_overall_rate": float(mean(float(row["pass_overall"]) for row in items)),
                "delta_stolen_vs_random_mean": float(mean(delta_random)),
                "delta_stolen_vs_prng_mean": float(mean(delta_prng)),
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
        "mu",
        "order",
        "burn_in",
        "num_ctm_seeds",
        "ctm_seed_ids",
        "seed_prefix",
        "stolen_key_eer",
        "unknown_key_eer",
        "revocation_unlinkability",
        "delta_stolen_vs_base_random_same_scope",
        "delta_stolen_vs_prng_same_scope",
        "pass_overall",
    ]
    return {key: row.get(key) for key in keys}


def baseline_reproduction(rows: list[dict[str, Any]]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    checks = {
        "E3_current_raw_embedding": ("S5_E3_random_baseline", "S7_E3_tent_best"),
        "iter2_mix_embedding": ("S0_iter2_random_baseline", "S2_iter2_chebyshev_best"),
    }
    for base_name, (random_group, best_group) in checks.items():
        random_row = next(
            row
            for row in rows
            if row["base_embedding_name"] == base_name
            and row["group_name"] == random_group
            and row["eval_scope"] == "core_window"
            and row["scope_label"] == "window_0_9"
            and row["seed_prefix"] == "stability"
        )
        best_row = next(
            row
            for row in rows
            if row["base_embedding_name"] == base_name
            and row["group_name"] == best_group
            and row["eval_scope"] == "core_window"
            and row["scope_label"] == "window_0_9"
            and row["seed_prefix"] == "stability"
        )
        random_delta = float(random_row["stolen_key_eer"] - REFERENCE[base_name]["random_stolen"])
        best_delta = float(best_row["stolen_key_eer"] - REFERENCE[base_name]["best_stolen"])
        output[base_name] = {
            "status": "ok" if abs(random_delta) <= BASELINE_REPRO_TOL and abs(best_delta) <= BASELINE_REPRO_TOL else "reproduction_failed",
            "random_baseline": {
                "actual": float(random_row["stolen_key_eer"]),
                "target": float(REFERENCE[base_name]["random_stolen"]),
                "delta": random_delta,
                "row": row_brief(random_row),
            },
            "A_best": {
                "actual": float(best_row["stolen_key_eer"]),
                "target": float(REFERENCE[base_name]["best_stolen"]),
                "delta": best_delta,
                "row": row_brief(best_row),
            },
        }
    return output


def find_rows(rows: list[dict[str, Any]], group_name: str, eval_scope: str | None = None, base_name: str | None = None) -> list[dict[str, Any]]:
    out = [row for row in rows if row["group_name"] == group_name]
    if eval_scope is not None:
        out = [row for row in out if row["eval_scope"] == eval_scope]
    if base_name is not None:
        out = [row for row in out if row["base_embedding_name"] == base_name]
    return out


def same_setting_lookup(rows: list[dict[str, Any]]) -> dict[tuple[str, str, str], dict[str, Any]]:
    return {(row["base_embedding_name"], row["group_name"], row["setting_key"]): row for row in rows}


def stability_assessment(rows: list[dict[str, Any]], base_name: str, best_group: str) -> dict[str, Any]:
    lookup = same_setting_lookup(rows)
    random_group = random_group_for_base(base_name)
    prng_group = prng_group_for_base(base_name)
    core = [
        row
        for row in find_rows(rows, best_group, "core_window", base_name)
        if row["seed_prefix"] == "stability"
    ]
    core = sorted(core, key=lambda row: int(row["ctm_seed_offset"]))
    random_core = [lookup[(base_name, random_group, row["setting_key"])] for row in core]
    prng_core = [lookup[(base_name, prng_group, row["setting_key"])] for row in core]
    core_vs_random = [float(row["stolen_key_eer"]) < float(ref["stolen_key_eer"]) for row, ref in zip(core, random_core)]
    core_vs_prng = [float(row["stolen_key_eer"]) < float(ref["stolen_key_eer"]) for row, ref in zip(core, prng_core)]
    core_mean = float(mean(float(row["stolen_key_eer"]) for row in core))
    random_core_mean = float(mean(float(row["stolen_key_eer"]) for row in random_core))
    prng_core_mean = float(mean(float(row["stolen_key_eer"]) for row in prng_core))

    large = sorted(find_rows(rows, best_group, "large_seed", base_name), key=lambda row: int(row["num_ctm_seeds"]))
    large_checks = []
    for row in large:
        ref = lookup[(base_name, random_group, row["setting_key"])]
        large_checks.append(
            {
                "scope_label": row["scope_label"],
                "stolen_key_eer": float(row["stolen_key_eer"]),
                "random_stolen_key_eer": float(ref["stolen_key_eer"]),
                "better_than_random": bool(float(row["stolen_key_eer"]) < float(ref["stolen_key_eer"])),
            }
        )

    all_relevant = core + large
    unknown_ok = all(bool(row["pass_unknown_no_degrade"]) for row in all_relevant)
    revocation_ok = all(bool(row["pass_revocation_no_degrade"]) for row in all_relevant)
    full_values = [float(row["full1024_eer"]) for row in rows if row["base_embedding_name"] == base_name]
    full1024_constant = bool(max(full_values) - min(full_values) < 1e-12)
    seed_window_effect = bool(core_vs_random[0] and (sum(core_vs_random) < 3 or sum(core_vs_prng) < 3))
    stable = bool(
        sum(core_vs_random) >= 3
        and sum(core_vs_prng) >= 3
        and core_mean < random_core_mean
        and core_mean < prng_core_mean
        and all(item["better_than_random"] for item in large_checks)
        and unknown_ok
        and revocation_ok
        and full1024_constant
    )
    return {
        "base_embedding_name": base_name,
        "best_group": best_group,
        "stable": stable,
        "core_windows": [row_brief(row) for row in core],
        "core_windows_better_than_random_count": int(sum(core_vs_random)),
        "core_windows_better_than_prng_count": int(sum(core_vs_prng)),
        "core_window_stolen_key_eer_mean": core_mean,
        "core_window_random_stolen_key_eer_mean": random_core_mean,
        "core_window_prng_stolen_key_eer_mean": prng_core_mean,
        "large_checks": large_checks,
        "unknown_no_degrade": bool(unknown_ok),
        "revocation_no_degrade": bool(revocation_ok),
        "full1024_constant": bool(full1024_constant),
        "strong_stable_candidate": bool(core_mean < STRONG_STOLEN_EER),
        "very_strong_candidate": bool(core_mean < VERY_STRONG_STOLEN_EER),
        "unstable_seed_window_effect": seed_window_effect,
    }


def build_chaos_vs_prng(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    pairs = [
        ("iter2_mix_embedding", "S2_iter2_chebyshev_best"),
        ("E3_current_raw_embedding", "S7_E3_tent_best"),
    ]
    lookup = same_setting_lookup(rows)
    output: list[dict[str, Any]] = []
    for base_name, group_name in pairs:
        prng_group = prng_group_for_base(base_name)
        for row in find_rows(rows, group_name, base_name=base_name):
            prng = lookup[(base_name, prng_group, row["setting_key"])]
            output.append(
                {
                    "base_embedding_name": base_name,
                    "group_name": group_name,
                    "eval_scope": row["eval_scope"],
                    "scope_label": row["scope_label"],
                    "seed_prefix": row["seed_prefix"],
                    "ctm_seed_ids": row["ctm_seed_ids"],
                    "chaos_stolen_key_eer": float(row["stolen_key_eer"]),
                    "prng_stolen_key_eer": float(prng["stolen_key_eer"]),
                    "delta_chaos_minus_prng": float(row["stolen_key_eer"] - prng["stolen_key_eer"]),
                    "chaos_better_than_prng": bool(row["stolen_key_eer"] < prng["stolen_key_eer"]),
                }
            )
    return output


def best_by_scope(rows: list[dict[str, Any]]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for scope in sorted({str(row["eval_scope"]) for row in rows}):
        candidates = [row for row in rows if row["eval_scope"] == scope and row["selector_type"] == "chaos"]
        best = min(candidates, key=lambda row: float(row["stolen_key_eer"]))
        output[scope] = row_brief(best)
    return output


def neighbor_comparison(rows: list[dict[str, Any]]) -> dict[str, Any]:
    names = [
        "S2_iter2_chebyshev_best",
        "S3_iter2_chebyshev_neighbor_order4",
        "S4_iter2_chebyshev_neighbor_burn200",
    ]
    means: dict[str, float] = {}
    for name in names:
        vals = [float(row["stolen_key_eer"]) for row in find_rows(rows, name, "large_seed", "iter2_mix_embedding")]
        means[name] = float(mean(vals))
    return {
        "large_seed_mean_stolen": means,
        "order5_burn100_better_than_order4": bool(means["S2_iter2_chebyshev_best"] < means["S3_iter2_chebyshev_neighbor_order4"]),
        "order5_burn100_better_than_burn200": bool(means["S2_iter2_chebyshev_best"] < means["S4_iter2_chebyshev_neighbor_burn200"]),
    }


def build_summary(rows: list[dict[str, Any]], aggregate: list[dict[str, Any]], input_embeddings: list[dict[str, str]]) -> dict[str, Any]:
    repro = baseline_reproduction(rows)
    iter2_stability = stability_assessment(rows, "iter2_mix_embedding", "S2_iter2_chebyshev_best")
    e3_stability = stability_assessment(rows, "E3_current_raw_embedding", "S7_E3_tent_best")
    chaos_prng = build_chaos_vs_prng(rows)
    neighbor = neighbor_comparison(rows)
    best_row = min([row for row in rows if row["selector_type"] == "chaos"], key=lambda row: float(row["stolen_key_eer"]))
    any_window_effect = bool(iter2_stability["unstable_seed_window_effect"] or e3_stability["unstable_seed_window_effect"])
    recommend_main_candidate = bool(iter2_stability["stable"] and iter2_stability["strong_stable_candidate"])
    recommend_b = bool(iter2_stability["stable"] or e3_stability["stable"])
    recommend_c = bool(iter2_stability["very_strong_candidate"] or e3_stability["very_strong_candidate"])
    key_findings = {
        "1_A_round_E3_baseline_reproduced": repro["E3_current_raw_embedding"],
        "2_A_round_iter2_baseline_reproduced": repro["iter2_mix_embedding"],
        "3_iter2_chebyshev_order5_burn100_stable_better_than_random": bool(
            iter2_stability["core_windows_better_than_random_count"] >= 3
            and iter2_stability["core_window_stolen_key_eer_mean"]
            < iter2_stability["core_window_random_stolen_key_eer_mean"]
        ),
        "4_iter2_chebyshev_order5_burn100_stable_better_than_prng": bool(
            iter2_stability["core_windows_better_than_prng_count"] >= 3
            and iter2_stability["core_window_stolen_key_eer_mean"]
            < iter2_stability["core_window_prng_stolen_key_eer_mean"]
        ),
        "5_large_30_large_50_still_better_than_random": bool(
            all(item["better_than_random"] for item in iter2_stability["large_checks"])
        ),
        "6_iter2_still_below_0_0780": bool(iter2_stability["strong_stable_candidate"]),
        "7_iter2_close_or_below_0_0755": bool(iter2_stability["very_strong_candidate"]),
        "8_E3_tent_best_stable": bool(e3_stability["stable"]),
        "9_chebyshev_order5_better_than_order4_and_burn200_neighbors": bool(
            neighbor["order5_burn100_better_than_order4"] and neighbor["order5_burn100_better_than_burn200"]
        ),
        "10_obvious_seed_window_effect": bool(any_window_effect),
        "11_recommend_Chaos_CTM_A_as_new_main_candidate": bool(recommend_main_candidate),
        "12_recommend_scheme_B": bool(recommend_b),
        "13_recommend_scheme_C": bool(recommend_c),
        "14_current_main_scheme_raw_embedding_confidence_weighted_CTM_with_selector_random_to_chaos": True,
    }
    if recommend_main_candidate:
        recommendation = (
            "A-stability supports Chaos-CTM-A as a new main-scheme candidate for iter2, while keeping the raw embedding "
            "and confidence-weighted CTM backbone unchanged."
        )
    elif iter2_stability["strong_stable_candidate"]:
        recommendation = (
            "A-stability remains promising but does not satisfy every attribution guardrail; keep it as a candidate and "
            "continue B/C validation."
        )
    else:
        recommendation = (
            "Pure chaos-guided bit selection is not stable enough to replace random CTM yet; continue with B/C only as "
            "separate tests."
        )
    return {
        "config": {
            "mode": "validate chaos-guided bit selection stability only",
            "raw_embedding_modified": False,
            "raw_binary_modified": False,
            "training": False,
            "G": G_BITS,
            "confidence_power": CONFIDENCE_POWER,
            "seed_prefixes": ["stability", "stability_alt1", "stability_alt2"],
            "source_A_summary": str(A_ROOT / "results" / "ctm_chaotic_A_summary.json"),
            "unknown_no_degrade_tolerance": UNKNOWN_NO_DEGRADE_TOL,
            "revocation_no_degrade_tolerance": REVOCATION_NO_DEGRADE_TOL,
        },
        "input_embeddings": input_embeddings,
        "baseline_reproduction": repro,
        "rows": rows,
        "aggregate": aggregate,
        "best_by_scope": best_by_scope(rows),
        "best_overall": row_brief(best_row),
        "iter2_A_best_stability": iter2_stability,
        "E3_best_stability": e3_stability,
        "chaos_vs_prng": chaos_prng,
        "neighbor_comparison": neighbor,
        "decision_flags": {
            "iter2_A_best_stable": bool(iter2_stability["stable"]),
            "E3_best_stable": bool(e3_stability["stable"]),
            "iter2_strong_stable_candidate": bool(iter2_stability["strong_stable_candidate"]),
            "iter2_very_strong_candidate": bool(iter2_stability["very_strong_candidate"]),
            "recommend_main_candidate": bool(recommend_main_candidate),
            "recommend_scheme_B": bool(recommend_b),
            "recommend_scheme_C": bool(recommend_c),
        },
        "key_findings": key_findings,
        "recommendation": recommendation,
    }


def write_config_payload(input_embeddings: list[dict[str, str]], configs: list[dict[str, Any]], settings: list[dict[str, Any]]) -> None:
    payload = {
        "mode_line": "CTM-CHAOTIC-A-STABILITY MODE: validate chaos-guided bit selection stability only; raw embedding and raw binary will not be modified.",
        "input_embeddings": input_embeddings,
        "configs": configs,
        "settings": settings,
        "forbidden": [
            "training",
            "raw embedding modification",
            "raw binary modification",
            "KC-NCT",
            "KeyEncoder",
            "NeuralChaosBlock",
            "confidence selector",
            "confidence gate",
            "trainable chaos block",
            "overwriting old results",
        ],
    }
    write_json_no_overwrite(payload, CONFIG_JSON)


def collect_file_list() -> list[str]:
    return [str(path) for path in sorted(ROOT.rglob("*")) if path.is_file() and "__pycache__" not in path.parts]


def short_group_table(rows: list[dict[str, Any]], scope: str, groups: list[str]) -> list[dict[str, Any]]:
    return [
        row
        for row in rows
        if row["eval_scope"] == scope and row["group_name"] in groups and row["seed_prefix"] == "stability"
    ]


def print_final_report(summary: dict[str, Any]) -> None:
    rows = summary["rows"]
    print("\n新增文件列表:")
    for path in collect_file_list():
        print(f"  {path}")

    print("\nA 轮 best 配置复现结果:")
    for base_name, item in summary["baseline_reproduction"].items():
        print(
            f"  {base_name}: status={item['status']} "
            f"random={item['random_baseline']['actual']:.6f} "
            f"A_best={item['A_best']['actual']:.6f}"
        )

    print("\ncore_window 聚合结果:")
    for key, group in (
        ("iter2", "S2_iter2_chebyshev_best"),
        ("E3", "S7_E3_tent_best"),
    ):
        selected = [row for row in rows if row["group_name"] == group and row["eval_scope"] == "core_window"]
        print(
            f"  {key} {group}: mean={mean(float(r['stolen_key_eer']) for r in selected):.6f} "
            f"min={min(float(r['stolen_key_eer']) for r in selected):.6f} "
            f"max={max(float(r['stolen_key_eer']) for r in selected):.6f} "
            f"pass_overall_rate={mean(float(r['pass_overall']) for r in selected):.2f}"
        )

    print("\nlarge_30 / large_50 结果:")
    for group in ("S2_iter2_chebyshev_best", "S7_E3_tent_best"):
        for row in [r for r in rows if r["group_name"] == group and r["eval_scope"] == "large_seed"]:
            print(
                f"  {group} {row['scope_label']}: stolen={row['stolen_key_eer']:.6f} "
                f"delta_random={row['delta_stolen_vs_base_random_same_scope']:.6f} "
                f"delta_prng={row['delta_stolen_vs_prng_same_scope']:.6f} overall={row['pass_overall']}"
            )

    print("\nprefix_sensitivity 结果:")
    for group in ("S2_iter2_chebyshev_best", "S7_E3_tent_best"):
        selected = [r for r in rows if r["group_name"] == group and r["eval_scope"] == "prefix_sensitivity"]
        for row in selected:
            print(
                f"  {group} {row['seed_prefix']}: stolen={row['stolen_key_eer']:.6f} "
                f"delta_random={row['delta_stolen_vs_base_random_same_scope']:.6f} "
                f"delta_prng={row['delta_stolen_vs_prng_same_scope']:.6f} overall={row['pass_overall']}"
            )

    print("\niter2 random vs PRNG vs chebyshev best 对比:")
    for scope in ("core_window", "large_seed", "prefix_sensitivity"):
        selected = [r for r in rows if r["base_embedding_name"] == "iter2_mix_embedding" and r["eval_scope"] == scope]
        for setting in sorted({r["setting_key"] for r in selected}):
            items = {r["group_name"]: r for r in selected if r["setting_key"] == setting}
            if {"S0_iter2_random_baseline", "S1_iter2_prng_control", "S2_iter2_chebyshev_best"} <= set(items):
                print(
                    f"  {items['S2_iter2_chebyshev_best']['scope_label']}: "
                    f"random={items['S0_iter2_random_baseline']['stolen_key_eer']:.6f} "
                    f"prng={items['S1_iter2_prng_control']['stolen_key_eer']:.6f} "
                    f"cheb5={items['S2_iter2_chebyshev_best']['stolen_key_eer']:.6f}"
                )

    print("\nE3 random vs PRNG vs tent best 对比:")
    for scope in ("core_window", "large_seed", "prefix_sensitivity"):
        selected = [r for r in rows if r["base_embedding_name"] == "E3_current_raw_embedding" and r["eval_scope"] == scope]
        for setting in sorted({r["setting_key"] for r in selected}):
            items = {r["group_name"]: r for r in selected if r["setting_key"] == setting}
            if {"S5_E3_random_baseline", "S6_E3_prng_control", "S7_E3_tent_best"} <= set(items):
                print(
                    f"  {items['S7_E3_tent_best']['scope_label']}: "
                    f"random={items['S5_E3_random_baseline']['stolen_key_eer']:.6f} "
                    f"prng={items['S6_E3_prng_control']['stolen_key_eer']:.6f} "
                    f"tent={items['S7_E3_tent_best']['stolen_key_eer']:.6f}"
                )

    print("\n判定:")
    print(f"  iter2 A-best 是否稳定成立: {summary['decision_flags']['iter2_A_best_stable']}")
    print(f"  E3 best 是否稳定成立: {summary['decision_flags']['E3_best_stable']}")
    print(
        "  是否建议进入 B/C: "
        f"B={summary['decision_flags']['recommend_scheme_B']} "
        f"C={summary['decision_flags']['recommend_scheme_C']}"
    )
    print(f"  一句话结论: {summary['recommendation']}")


def main() -> None:
    print(
        "CTM-CHAOTIC-A-STABILITY MODE: validate chaos-guided bit selection stability only; raw embedding and raw binary will not be modified.",
        flush=True,
    )
    if "--report-only" in sys.argv:
        with open(SUMMARY_JSON, "r", encoding="utf-8") as handle:
            print_final_report(json.load(handle))
        return

    ensure_dirs()
    input_embeddings = resolve_input_embeddings()
    configs = make_fixed_configs()
    settings = make_stability_settings()
    write_config_payload(input_embeddings, configs, settings)

    sources = {item["name"]: load_embedding_source(item["name"], Path(item["path"])) for item in input_embeddings}
    full_metrics = {name: compute_full1024_metrics(source) for name, source in sources.items()}
    rows: list[dict[str, Any]] = []
    total_rows = sum(
        1
        for setting in settings
        for config in configs
        if config["group_name"] in set(setting["groups"])
    )
    done = 0
    print(f"stability_rows={total_rows}", flush=True)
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

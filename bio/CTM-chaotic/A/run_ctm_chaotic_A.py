from __future__ import annotations

import csv
import io
import json
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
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
SUMMARY_CSV = RESULT_DIR / "ctm_chaotic_A_summary.csv"
SUMMARY_JSON = RESULT_DIR / "ctm_chaotic_A_summary.json"
CONFIG_JSON = CONFIG_DIR / "ctm_chaotic_A_config.json"

BIO_ROOT = Path("/root/autodl-tmp/cui/bio")
V2_ROOT = BIO_ROOT / "chaotic_system_cui_3_v2_KC-NCT-improve"
V1_HARDMINE_ROOT = BIO_ROOT / "chaotic_system_cui_3_v1_Protocol-aware-stolen-hard-mining"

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
SEED_PREFIX = "stability"
CONFIDENCE_POWER = 2.0
NUM_CTM_SEEDS = 10
G_VALUES = (512, 768, 1024)
EPS = 1e-6
BASELINE_REPRO_TOL = 0.003
UNKNOWN_NO_DEGRADE_TOL = 0.005
REVOCATION_NO_DEGRADE_TOL = 0.02
STRONG_STOLEN_EER = 0.0780


REQUIRED_FIELDS = [
    "group_name",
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
    "selected_bit_overlap_with_baseline",
    "selected_bit_overlap_across_ctm_seeds",
    "selected_bit_overlap_across_users",
    "chaos_sequence_mean",
    "chaos_sequence_std",
    "chaos_sequence_min",
    "chaos_sequence_max",
    "chaos_sequence_autocorr_lag1",
    "delta_stolen_vs_base_baseline",
    "delta_ctm_weighted_vs_base_baseline",
    "delta_unknown_vs_base_baseline",
    "delta_revocation_vs_base_baseline",
    "pass_stolen_improve",
    "pass_better_than_prng",
    "pass_unknown_no_degrade",
    "pass_revocation_no_degrade",
    "pass_overall",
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
    text = json.dumps(json_safe(obj), ensure_ascii=False, indent=2) + "\n"
    return write_text_no_overwrite(path, text)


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
        raise FileNotFoundError(f"iter2 mix embedding not found in primary or fallback paths: {iter2_path}")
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


def compare_distance_sets(
    positive_distances: np.ndarray,
    negative_distances: np.ndarray,
    negative_name: str = "impostor",
) -> dict[str, Any]:
    roc = compute_roc_eer_auc(positive_distances, negative_distances)
    positive = np.asarray(positive_distances, dtype=np.float32)
    negative = np.asarray(negative_distances, dtype=np.float32)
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


def ctm_master_key(seed_index: int, unknown: bool = False) -> str:
    key = f"{CTM_MASTER_KEY_BASE}::{SEED_PREFIX}_{int(seed_index):03d}"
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


def get_selected_indices(
    config: dict[str, Any],
    user_id: str,
    version_id: str,
    ctm_key: str,
    dim: int,
) -> np.ndarray:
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
        ctm_seed = f"{ctm_key}::{version_id}"
        indices = get_prng_permutation(user_id, ctm_seed, dim)[:G]
    elif selector_type == "chaos":
        ctm_seed = f"{ctm_key}::{version_id}"
        indices = get_chaos_permutation(user_id, ctm_seed, dim, str(config["map_type"]), dict(config["params"]))[:G]
    else:
        raise ValueError(f"unknown selector_type: {selector_type}")

    _INDEX_CACHE[cache_key] = indices.astype(np.int64, copy=False)
    return _INDEX_CACHE[cache_key]


def make_experiment_configs() -> list[dict[str, Any]]:
    configs: list[dict[str, Any]] = []
    for G in G_VALUES:
        configs.append(
            {
                "group_name": "A0_baseline_random",
                "selector_type": "random",
                "map_type": "",
                "G": int(G),
                "params": {},
                "notes": "Current random CTM bit selection baseline.",
            }
        )

    for G in G_VALUES:
        for r in (3.90, 3.95, 3.99):
            for burn_in in (100, 200, 500):
                configs.append(
                    {
                        "group_name": "A1_logistic_selector",
                        "selector_type": "chaos",
                        "map_type": "logistic",
                        "G": int(G),
                        "params": {"r": float(r), "burn_in": int(burn_in)},
                        "notes": "Chaos-guided bit selection; raw embedding/binary unchanged.",
                    }
                )

    for G in G_VALUES:
        for mu in (1.90, 1.99, 1.999):
            for burn_in in (100, 200, 500):
                configs.append(
                    {
                        "group_name": "A2_tent_selector",
                        "selector_type": "chaos",
                        "map_type": "tent",
                        "G": int(G),
                        "params": {"mu": float(mu), "burn_in": int(burn_in)},
                        "notes": "Chaos-guided bit selection; raw embedding/binary unchanged.",
                    }
                )

    for G in G_VALUES:
        for order in (2, 3, 4, 5):
            for burn_in in (100, 200, 500):
                configs.append(
                    {
                        "group_name": "A3_chebyshev_selector",
                        "selector_type": "chaos",
                        "map_type": "chebyshev",
                        "G": int(G),
                        "params": {"order": int(order), "burn_in": int(burn_in)},
                        "notes": "Chaos-guided bit selection; raw embedding/binary unchanged.",
                    }
                )

    for G in G_VALUES:
        configs.append(
            {
                "group_name": "A4_prng_control",
                "selector_type": "prng_control",
                "map_type": "",
                "G": int(G),
                "params": {},
                "notes": "Stable-hash NumPy default_rng permutation control.",
            }
        )
    return configs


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
    flips = (mismatch_count / float(max(pair_count, 1))).astype(np.float32)
    top_count = max(1, int(np.ceil(0.10 * int(flips.size)))) if flips.size else 0

    return {
        "full1024_genuine_mean": float(np.mean(genuine_np)),
        "full1024_impostor_mean": float(np.mean(impostor_np)),
        "full1024_gap": float(np.mean(impostor_np) - np.mean(genuine_np)),
        "full1024_eer": float(roc["eer"]),
        "genuine_p90": float(np.percentile(genuine_np, 90)),
        "genuine_p95": float(np.percentile(genuine_np, 95)),
        "genuine_max": float(np.max(genuine_np)),
        "impostor_p1": float(np.percentile(impostor_np, 1)),
        "impostor_p5": float(np.percentile(impostor_np, 5)),
        "impostor_p10": float(np.percentile(impostor_np, 10)),
        "eer_threshold": float(roc["eer_threshold"]),
        "bit_positive_ratio": float(np.mean(source.binary)),
        "per_bit_variance_mean": float(np.mean(np.var(signed, axis=0))),
        "bit_balance": float(np.mean(1.0 - np.abs(per_bit_mean))),
        "per_bit_flip_mean": float(np.mean(flips)),
        "per_bit_flip_std": float(np.std(flips)),
        "per_bit_flip_top10_percent_mean": float(np.mean(np.sort(flips)[-top_count:])) if top_count > 0 else math.nan,
        "num_genuine_pairs": int(genuine_np.size),
        "num_impostor_pairs": int(impostor_np.size),
    }


def evaluate_seed(source: EmbeddingSource, config: dict[str, Any], seed_index: int) -> dict[str, float]:
    key = ctm_master_key(seed_index)
    unknown_key = ctm_master_key(seed_index, unknown=True)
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


def selection_diagnostics(source: EmbeddingSource, config: dict[str, Any]) -> dict[str, float | None]:
    G = int(config["G"])
    baseline_cfg = {
        "group_name": "A0_baseline_random",
        "selector_type": "random",
        "map_type": "",
        "G": G,
        "params": {},
    }

    overlap_with_baseline: list[float] = []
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

    for seed_index in range(NUM_CTM_SEEDS):
        key = ctm_master_key(seed_index)
        per_seed_user_indices: list[np.ndarray] = []
        for user_id in source.users:
            selected = get_selected_indices(config, user_id, VERSION_ID, key, source.dim)
            baseline = get_selected_indices(baseline_cfg, user_id, VERSION_ID, key, source.dim)
            overlap_with_baseline.append(mean_overlap(selected, baseline, G))
            per_user_seed_indices[user_id].append(selected)
            per_seed_user_indices.append(selected)

            conf = source.powered_confidence[:, selected]
            selected_sum += float(np.sum(conf))
            selected_sq_sum += float(np.sum(conf * conf))
            selected_count += int(conf.size)

            if str(config["selector_type"]) == "chaos":
                ctm_seed = f"{key}::{VERSION_ID}"
                seq = get_chaos_sequence(user_id, ctm_seed, source.dim, str(config["map_type"]), dict(config["params"]))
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

    for user_id, selected_by_seed in per_user_seed_indices.items():
        del user_id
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
        "selected_bit_overlap_with_baseline": float(mean(overlap_with_baseline)),
        "selected_bit_overlap_across_ctm_seeds": float(mean(seed_overlap_values)),
        "selected_bit_overlap_across_users": float(mean(user_overlap_values)),
        "chaos_sequence_mean": chaos_mean,
        "chaos_sequence_std": chaos_std,
        "chaos_sequence_min": chaos_min,
        "chaos_sequence_max": chaos_max,
        "chaos_sequence_autocorr_lag1": chaos_autocorr,
    }


def evaluate_config(source: EmbeddingSource, full_metrics: dict[str, float], config: dict[str, Any]) -> dict[str, Any]:
    seed_rows = [evaluate_seed(source, config, seed_index) for seed_index in range(NUM_CTM_SEEDS)]
    aggregate = aggregate_seed_rows(seed_rows)
    diagnostics = selection_diagnostics(source, config)
    params = dict(config.get("params", {}))
    confidence = source.raw_confidence
    row: dict[str, Any] = {
        "group_name": str(config["group_name"]),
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
        "num_ctm_seeds": int(NUM_CTM_SEEDS),
        "seed_prefix": SEED_PREFIX,
        "status": "ok",
        "notes": str(config.get("notes", "")),
        "confidence_mean": float(np.mean(confidence)),
        "confidence_std": float(np.std(confidence)),
        "pass_stolen_improve": False,
        "pass_better_than_prng": False,
        "pass_unknown_no_degrade": False,
        "pass_revocation_no_degrade": False,
        "pass_overall": False,
    }
    row.update(full_metrics)
    row.update(aggregate)
    row.update(diagnostics)
    return row


def add_deltas_and_pass_flags(rows: list[dict[str, Any]]) -> None:
    baselines: dict[str, dict[str, Any]] = {}
    prng_by_base_g: dict[tuple[str, int], dict[str, Any]] = {}
    for row in rows:
        if row["group_name"] == "A0_baseline_random" and int(row["G"]) == 768:
            baselines[str(row["base_embedding_name"])] = row
        if row["group_name"] == "A4_prng_control":
            prng_by_base_g[(str(row["base_embedding_name"]), int(row["G"]))] = row

    for row in rows:
        baseline = baselines[str(row["base_embedding_name"])]
        row["delta_stolen_vs_base_baseline"] = float(row["stolen_key_eer"] - baseline["stolen_key_eer"])
        row["delta_ctm_weighted_vs_base_baseline"] = float(row["ctm_weighted_eer"] - baseline["ctm_weighted_eer"])
        row["delta_unknown_vs_base_baseline"] = float(row["unknown_key_eer"] - baseline["unknown_key_eer"])
        row["delta_revocation_vs_base_baseline"] = float(row["revocation_unlinkability"] - baseline["revocation_unlinkability"])

        is_chaos = str(row["selector_type"]) == "chaos"
        prng = prng_by_base_g.get((str(row["base_embedding_name"]), int(row["G"])))
        better_than_prng = bool(prng is not None and float(row["stolen_key_eer"]) < float(prng["stolen_key_eer"]))
        unknown_ok = bool(float(row["unknown_key_eer"]) <= float(baseline["unknown_key_eer"]) + UNKNOWN_NO_DEGRADE_TOL)
        revocation_ok = bool(
            float(row["revocation_unlinkability"])
            >= float(baseline["revocation_unlinkability"]) - REVOCATION_NO_DEGRADE_TOL
        )
        stolen_improve = bool(float(row["stolen_key_eer"]) < float(baseline["stolen_key_eer"]))
        overlap_limit = min(0.98, float(row["G"]) / 1024.0 + 0.10)
        overlap_ok = bool(float(row["selected_bit_overlap_across_ctm_seeds"]) <= overlap_limit)
        confidence_ok = bool(float(row["selected_confidence_mean"]) >= 0.75 * float(baseline["selected_confidence_mean"]))

        row["pass_stolen_improve"] = bool(is_chaos and stolen_improve)
        row["pass_better_than_prng"] = bool(is_chaos and better_than_prng)
        row["pass_unknown_no_degrade"] = bool(unknown_ok)
        row["pass_revocation_no_degrade"] = bool(revocation_ok)
        row["pass_overall"] = bool(
            is_chaos
            and stolen_improve
            and better_than_prng
            and unknown_ok
            and revocation_ok
            and overlap_ok
            and confidence_ok
        )
        row["overlap_across_ctm_seeds_ok"] = overlap_ok
        row["selected_confidence_ok"] = confidence_ok


def baseline_reproduction(rows: list[dict[str, Any]]) -> dict[str, Any]:
    targets = {
        "E3_current_raw_embedding": {"full1024_eer": 0.076355, "stolen_key_eer": 0.078670},
        "iter2_mix_embedding": {"stolen_key_eer": 0.078391},
    }
    output: dict[str, Any] = {}
    for base_name, target in targets.items():
        row = next(
            item
            for item in rows
            if item["base_embedding_name"] == base_name
            and item["group_name"] == "A0_baseline_random"
            and int(item["G"]) == 768
        )
        checks: dict[str, Any] = {}
        passed = True
        for key, target_value in target.items():
            actual = float(row[key])
            delta = actual - float(target_value)
            ok = abs(delta) <= BASELINE_REPRO_TOL
            checks[key] = {"actual": actual, "target": float(target_value), "delta": delta, "ok": ok}
            passed = passed and ok
        output[base_name] = {
            "status": "ok" if passed else "reproduction_failed",
            "checks": checks,
            "baseline_row": row_brief(row),
        }
    return output


def row_brief(row: dict[str, Any]) -> dict[str, Any]:
    keys = [
        "group_name",
        "base_embedding_name",
        "selector_type",
        "map_type",
        "G",
        "r",
        "mu",
        "order",
        "burn_in",
        "stolen_key_eer",
        "unknown_key_eer",
        "ctm_weighted_eer",
        "revocation_unlinkability",
        "selected_confidence_mean",
        "selected_bit_overlap_across_ctm_seeds",
        "pass_overall",
    ]
    return {key: row.get(key) for key in keys}


def best_rows(rows: list[dict[str, Any]], predicate) -> list[dict[str, Any]]:
    selected = [row for row in rows if predicate(row)]
    return sorted(selected, key=lambda item: (float(item["stolen_key_eer"]), float(item["unknown_key_eer"])))


def build_chaos_vs_prng(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    base_names = sorted({str(row["base_embedding_name"]) for row in rows})
    for base_name in base_names:
        for G in G_VALUES:
            prng = next(
                row
                for row in rows
                if row["base_embedding_name"] == base_name and row["group_name"] == "A4_prng_control" and int(row["G"]) == int(G)
            )
            chaos_candidates = best_rows(
                rows,
                lambda row, base_name=base_name, G=G: row["base_embedding_name"] == base_name
                and row["selector_type"] == "chaos"
                and int(row["G"]) == int(G),
            )
            best = chaos_candidates[0]
            output.append(
                {
                    "base_embedding_name": base_name,
                    "G": int(G),
                    "best_chaos": row_brief(best),
                    "prng_control": row_brief(prng),
                    "delta_best_chaos_minus_prng_stolen": float(best["stolen_key_eer"] - prng["stolen_key_eer"]),
                    "chaos_better_than_prng": bool(float(best["stolen_key_eer"]) < float(prng["stolen_key_eer"])),
                }
            )
    return output


def build_summary(rows: list[dict[str, Any]], input_embeddings: list[dict[str, str]]) -> dict[str, Any]:
    repro = baseline_reproduction(rows)
    all_reproduced = all(item["status"] == "ok" for item in repro.values())
    chaos_rows = best_rows(rows, lambda row: row["selector_type"] == "chaos")
    passing_rows = [row for row in chaos_rows if bool(row["pass_overall"])]
    strong_rows = [row for row in chaos_rows if float(row["stolen_key_eer"]) < STRONG_STOLEN_EER]
    best_overall_row = (passing_rows or chaos_rows)[0]

    best_by_base: dict[str, Any] = {}
    for base_name in sorted({str(row["base_embedding_name"]) for row in rows}):
        candidates = best_rows(rows, lambda row, base_name=base_name: row["base_embedding_name"] == base_name and row["selector_type"] == "chaos")
        best_by_base[base_name] = row_brief(candidates[0])

    best_by_map: dict[str, Any] = {}
    for map_type in ("logistic", "tent", "chebyshev"):
        candidates = best_rows(rows, lambda row, map_type=map_type: row["map_type"] == map_type)
        best_by_map[map_type] = row_brief(candidates[0])

    chaos_vs_prng = build_chaos_vs_prng(rows)

    def map_improves(map_type: str) -> bool:
        return any(row["map_type"] == map_type and bool(row["pass_stolen_improve"]) for row in rows)

    any_chaos_better_prng = any(item["chaos_better_than_prng"] for item in chaos_vs_prng)
    any_below_strong = bool(strong_rows)
    recommend_b = bool(all_reproduced and (passing_rows or any_below_strong))
    recommend_c = bool(all_reproduced and passing_rows and any_below_strong)
    current_main_scheme_still_raw_weighted_ctm = True

    key_findings = {
        "1_E3_baseline_reproduced": repro["E3_current_raw_embedding"],
        "2_iter2_baseline_reproduced": repro["iter2_mix_embedding"],
        "3_logistic_better_than_random_baseline": bool(map_improves("logistic")),
        "4_tent_better_than_random_baseline": bool(map_improves("tent")),
        "5_chebyshev_better_than_random_baseline": bool(map_improves("chebyshev")),
        "6_any_chaos_better_than_prng_control": bool(any_chaos_better_prng),
        "7_best_map_type": str(best_overall_row["map_type"]),
        "8_best_G": int(best_overall_row["G"]),
        "9_any_stolen_key_eer_below_0_0780": bool(any_below_strong),
        "10_recommend_scheme_B_chaos_plus_confidence_selector": bool(recommend_b),
        "11_recommend_scheme_C_chaos_confidence_gate": bool(recommend_c),
        "12_current_main_scheme_still_raw_embedding_confidence_weighted_CTM": bool(
            current_main_scheme_still_raw_weighted_ctm
        ),
    }

    if not all_reproduced:
        recommendation = (
            "Baseline reproduction failed; do not draw scheme-A conclusions until the random CTM baseline is fixed."
        )
    elif passing_rows:
        recommendation = (
            "Scheme A has at least one chaos selector that beats the random baseline and PRNG control under the guardrails; "
            "run a confirmatory repeat before promoting it."
        )
    elif any_below_strong:
        recommendation = (
            "A chaos selector reached the strong stolen-key threshold, but it did not satisfy all attribution guardrails; "
            "treat it as random-like until PRNG and degradation checks are stronger."
        )
    else:
        recommendation = (
            "Pure chaos-guided bit selection should not replace the current random CTM selector in this run; "
            "the main raw embedding plus confidence-weighted CTM scheme remains the safer baseline."
        )

    return {
        "config": {
            "mode": "chaos-guided bit selection only",
            "raw_embedding_modified": False,
            "raw_binary_modified": False,
            "training": False,
            "confidence_power": float(CONFIDENCE_POWER),
            "num_ctm_seeds": int(NUM_CTM_SEEDS),
            "seed_prefix": SEED_PREFIX,
            "G_values": list(G_VALUES),
            "unknown_no_degrade_tolerance": UNKNOWN_NO_DEGRADE_TOL,
            "revocation_no_degrade_tolerance": REVOCATION_NO_DEGRADE_TOL,
            "strong_stolen_eer": STRONG_STOLEN_EER,
            "confidence_note": "raw confidence is abs(raw embedding); the weighted distance uses per-sample mean-normalized confidence to reproduce the established CTM baseline.",
        },
        "input_embeddings": input_embeddings,
        "baseline_reproduction": repro,
        "rows": rows,
        "best_by_base_embedding": best_by_base,
        "best_by_map_type": best_by_map,
        "best_overall": row_brief(best_overall_row),
        "chaos_vs_prng": chaos_vs_prng,
        "decision_flags": {
            "all_baselines_reproduced": bool(all_reproduced),
            "num_chaos_rows": int(len(chaos_rows)),
            "num_pass_overall": int(len(passing_rows)),
            "num_strong_stolen_rows": int(len(strong_rows)),
            "any_chaos_better_than_prng": bool(any_chaos_better_prng),
            "any_below_0_0780": bool(any_below_strong),
        },
        "key_findings": key_findings,
        "recommendation": recommendation,
    }


def write_config(input_embeddings: list[dict[str, str]], configs: list[dict[str, Any]]) -> None:
    payload = {
        "mode_line": "CTM-CHAOTIC-A MODE: chaos-guided bit selection only; raw embedding and raw binary will not be modified.",
        "input_embeddings": input_embeddings,
        "num_configs_per_embedding": int(len(configs)),
        "groups": {
            "A0_baseline_random": {"G": list(G_VALUES), "num_ctm_seeds": NUM_CTM_SEEDS},
            "A1_logistic_selector": {"G": list(G_VALUES), "r": [3.90, 3.95, 3.99], "burn_in": [100, 200, 500]},
            "A2_tent_selector": {"G": list(G_VALUES), "mu": [1.90, 1.99, 1.999], "burn_in": [100, 200, 500]},
            "A3_chebyshev_selector": {"G": list(G_VALUES), "order": [2, 3, 4, 5], "burn_in": [100, 200, 500]},
            "A4_prng_control": {"G": list(G_VALUES), "num_ctm_seeds": NUM_CTM_SEEDS},
        },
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
    }
    write_json_no_overwrite(payload, CONFIG_JSON)


def collect_file_list() -> list[str]:
    return [str(path) for path in sorted(ROOT.rglob("*")) if path.is_file() and "__pycache__" not in path.parts]


def print_final_report(summary: dict[str, Any]) -> None:
    rows = summary["rows"]
    print("\n新增文件列表:")
    for path in collect_file_list():
        print(f"  {path}")

    print("\nE3 baseline 复现结果:")
    e3 = summary["baseline_reproduction"]["E3_current_raw_embedding"]
    e3_row = next(
        row
        for row in rows
        if row["base_embedding_name"] == "E3_current_raw_embedding"
        and row["group_name"] == "A0_baseline_random"
        and int(row["G"]) == 768
    )
    print(
        f"  status={e3['status']} full1024_eer={e3_row['full1024_eer']:.6f} "
        f"weighted_stolen_key_eer={e3_row['stolen_key_eer']:.6f}"
    )

    print("\niter2 baseline 复现结果:")
    iter2 = summary["baseline_reproduction"]["iter2_mix_embedding"]
    iter2_row = next(
        row
        for row in rows
        if row["base_embedding_name"] == "iter2_mix_embedding"
        and row["group_name"] == "A0_baseline_random"
        and int(row["G"]) == 768
    )
    print(f"  status={iter2['status']} weighted_stolen_key_eer={iter2_row['stolen_key_eer']:.6f}")

    print("\ntop 10 chaos selector 配置:")
    top10 = best_rows(rows, lambda row: row["selector_type"] == "chaos")[:10]
    for idx, row in enumerate(top10, start=1):
        print(
            f"  {idx:02d}. {row['base_embedding_name']} {row['map_type']} G={row['G']} "
            f"r={row.get('r')} mu={row.get('mu')} order={row.get('order')} burn_in={row.get('burn_in')} "
            f"stolen={row['stolen_key_eer']:.6f} unknown={row['unknown_key_eer']:.6f} "
            f"prng_win={row['pass_better_than_prng']} overall={row['pass_overall']}"
        )

    print("\nchaos vs PRNG control 对比:")
    for item in summary["chaos_vs_prng"]:
        best = item["best_chaos"]
        prng = item["prng_control"]
        print(
            f"  {item['base_embedding_name']} G={item['G']}: "
            f"best_chaos={best['map_type']} stolen={best['stolen_key_eer']:.6f}, "
            f"prng={prng['stolen_key_eer']:.6f}, "
            f"delta={item['delta_best_chaos_minus_prng_stolen']:.6f}, "
            f"chaos_better={item['chaos_better_than_prng']}"
        )

    e3_base = next(row for row in rows if row["base_embedding_name"] == "E3_current_raw_embedding" and row["group_name"] == "A0_baseline_random" and int(row["G"]) == 768)
    iter2_base = next(row for row in rows if row["base_embedding_name"] == "iter2_mix_embedding" and row["group_name"] == "A0_baseline_random" and int(row["G"]) == 768)
    e3_beat = any(row["base_embedding_name"] == "E3_current_raw_embedding" and row["selector_type"] == "chaos" and row["stolen_key_eer"] < e3_base["stolen_key_eer"] for row in rows)
    iter2_beat = any(row["base_embedding_name"] == "iter2_mix_embedding" and row["selector_type"] == "chaos" and row["stolen_key_eer"] < iter2_base["stolen_key_eer"] for row in rows)
    below_strong = any(row["selector_type"] == "chaos" and row["stolen_key_eer"] < STRONG_STOLEN_EER for row in rows)

    print("\n判定:")
    print(f"  是否有配置超过 E3 baseline: {e3_beat}")
    print(f"  是否有配置超过 iter2 baseline: {iter2_beat}")
    print(f"  是否有配置低于 0.0780: {below_strong}")
    print(
        "  是否建议继续 B / C: "
        f"B={summary['key_findings']['10_recommend_scheme_B_chaos_plus_confidence_selector']} "
        f"C={summary['key_findings']['11_recommend_scheme_C_chaos_confidence_gate']}"
    )
    print(f"  一句话结论: {summary['recommendation']}")


def main() -> None:
    print(
        "CTM-CHAOTIC-A MODE: chaos-guided bit selection only; raw embedding and raw binary will not be modified.",
        flush=True,
    )
    if "--report-only" in sys.argv:
        if not SUMMARY_JSON.exists():
            raise FileNotFoundError(f"summary json not found: {SUMMARY_JSON}")
        with open(SUMMARY_JSON, "r", encoding="utf-8") as handle:
            summary = json.load(handle)
        print_final_report(summary)
        return
    ensure_dirs()
    input_embeddings = resolve_input_embeddings()
    configs = make_experiment_configs()
    write_config(input_embeddings, configs)

    print(f"configs_per_embedding={len(configs)} total_rows={len(configs) * len(input_embeddings)}", flush=True)
    sources = [load_embedding_source(item["name"], Path(item["path"])) for item in input_embeddings]

    rows: list[dict[str, Any]] = []
    for source in sources:
        print(f"\nloading base embedding: {source.name}", flush=True)
        print(f"  path={source.path}", flush=True)
        print(f"  records={len(source.records)} users={len(source.grouped)} dim={source.dim}", flush=True)
        full_metrics = compute_full1024_metrics(source)
        print(
            f"  full1024: genuine={full_metrics['full1024_genuine_mean']:.6f} "
            f"impostor={full_metrics['full1024_impostor_mean']:.6f} "
            f"eer={full_metrics['full1024_eer']:.6f}",
            flush=True,
        )
        for config_index, config in enumerate(configs, start=1):
            row = evaluate_config(source, full_metrics, config)
            rows.append(row)
            print(
                f"  [{config_index:03d}/{len(configs)}] {config['group_name']} "
                f"{config.get('map_type') or config['selector_type']} G={config['G']} "
                f"stolen={row['stolen_key_eer']:.6f} unknown={row['unknown_key_eer']:.6f} "
                f"rev={row['revocation_unlinkability']:.6f}",
                flush=True,
            )

    add_deltas_and_pass_flags(rows)
    summary = build_summary(rows, input_embeddings)
    csv_status = write_csv_no_overwrite(rows, SUMMARY_CSV, REQUIRED_FIELDS)
    json_status = write_json_no_overwrite(summary, SUMMARY_JSON)
    print(f"\nsummary_csv={SUMMARY_CSV} ({csv_status})", flush=True)
    print(f"summary_json={SUMMARY_JSON} ({json_status})", flush=True)
    print_final_report(summary)


if __name__ == "__main__":
    main()

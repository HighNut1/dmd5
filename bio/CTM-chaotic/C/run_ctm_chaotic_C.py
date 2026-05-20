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

from chaos_sequence_utils import chaos_sequence, stable_hash_to_float_seed
from confidence_gate_utils import (
    autocorr_lag1,
    build_chaos_gate,
    build_hybrid_gate,
    build_reliability_gate,
    mean_normalize_confidence,
)
from confidence_selector_utils import (
    compute_global_bit_reliability,
    confidence_chaos_scores,
    select_confidence_chaos_bits,
)


ROOT = Path(__file__).resolve().parent
CONFIG_DIR = ROOT / "configs"
CACHE_DIR = ROOT / "cache"
RESULT_DIR = ROOT / "results"
SUMMARY_CSV = RESULT_DIR / "ctm_chaotic_C_summary.csv"
SUMMARY_JSON = RESULT_DIR / "ctm_chaotic_C_summary.json"
AGG_CSV = RESULT_DIR / "ctm_chaotic_C_aggregate.csv"
AGG_JSON = RESULT_DIR / "ctm_chaotic_C_aggregate.json"
CONFIG_JSON = CONFIG_DIR / "ctm_chaotic_C_config.json"

BIO_ROOT = Path("/root/autodl-tmp/cui/bio")
V2_ROOT = BIO_ROOT / "chaotic_system_cui_3_v2_KC-NCT-improve"
V1_HARDMINE_ROOT = BIO_ROOT / "chaotic_system_cui_3_v1_Protocol-aware-stolen-hard-mining"
B_ROOT = BIO_ROOT / "CTM-chaotic" / "B"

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
G_BITS = 768
DEFAULT_CONFIDENCE_POWER = 2.0
EPS = 1e-6

B_BEST_CORE_MEAN = 0.073083
B_BEST_LARGE30 = 0.073082
B_BEST_UNKNOWN_MEAN = 0.000033
B_BEST_REVOCATION_MEAN = 0.416144
UNKNOWN_WARN_LIMIT = 0.001
UNKNOWN_FAIL_LIMIT = 0.005
REVOCATION_MIN = 0.396
STRONG_C_EER = 0.0725
VERY_STRONG_C_EER = 0.0715
UNCHANGED_TOL = 1e-9

SUMMARY_FIELDS = [
    "group_name",
    "eval_scope",
    "scope_label",
    "base_embedding_name",
    "base_embedding_path",
    "selector_name",
    "selector_type",
    "selector_map_type",
    "selector_order",
    "selector_burn_in",
    "selector_reliability_mode",
    "selector_combine_mode",
    "selector_eta",
    "gate_type",
    "gate_map_type",
    "gate_order",
    "gate_burn_in",
    "gate_reliability_mode",
    "gate_mode",
    "gate_strength",
    "gate_beta",
    "G",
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
    "base_confidence_mean",
    "base_confidence_std",
    "gated_confidence_mean",
    "gated_confidence_std",
    "selected_confidence_mean",
    "selected_confidence_std",
    "gate_mean",
    "gate_std",
    "gate_min",
    "gate_max",
    "gate_autocorr_lag1",
    "selected_bit_overlap_with_random",
    "selected_bit_overlap_with_A_best",
    "selected_bit_overlap_with_B_best",
    "selected_bit_overlap_across_ctm_seeds",
    "selected_bit_overlap_across_users",
    "delta_stolen_vs_random_same_scope",
    "delta_stolen_vs_A_best_same_scope",
    "delta_stolen_vs_B_best_same_scope",
    "delta_unknown_vs_B_best_same_scope",
    "delta_revocation_vs_B_best_same_scope",
    "pass_stolen_improve_vs_random",
    "pass_stolen_improve_vs_A_best",
    "pass_stolen_improve_vs_B_best",
    "pass_unknown_no_degrade",
    "pass_revocation_no_degrade",
    "pass_unweighted_unchanged",
    "pass_full1024_unchanged",
    "pass_overall",
]

AGG_FIELDS = [
    "selector_name",
    "gate_type",
    "gate_mode",
    "gate_reliability_mode",
    "gate_strength",
    "gate_beta",
    "confidence_power",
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
    "gate_mean",
    "gate_std",
    "gate_min",
    "gate_max",
    "pass_stolen_improve_vs_B_best_rate",
    "pass_unknown_no_degrade_rate",
    "pass_revocation_no_degrade_rate",
    "pass_overall_rate",
    "delta_stolen_vs_B_best_mean",
    "delta_unknown_vs_B_best_mean",
    "delta_revocation_vs_B_best_mean",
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
_GATE_CACHE: dict[tuple[Any, ...], np.ndarray] = {}
_SELECTION_DIAG_CACHE: dict[tuple[Any, ...], dict[str, float]] = {}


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
        return {
            str(key): json_safe(value)
            for key, value in obj.items()
            if key not in {"selector_reliability_array", "gate_reliability_array"}
        }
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
        raise FileExistsError(f"refusing to overwrite existing C result: {path}")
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


def normalize_full_confidence(confidence: np.ndarray) -> np.ndarray:
    confidence = np.abs(np.asarray(confidence, dtype=np.float32))
    confidence = np.nan_to_num(confidence, nan=0.0, posinf=0.0, neginf=0.0)
    confidence = np.clip(confidence, a_min=EPS, a_max=None)
    confidence = confidence / (np.mean(confidence, axis=1, keepdims=True) + EPS)
    return np.clip(confidence, a_min=EPS, a_max=None).astype(np.float32, copy=False)


def resolve_input_embeddings() -> list[dict[str, str]]:
    iter2_path = ITER2_MIX_PRIMARY if ITER2_MIX_PRIMARY.exists() else ITER2_MIX_FALLBACK
    if not iter2_path.exists():
        raise FileNotFoundError(f"iter2 mix embedding not found: {iter2_path}")
    return [{"name": "iter2_mix_embedding", "path": str(iter2_path)}]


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
    normalized_confidence = normalize_full_confidence(raw_confidence)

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

    return EmbeddingSource(
        name=name,
        path=Path(path),
        embeddings=embeddings,
        labels=labels_sorted,
        binary=binary,
        raw_confidence=raw_confidence,
        normalized_confidence=normalized_confidence,
        records=records,
        grouped=grouped,
        attack_probe_indices=attack_probe_indices,
        reliabilities={},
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


def params_key(params: dict[str, Any] | None) -> tuple[tuple[str, Any], ...]:
    return tuple(sorted((str(k), v) for k, v in dict(params or {}).items()))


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


def get_chaos_sequence(user_id: str, ctm_seed: str, dim: int, map_type: str, params: dict[str, Any]) -> np.ndarray:
    key = ("chaos_sequence", str(map_type), params_key(params), str(user_id), str(ctm_seed), int(dim))
    if key not in _SEQUENCE_CACHE:
        seed = stable_hash_to_float_seed(str(user_id), str(ctm_seed), str(map_type), dict(params))
        _SEQUENCE_CACHE[key] = chaos_sequence(seed, int(dim), str(map_type), dict(params))
    return _SEQUENCE_CACHE[key]


def get_chaos_permutation(user_id: str, ctm_seed: str, dim: int, map_type: str, params: dict[str, Any]) -> np.ndarray:
    key = ("chaos_perm", str(map_type), params_key(params), str(user_id), str(ctm_seed), int(dim))
    if key not in _PERM_CACHE:
        seq = get_chaos_sequence(user_id, ctm_seed, dim, map_type, params)
        _PERM_CACHE[key] = np.argsort(seq, kind="mergesort").astype(np.int64, copy=False)
    return _PERM_CACHE[key]


def tag_float(value: float | None) -> str:
    if value is None:
        return ""
    text = f"{float(value):.3g}".replace(".", "p")
    return text.replace("-", "m")


def reliability_key(mode: str, alpha_var: float | None = None) -> tuple[str, float | None]:
    return (str(mode or ""), None if alpha_var in ("", None) else float(alpha_var))


def source_reliability(source: EmbeddingSource, mode: str, alpha_var: float | None = None) -> np.ndarray | None:
    if not mode:
        return None
    key = reliability_key(mode, alpha_var)
    if key not in source.reliabilities:
        source.reliabilities[key] = compute_global_bit_reliability(
            source.embeddings,
            labels=source.labels,
            paths=np.asarray([record.image_path for record in source.records]),
            mode=str(mode),
            alpha_var=float(alpha_var if alpha_var is not None else 0.1),
        )
    return source.reliabilities[key]


def selector_base(
    selector_name: str,
    selector_type: str,
    selector_map_type: str = "",
    selector_params: dict[str, Any] | None = None,
    selector_reliability_mode: str = "",
    selector_combine_mode: str = "",
    selector_eta: float | None = None,
) -> dict[str, Any]:
    return {
        "base_embedding_name": "iter2_mix_embedding",
        "selector_name": selector_name,
        "selector_type": selector_type,
        "selector_map_type": selector_map_type,
        "selector_params": dict(selector_params or {}),
        "selector_reliability_mode": selector_reliability_mode,
        "selector_combine_mode": selector_combine_mode,
        "selector_eta": selector_eta,
        "selector_alpha_var": None,
    }


def selector_specs() -> list[dict[str, Any]]:
    return [
        selector_base("S0_random_selector", "random"),
        selector_base(
            "S1_A_best_selector",
            "chaos",
            selector_map_type="chebyshev",
            selector_params={"order": 5, "burn_in": 100},
        ),
        selector_base(
            "S2_B_best_selector",
            "confidence_chaos",
            selector_map_type="chebyshev",
            selector_params={"order": 5, "burn_in": 100},
            selector_reliability_mode="confidence_median",
            selector_combine_mode="rank_fusion",
            selector_eta=0.05,
        ),
    ]


def make_config(
    selector: dict[str, Any],
    group_name: str,
    gate_type: str,
    gate_map_type: str = "",
    gate_params: dict[str, Any] | None = None,
    gate_reliability_mode: str = "",
    gate_mode: str = "",
    gate_strength: float | None = None,
    gate_beta: float | None = None,
    confidence_power: float = DEFAULT_CONFIDENCE_POWER,
    notes: str = "",
) -> dict[str, Any]:
    config = dict(selector)
    config.update(
        {
            "group_name": group_name,
            "G": G_BITS,
            "gate_type": gate_type,
            "gate_map_type": gate_map_type,
            "gate_params": dict(gate_params or {}),
            "gate_reliability_mode": gate_reliability_mode,
            "gate_alpha_var": 0.1 if gate_reliability_mode == "hybrid_conf_var" else None,
            "gate_mode": gate_mode,
            "gate_strength": gate_strength,
            "gate_beta": gate_beta,
            "confidence_power": float(confidence_power),
            "status": "ok",
            "notes": notes,
        }
    )
    return config


def make_fixed_configs(full_aux_selectors: bool = False) -> list[dict[str, Any]]:
    configs: list[dict[str, Any]] = []
    for selector in selector_specs():
        s_tag = selector["selector_name"].split("_")[0]
        is_main_selector = selector["selector_name"] == "S2_B_best_selector"
        configs.append(
            make_config(
                selector,
                f"C0_{s_tag}_no_gate_baseline",
                "none",
                notes="No gate baseline. Uses the B-compatible full-vector mean-normalized confidence path.",
            )
        )
        for strength in (0.05, 0.10, 0.20, 0.30):
            configs.append(
                make_config(
                    selector,
                    f"C1_{s_tag}_chaos_gate_g{tag_float(strength)}",
                    "chaos_gate",
                    gate_map_type="chebyshev",
                    gate_params={"order": 5, "burn_in": 100},
                    gate_strength=strength,
                    notes="Pure chaos confidence gate diagnostic.",
                )
            )
        if is_main_selector or full_aux_selectors:
            for rel_mode in ("confidence_mean", "confidence_median", "hybrid_conf_var"):
                for gate_mode in ("reliability_linear", "reliability_rank", "reliability_soft"):
                    for strength in (0.05, 0.10, 0.20):
                        configs.append(
                            make_config(
                                selector,
                                f"C2_{s_tag}_{rel_mode}_{gate_mode}_g{tag_float(strength)}",
                                "reliability_gate",
                                gate_reliability_mode=rel_mode,
                                gate_mode=gate_mode,
                                gate_strength=strength,
                                notes="Key-independent reliability gate diagnostic; not a default deployable recommendation.",
                            )
                        )
            for rel_mode in ("confidence_median", "hybrid_conf_var"):
                for gate_mode in ("multiplicative", "convex", "rank_fusion_gate"):
                    for strength in (0.05, 0.10, 0.20):
                        for beta in (0.05, 0.10, 0.20, 0.30):
                            configs.append(
                                make_config(
                                    selector,
                                    f"C3_{s_tag}_{rel_mode}_{gate_mode}_g{tag_float(strength)}_b{tag_float(beta)}",
                                    "hybrid_gate",
                                    gate_map_type="chebyshev",
                                    gate_params={"order": 5, "burn_in": 100},
                                    gate_reliability_mode=rel_mode,
                                    gate_mode=gate_mode,
                                    gate_strength=strength,
                                    gate_beta=beta,
                                    notes="Hybrid reliability plus chaos confidence gate.",
                                )
                            )
        else:
            for gate_mode in ("multiplicative", "convex", "rank_fusion_gate"):
                configs.append(
                    make_config(
                        selector,
                        f"C3_{s_tag}_aux_confidence_median_{gate_mode}_g0p05_b0p1",
                        "hybrid_gate",
                        gate_map_type="chebyshev",
                        gate_params={"order": 5, "burn_in": 100},
                        gate_reliability_mode="confidence_median",
                        gate_mode=gate_mode,
                        gate_strength=0.05,
                        gate_beta=0.10,
                        notes=(
                            "Reduced auxiliary S0/S1 hybrid diagnostic. Full S0/S1 C2/C3 grid skipped "
                            "to prioritize complete S2_B_best_selector C grid."
                        ),
                    )
                )
    return configs


def attach_reliabilities(sources: dict[str, EmbeddingSource], configs: list[dict[str, Any]]) -> None:
    for config in configs:
        source = sources[str(config["base_embedding_name"])]
        config["selector_reliability_array"] = source_reliability(
            source,
            str(config.get("selector_reliability_mode") or ""),
            config.get("selector_alpha_var"),
        )
        config["gate_reliability_array"] = source_reliability(
            source,
            str(config.get("gate_reliability_mode") or ""),
            config.get("gate_alpha_var"),
        )


def make_stability_settings(configs: list[dict[str, Any]]) -> list[dict[str, Any]]:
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
    return settings


def selector_cache_key(config: dict[str, Any], user_id: str, version_id: str, ctm_key: str, dim: int) -> tuple[Any, ...]:
    return (
        str(config["selector_name"]),
        str(config["selector_type"]),
        str(config.get("selector_map_type") or ""),
        params_key(config.get("selector_params")),
        str(config.get("selector_reliability_mode") or ""),
        str(config.get("selector_combine_mode") or ""),
        config.get("selector_eta"),
        config.get("selector_alpha_var"),
        int(config["G"]),
        str(user_id),
        str(version_id),
        str(ctm_key),
        int(dim),
    )


def get_confidence_chaos_score(config: dict[str, Any], user_id: str, ctm_seed: str, dim: int) -> tuple[np.ndarray, np.ndarray]:
    key = (
        str(config["selector_name"]),
        params_key(config.get("selector_params")),
        str(config.get("selector_reliability_mode") or ""),
        str(config.get("selector_combine_mode") or ""),
        config.get("selector_eta"),
        str(user_id),
        str(ctm_seed),
        int(dim),
    )
    if key not in _SCORE_CACHE:
        rel = config.get("selector_reliability_array")
        if rel is None:
            raise ValueError("confidence_chaos selector missing reliability")
        _SCORE_CACHE[key] = confidence_chaos_scores(
            user_id=user_id,
            ctm_seed=ctm_seed,
            dim=dim,
            reliability=np.asarray(rel, dtype=np.float32),
            map_type=str(config["selector_map_type"]),
            params=dict(config.get("selector_params", {})),
            eta=float(config["selector_eta"]),
            combine_mode=str(config["selector_combine_mode"]),
        )
    return _SCORE_CACHE[key]


def get_selected_indices(config: dict[str, Any], user_id: str, version_id: str, ctm_key: str, dim: int) -> np.ndarray:
    cache_key = selector_cache_key(config, user_id, version_id, ctm_key, dim)
    if cache_key in _INDEX_CACHE:
        return _INDEX_CACHE[cache_key]

    G = int(config["G"])
    selector_type = str(config["selector_type"])
    if selector_type == "random":
        indices = baseline_random_indices(user_id, version_id, ctm_key, dim, G)
    elif selector_type == "chaos":
        indices = get_chaos_permutation(
            user_id,
            f"{ctm_key}::{version_id}",
            dim,
            str(config["selector_map_type"]),
            dict(config["selector_params"]),
        )[:G]
    elif selector_type == "confidence_chaos":
        rel = config.get("selector_reliability_array")
        if rel is None:
            raise ValueError("confidence_chaos selector missing reliability")
        indices = select_confidence_chaos_bits(
            user_id=user_id,
            ctm_seed=f"{ctm_key}::{version_id}",
            dim=dim,
            G=G,
            reliability=np.asarray(rel, dtype=np.float32),
            map_type=str(config["selector_map_type"]),
            params=dict(config["selector_params"]),
            eta=float(config["selector_eta"]),
            combine_mode=str(config["selector_combine_mode"]),
        )
    else:
        raise ValueError(f"unknown selector_type: {selector_type}")

    _INDEX_CACHE[cache_key] = indices.astype(np.int64, copy=False)
    return _INDEX_CACHE[cache_key]


def companion_selector(selector_name: str) -> dict[str, Any]:
    for spec in selector_specs():
        if spec["selector_name"] == selector_name:
            cfg = make_config(spec, f"__{selector_name}_companion__", "none")
            return cfg
    raise ValueError(f"unknown selector companion: {selector_name}")


def gate_cache_key(
    config: dict[str, Any],
    user_id: str,
    version_id: str,
    ctm_key: str,
    selected: np.ndarray,
    dim: int,
) -> tuple[Any, ...]:
    return (
        str(config["gate_type"]),
        str(config.get("gate_map_type") or ""),
        params_key(config.get("gate_params")),
        str(config.get("gate_reliability_mode") or ""),
        str(config.get("gate_mode") or ""),
        config.get("gate_strength"),
        config.get("gate_beta"),
        str(user_id),
        str(version_id),
        str(ctm_key),
        int(dim),
        selected.tobytes(),
    )


def get_gate(
    config: dict[str, Any],
    source: EmbeddingSource,
    user_id: str,
    version_id: str,
    ctm_key: str,
    selected: np.ndarray,
) -> np.ndarray:
    cache_key = gate_cache_key(config, user_id, version_id, ctm_key, selected, source.dim)
    if cache_key in _GATE_CACHE:
        return _GATE_CACHE[cache_key]

    gate_type = str(config["gate_type"])
    if gate_type == "none":
        gate = np.ones(int(selected.size), dtype=np.float32)
    elif gate_type == "chaos_gate":
        gate = build_chaos_gate(
            user_id=user_id,
            ctm_seed=f"{ctm_key}::{version_id}",
            dim=source.dim,
            selected_bits=selected,
            map_type=str(config["gate_map_type"]),
            params=dict(config["gate_params"]),
            gate_strength=float(config["gate_strength"]),
        )
    elif gate_type == "reliability_gate":
        rel = config.get("gate_reliability_array")
        if rel is None:
            raise ValueError("reliability_gate missing reliability")
        gate = build_reliability_gate(
            selected_bits=selected,
            reliability=np.asarray(rel, dtype=np.float32),
            gate_strength=float(config["gate_strength"]),
            mode=str(config["gate_mode"]),
        )
    elif gate_type == "hybrid_gate":
        rel = config.get("gate_reliability_array")
        if rel is None:
            raise ValueError("hybrid_gate missing reliability")
        gate = build_hybrid_gate(
            user_id=user_id,
            ctm_seed=f"{ctm_key}::{version_id}",
            dim=source.dim,
            selected_bits=selected,
            reliability=np.asarray(rel, dtype=np.float32),
            map_type=str(config["gate_map_type"]),
            params=dict(config["gate_params"]),
            gate_strength=float(config["gate_strength"]),
            beta=float(config["gate_beta"]),
            mode=str(config["gate_mode"]),
        )
    else:
        raise ValueError(f"unknown gate_type: {gate_type}")
    _GATE_CACHE[cache_key] = gate.astype(np.float32, copy=False)
    return _GATE_CACHE[cache_key]


def selected_powered_confidence(
    source: EmbeddingSource,
    config: dict[str, Any],
    sample_indices: int | np.ndarray,
    selected: np.ndarray,
    gate: np.ndarray,
) -> np.ndarray:
    one_dim = np.isscalar(sample_indices)
    indices = np.asarray([int(sample_indices)], dtype=np.int64) if one_dim else np.asarray(sample_indices, dtype=np.int64)
    if str(config["gate_type"]) == "none":
        selected_conf = source.normalized_confidence[np.ix_(indices, selected)]
    else:
        raw = source.raw_confidence[np.ix_(indices, selected)] * gate[None, :]
        selected_conf = mean_normalize_confidence(raw)
    powered = np.power(selected_conf, float(config["confidence_power"])).astype(np.float32, copy=False)
    return powered[0] if one_dim else powered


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
            mismatch = source.binary[tail] != enroll_bits[None, :]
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
        gate = get_gate(config, source, target_user, VERSION_ID, key, selected)
        enroll_bits = source.binary[enroll_index, selected]
        enroll_conf = selected_powered_confidence(source, config, enroll_index, selected, gate)

        if tail.size:
            tail_bits = source.binary[tail][:, selected]
            tail_conf = selected_powered_confidence(source, config, tail, selected, gate)
            unweighted_genuine.append(unweighted_distances(enroll_bits, tail_bits))
            weighted_genuine.append(weighted_distances(enroll_bits, enroll_conf, tail_bits, tail_conf))

            rev_selected = get_selected_indices(config, target_user, REVOCATION_VERSION_ID, key, source.dim)
            rev_gate = get_gate(config, source, target_user, REVOCATION_VERSION_ID, key, rev_selected)
            rev_tail_conf = selected_powered_confidence(source, config, tail, rev_selected, rev_gate)
            revocation_mated.append(
                weighted_distances(
                    enroll_bits,
                    enroll_conf,
                    source.binary[tail][:, rev_selected],
                    rev_tail_conf,
                )
            )

        if attack.size:
            attack_bits = source.binary[attack][:, selected]
            attack_conf = selected_powered_confidence(source, config, attack, selected, gate)
            unweighted_impostor.append(unweighted_distances(enroll_bits, attack_bits))
            weighted_impostor.append(weighted_distances(enroll_bits, enroll_conf, attack_bits, attack_conf))

            unknown_version = f"{VERSION_ID}::unknown"
            unknown_selected = get_selected_indices(config, target_user, unknown_version, unknown_key, source.dim)
            unknown_gate = get_gate(config, source, target_user, unknown_version, unknown_key, unknown_selected)
            unknown_attack_conf = selected_powered_confidence(source, config, attack, unknown_selected, unknown_gate)
            unknown_attack.append(
                weighted_distances(
                    enroll_bits,
                    enroll_conf,
                    source.binary[attack][:, unknown_selected],
                    unknown_attack_conf,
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


def selector_diagnostics(source: EmbeddingSource, config: dict[str, Any], setting: dict[str, Any]) -> dict[str, float]:
    key = (
        str(config["selector_name"]),
        str(setting["scope_label"]),
        str(setting["seed_prefix"]),
        tuple(int(item) for item in setting["ctm_seed_ids"]),
    )
    if key in _SELECTION_DIAG_CACHE:
        return _SELECTION_DIAG_CACHE[key]

    random_cfg = companion_selector("S0_random_selector")
    a_cfg = companion_selector("S1_A_best_selector")
    b_cfg = companion_selector("S2_B_best_selector")
    b_cfg["selector_reliability_array"] = source_reliability(source, "confidence_median")
    G = int(config["G"])
    overlap_random: list[float] = []
    overlap_a: list[float] = []
    overlap_b: list[float] = []
    seed_overlap_values: list[float] = []
    user_overlap_values: list[float] = []
    selected_conf_sum = 0.0
    selected_conf_sq_sum = 0.0
    selected_count = 0
    per_user_seed_indices: dict[str, list[np.ndarray]] = {user_id: [] for user_id in source.users}

    for seed_index in [int(item) for item in setting["ctm_seed_ids"]]:
        ctm_key = ctm_master_key(seed_index, str(setting["seed_prefix"]))
        per_seed_user_indices: list[np.ndarray] = []
        for user_id in source.users:
            selected = get_selected_indices(config, user_id, VERSION_ID, ctm_key, source.dim)
            overlap_random.append(mean_overlap(selected, get_selected_indices(random_cfg, user_id, VERSION_ID, ctm_key, source.dim), G))
            overlap_a.append(mean_overlap(selected, get_selected_indices(a_cfg, user_id, VERSION_ID, ctm_key, source.dim), G))
            overlap_b.append(mean_overlap(selected, get_selected_indices(b_cfg, user_id, VERSION_ID, ctm_key, source.dim), G))
            per_user_seed_indices[user_id].append(selected)
            per_seed_user_indices.append(selected)
            conf = source.normalized_confidence[:, selected]
            selected_conf_sum += float(np.sum(conf))
            selected_conf_sq_sum += float(np.sum(conf * conf))
            selected_count += int(conf.size)
        for i, left in enumerate(per_seed_user_indices[:-1]):
            for right in per_seed_user_indices[i + 1 :]:
                user_overlap_values.append(mean_overlap(left, right, G))

    for selected_by_seed in per_user_seed_indices.values():
        for i, left in enumerate(selected_by_seed[:-1]):
            for right in selected_by_seed[i + 1 :]:
                seed_overlap_values.append(mean_overlap(left, right, G))

    selected_conf_mean = selected_conf_sum / float(max(selected_count, 1))
    selected_conf_var = max(selected_conf_sq_sum / float(max(selected_count, 1)) - selected_conf_mean * selected_conf_mean, 0.0)
    out = {
        "selected_confidence_mean": float(selected_conf_mean),
        "selected_confidence_std": float(math.sqrt(selected_conf_var)),
        "selected_bit_overlap_with_random": float(mean(overlap_random)),
        "selected_bit_overlap_with_A_best": float(mean(overlap_a)),
        "selected_bit_overlap_with_B_best": float(mean(overlap_b)),
        "selected_bit_overlap_across_ctm_seeds": safe_mean(seed_overlap_values),
        "selected_bit_overlap_across_users": safe_mean(user_overlap_values),
    }
    _SELECTION_DIAG_CACHE[key] = out
    return out


def gate_diagnostics(source: EmbeddingSource, config: dict[str, Any], setting: dict[str, Any]) -> dict[str, float]:
    gate_values: list[np.ndarray] = []
    gated_sum = 0.0
    gated_sq_sum = 0.0
    gated_count = 0
    gate_autocorr: list[float] = []
    for seed_index in [int(item) for item in setting["ctm_seed_ids"]]:
        ctm_key = ctm_master_key(seed_index, str(setting["seed_prefix"]))
        for user_id in source.users:
            selected = get_selected_indices(config, user_id, VERSION_ID, ctm_key, source.dim)
            gate = get_gate(config, source, user_id, VERSION_ID, ctm_key, selected)
            gate_values.append(gate)
            gate_autocorr.append(autocorr_lag1(gate))
            if str(config["gate_type"]) == "none":
                gated = source.normalized_confidence[:, selected]
            else:
                gated = mean_normalize_confidence(source.raw_confidence[:, selected] * gate[None, :])
            gated_sum += float(np.sum(gated))
            gated_sq_sum += float(np.sum(gated * gated))
            gated_count += int(gated.size)
    gate_all = np.concatenate(gate_values).astype(np.float32, copy=False) if gate_values else np.ones(1, dtype=np.float32)
    gated_mean = gated_sum / float(max(gated_count, 1))
    gated_var = max(gated_sq_sum / float(max(gated_count, 1)) - gated_mean * gated_mean, 0.0)
    return {
        "gated_confidence_mean": float(gated_mean),
        "gated_confidence_std": float(math.sqrt(gated_var)),
        "gate_mean": float(np.mean(gate_all)),
        "gate_std": float(np.std(gate_all)),
        "gate_min": float(np.min(gate_all)),
        "gate_max": float(np.max(gate_all)),
        "gate_autocorr_lag1": float(mean(gate_autocorr)) if gate_autocorr else 0.0,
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
    selector_diag = selector_diagnostics(source, config, setting)
    gate_diag = gate_diagnostics(source, config, setting)
    selector_params = dict(config.get("selector_params", {}))
    gate_params = dict(config.get("gate_params", {}))
    row: dict[str, Any] = {
        "group_name": str(config["group_name"]),
        "eval_scope": str(setting["eval_scope"]),
        "eval_scope_group": str(setting["eval_scope_group"]),
        "scope_label": str(setting["scope_label"]),
        "setting_key": f"{setting['eval_scope']}::{setting['scope_label']}::{seed_prefix}::{seed_ids_to_string(seed_ids)}",
        "base_embedding_name": source.name,
        "base_embedding_path": str(source.path),
        "selector_name": str(config["selector_name"]),
        "selector_type": str(config["selector_type"]),
        "selector_map_type": str(config.get("selector_map_type") or ""),
        "selector_order": selector_params.get("order"),
        "selector_burn_in": selector_params.get("burn_in"),
        "selector_reliability_mode": str(config.get("selector_reliability_mode") or ""),
        "selector_combine_mode": str(config.get("selector_combine_mode") or ""),
        "selector_eta": config.get("selector_eta"),
        "gate_type": str(config["gate_type"]),
        "gate_map_type": str(config.get("gate_map_type") or ""),
        "gate_order": gate_params.get("order"),
        "gate_burn_in": gate_params.get("burn_in"),
        "gate_reliability_mode": str(config.get("gate_reliability_mode") or ""),
        "gate_mode": str(config.get("gate_mode") or ""),
        "gate_strength": config.get("gate_strength"),
        "gate_beta": config.get("gate_beta"),
        "G": int(config["G"]),
        "confidence_power": float(config["confidence_power"]),
        "num_ctm_seeds": int(len(seed_ids)),
        "ctm_seed_offset": int(setting["ctm_seed_offset"]),
        "ctm_seed_ids": seed_ids_to_string(seed_ids),
        "seed_prefix": seed_prefix,
        "status": str(config.get("status", "ok")),
        "notes": str(config.get("notes", "")),
        "base_confidence_mean": float(np.mean(source.raw_confidence)),
        "base_confidence_std": float(np.std(source.raw_confidence)),
        "delta_stolen_vs_random_same_scope": math.nan,
        "delta_stolen_vs_A_best_same_scope": math.nan,
        "delta_stolen_vs_B_best_same_scope": math.nan,
        "delta_unknown_vs_B_best_same_scope": math.nan,
        "delta_revocation_vs_B_best_same_scope": math.nan,
        "pass_stolen_improve_vs_random": False,
        "pass_stolen_improve_vs_A_best": False,
        "pass_stolen_improve_vs_B_best": False,
        "pass_unknown_no_degrade": False,
        "pass_revocation_no_degrade": False,
        "pass_unweighted_unchanged": False,
        "pass_full1024_unchanged": False,
        "pass_overall": False,
    }
    row.update(full_metrics)
    row.update(aggregate)
    row.update(selector_diag)
    row.update(gate_diag)
    return row


def same_scope_key(row: dict[str, Any]) -> tuple[str, str]:
    return (str(row["base_embedding_name"]), str(row["setting_key"]))


def no_gate_group(selector_name: str) -> str:
    prefix = selector_name.split("_")[0]
    return f"C0_{prefix}_no_gate_baseline"


def add_deltas_and_pass_flags(rows: list[dict[str, Any]]) -> None:
    random_by_scope: dict[tuple[str, str], dict[str, Any]] = {}
    a_best_by_scope: dict[tuple[str, str], dict[str, Any]] = {}
    b_best_by_scope: dict[tuple[str, str], dict[str, Any]] = {}
    selector_baseline_by_scope: dict[tuple[str, str, str], dict[str, Any]] = {}

    for row in rows:
        key = same_scope_key(row)
        if row["group_name"] == "C0_S0_no_gate_baseline":
            random_by_scope[key] = row
        if row["group_name"] == "C0_S1_no_gate_baseline":
            a_best_by_scope[key] = row
        if row["group_name"] == "C0_S2_no_gate_baseline":
            b_best_by_scope[key] = row
        if row["gate_type"] == "none":
            selector_baseline_by_scope[(row["base_embedding_name"], row["selector_name"], row["setting_key"])] = row

    for row in rows:
        key = same_scope_key(row)
        random_row = random_by_scope[key]
        a_row = a_best_by_scope[key]
        b_row = b_best_by_scope[key]
        base_row = selector_baseline_by_scope[(row["base_embedding_name"], row["selector_name"], row["setting_key"])]
        row["delta_stolen_vs_random_same_scope"] = float(row["stolen_key_eer"] - random_row["stolen_key_eer"])
        row["delta_stolen_vs_A_best_same_scope"] = float(row["stolen_key_eer"] - a_row["stolen_key_eer"])
        row["delta_stolen_vs_B_best_same_scope"] = float(row["stolen_key_eer"] - b_row["stolen_key_eer"])
        row["delta_unknown_vs_B_best_same_scope"] = float(row["unknown_key_eer"] - b_row["unknown_key_eer"])
        row["delta_revocation_vs_B_best_same_scope"] = float(
            row["revocation_unlinkability"] - b_row["revocation_unlinkability"]
        )
        unknown_ok = float(row["unknown_key_eer"]) <= UNKNOWN_WARN_LIMIT
        rev_ok = float(row["revocation_unlinkability"]) >= REVOCATION_MIN
        unweighted_same = abs(float(row["ctm_unweighted_eer"]) - float(base_row["ctm_unweighted_eer"])) <= UNCHANGED_TOL
        full_same = abs(float(row["full1024_eer"]) - float(b_row["full1024_eer"])) <= UNCHANGED_TOL
        candidate = str(row["selector_name"]) == "S2_B_best_selector" and str(row["gate_type"]) not in {"none", "reliability_gate"}
        row["pass_stolen_improve_vs_random"] = bool(float(row["stolen_key_eer"]) < float(random_row["stolen_key_eer"]))
        row["pass_stolen_improve_vs_A_best"] = bool(float(row["stolen_key_eer"]) < float(a_row["stolen_key_eer"]))
        row["pass_stolen_improve_vs_B_best"] = bool(float(row["stolen_key_eer"]) < float(b_row["stolen_key_eer"]))
        row["pass_unknown_no_degrade"] = bool(unknown_ok)
        row["pass_revocation_no_degrade"] = bool(rev_ok)
        row["pass_unweighted_unchanged"] = bool(unweighted_same)
        row["pass_full1024_unchanged"] = bool(full_same)
        row["pass_overall"] = bool(
            candidate
            and row["pass_stolen_improve_vs_B_best"]
            and unknown_ok
            and rev_ok
            and unweighted_same
            and full_same
        )


def safe_std(values: list[float]) -> float:
    return float(pstdev(values)) if len(values) > 1 else 0.0


def aggregate_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}

    def add(row: dict[str, Any], group_name: str) -> None:
        key = (
            row["selector_name"],
            row["gate_type"],
            row.get("gate_mode") or "",
            row.get("gate_reliability_mode") or "",
            row.get("gate_strength"),
            row.get("gate_beta"),
            row.get("confidence_power"),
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
        unweighted = [float(row["ctm_unweighted_eer"]) for row in items]
        full = [float(row["full1024_eer"]) for row in items]
        gate_mean = [float(row["gate_mean"]) for row in items]
        gate_std = [float(row["gate_std"]) for row in items]
        gate_min = [float(row["gate_min"]) for row in items]
        gate_max = [float(row["gate_max"]) for row in items]
        delta_b = [float(row["delta_stolen_vs_B_best_same_scope"]) for row in items]
        delta_unknown = [float(row["delta_unknown_vs_B_best_same_scope"]) for row in items]
        delta_rev = [float(row["delta_revocation_vs_B_best_same_scope"]) for row in items]
        output.append(
            {
                "selector_name": key[0],
                "gate_type": key[1],
                "gate_mode": key[2],
                "gate_reliability_mode": key[3],
                "gate_strength": key[4],
                "gate_beta": key[5],
                "confidence_power": key[6],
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
                "ctm_unweighted_eer_mean": float(mean(unweighted)),
                "ctm_unweighted_eer_std": safe_std(unweighted),
                "full1024_eer_mean": float(mean(full)),
                "full1024_eer_std": safe_std(full),
                "gate_mean": float(mean(gate_mean)),
                "gate_std": float(mean(gate_std)),
                "gate_min": float(min(gate_min)),
                "gate_max": float(max(gate_max)),
                "pass_stolen_improve_vs_B_best_rate": float(mean(float(row["pass_stolen_improve_vs_B_best"]) for row in items)),
                "pass_unknown_no_degrade_rate": float(mean(float(row["pass_unknown_no_degrade"]) for row in items)),
                "pass_revocation_no_degrade_rate": float(mean(float(row["pass_revocation_no_degrade"]) for row in items)),
                "pass_overall_rate": float(mean(float(row["pass_overall"]) for row in items)),
                "delta_stolen_vs_B_best_mean": float(mean(delta_b)),
                "delta_unknown_vs_B_best_mean": float(mean(delta_unknown)),
                "delta_revocation_vs_B_best_mean": float(mean(delta_rev)),
            }
        )
    return output


def row_brief(row: dict[str, Any]) -> dict[str, Any]:
    keys = [
        "group_name",
        "eval_scope",
        "scope_label",
        "selector_name",
        "gate_type",
        "gate_mode",
        "gate_reliability_mode",
        "gate_strength",
        "gate_beta",
        "confidence_power",
        "stolen_key_eer",
        "unknown_key_eer",
        "revocation_unlinkability",
        "delta_stolen_vs_B_best_same_scope",
        "pass_overall",
    ]
    return {key: row.get(key) for key in keys}


def aggregate_lookup(aggregate: list[dict[str, Any]]) -> dict[tuple[Any, ...], dict[str, Any]]:
    return {
        (
            row["selector_name"],
            row["gate_type"],
            row.get("gate_mode") or "",
            row.get("gate_reliability_mode") or "",
            row.get("gate_strength"),
            row.get("gate_beta"),
            row.get("confidence_power"),
            row["eval_scope_group"],
        ): row
        for row in aggregate
    }


def matching_large_row(lookup: dict[tuple[Any, ...], dict[str, Any]], row: dict[str, Any]) -> dict[str, Any] | None:
    return lookup.get(
        (
            row["selector_name"],
            row["gate_type"],
            row.get("gate_mode") or "",
            row.get("gate_reliability_mode") or "",
            row.get("gate_strength"),
            row.get("gate_beta"),
            row.get("confidence_power"),
            "large_seed",
        )
    )


def top_aggregate_rows(
    aggregate: list[dict[str, Any]],
    gate_type: str | None = None,
    selector_name: str | None = None,
    scope_group: str = "core_window",
    limit: int = 10,
) -> list[dict[str, Any]]:
    candidates = [
        row
        for row in aggregate
        if row["eval_scope_group"] == scope_group
        and (gate_type is None or row["gate_type"] == gate_type)
        and (selector_name is None or row["selector_name"] == selector_name)
    ]
    return sorted(candidates, key=lambda row: float(row["stolen_key_eer_mean"]))[:limit]


def baseline_reproduction(aggregate: list[dict[str, Any]]) -> dict[str, Any]:
    lookup = aggregate_lookup(aggregate)
    random_core = lookup[("S0_random_selector", "none", "", "", None, None, DEFAULT_CONFIDENCE_POWER, "core_window")]
    a_core = lookup[("S1_A_best_selector", "none", "", "", None, None, DEFAULT_CONFIDENCE_POWER, "core_window")]
    b_core = lookup[("S2_B_best_selector", "none", "", "", None, None, DEFAULT_CONFIDENCE_POWER, "core_window")]
    b_large = lookup[("S2_B_best_selector", "none", "", "", None, None, DEFAULT_CONFIDENCE_POWER, "large_seed")]
    return {
        "random_no_gate_core": random_core,
        "A_best_no_gate_core": a_core,
        "B_best_no_gate_core": b_core,
        "B_best_no_gate_large_30": b_large,
        "B_best_core_delta_reference": float(b_core["stolen_key_eer_mean"] - B_BEST_CORE_MEAN),
        "B_best_large_delta_reference": float(b_large["stolen_key_eer_mean"] - B_BEST_LARGE30),
        "status": "ok"
        if abs(float(b_core["stolen_key_eer_mean"]) - B_BEST_CORE_MEAN) <= 0.002
        and abs(float(b_large["stolen_key_eer_mean"]) - B_BEST_LARGE30) <= 0.002
        else "check_baseline_shift",
    }


def guardrail_ok(core_row: dict[str, Any], large_row: dict[str, Any] | None) -> bool:
    if large_row is None:
        return False
    return bool(
        float(core_row["stolen_key_eer_mean"]) < B_BEST_CORE_MEAN
        and float(large_row["stolen_key_eer_mean"]) < B_BEST_LARGE30
        and float(core_row["unknown_key_eer_mean"]) <= UNKNOWN_WARN_LIMIT
        and float(large_row["unknown_key_eer_mean"]) <= UNKNOWN_WARN_LIMIT
        and float(core_row["revocation_unlinkability_mean"]) >= REVOCATION_MIN
        and float(large_row["revocation_unlinkability_mean"]) >= REVOCATION_MIN
    )


def build_c_vs_b_best(aggregate: list[dict[str, Any]]) -> dict[str, Any]:
    lookup = aggregate_lookup(aggregate)
    b_core = lookup[("S2_B_best_selector", "none", "", "", None, None, DEFAULT_CONFIDENCE_POWER, "core_window")]
    b_large = lookup[("S2_B_best_selector", "none", "", "", None, None, DEFAULT_CONFIDENCE_POWER, "large_seed")]
    s2_core_candidates = [
        row
        for row in aggregate
        if row["selector_name"] == "S2_B_best_selector"
        and row["eval_scope_group"] == "core_window"
        and row["gate_type"] != "none"
    ]
    raw_best = min(s2_core_candidates, key=lambda row: float(row["stolen_key_eer_mean"])) if s2_core_candidates else None
    guardrail_candidates: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for row in s2_core_candidates:
        large = matching_large_row(lookup, row)
        if guardrail_ok(row, large):
            guardrail_candidates.append((row, large))
    if guardrail_candidates:
        best_core, best_large = min(guardrail_candidates, key=lambda pair: float(pair[0]["stolen_key_eer_mean"]))
    else:
        best_core, best_large = None, None
    return {
        "B_best_core_reference": B_BEST_CORE_MEAN,
        "B_best_large30_reference": B_BEST_LARGE30,
        "B_best_no_gate_core": b_core,
        "B_best_no_gate_large_30": b_large,
        "raw_best_S2_gate_core": raw_best,
        "raw_best_S2_gate_large_30": None if raw_best is None else matching_large_row(lookup, raw_best),
        "best_guardrail_C_core": best_core,
        "best_guardrail_C_large_30": best_large,
        "guardrail_candidate_count": len(guardrail_candidates),
        "C_beats_B_best": bool(best_core is not None and best_large is not None),
        "strong_C_candidate": bool(best_core is not None and float(best_core["stolen_key_eer_mean"]) < STRONG_C_EER),
        "very_strong_C_candidate": bool(best_core is not None and float(best_core["stolen_key_eer_mean"]) < VERY_STRONG_C_EER),
    }


def best_by_selector(aggregate: list[dict[str, Any]]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for selector_name in sorted({str(row["selector_name"]) for row in aggregate}):
        candidates = [
            row
            for row in aggregate
            if row["selector_name"] == selector_name
            and row["eval_scope_group"] == "core_window"
            and row["gate_type"] != "none"
        ]
        output[selector_name] = None if not candidates else min(candidates, key=lambda row: float(row["stolen_key_eer_mean"]))
    return output


def best_by_gate_type(aggregate: list[dict[str, Any]]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for gate_type in sorted({str(row["gate_type"]) for row in aggregate if row["gate_type"] != "none"}):
        candidates = [row for row in aggregate if row["gate_type"] == gate_type and row["eval_scope_group"] == "core_window"]
        output[gate_type] = min(candidates, key=lambda row: float(row["stolen_key_eer_mean"]))
    return output


def build_gate_diagnostics(aggregate: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for gate_type in ("chaos_gate", "reliability_gate", "hybrid_gate"):
        rows = [row for row in aggregate if row["gate_type"] == gate_type and row["eval_scope_group"] == "core_window"]
        if not rows:
            out[gate_type] = {"available": False}
            continue
        best = min(rows, key=lambda row: float(row["stolen_key_eer_mean"]))
        s2_rows = [row for row in rows if row["selector_name"] == "S2_B_best_selector"]
        s2_best = min(s2_rows, key=lambda row: float(row["stolen_key_eer_mean"])) if s2_rows else None
        out[gate_type] = {
            "available": True,
            "best_overall_core": best,
            "best_S2_core": s2_best,
            "best_S2_unknown_warning": None if s2_best is None else float(s2_best["unknown_key_eer_mean"]) > UNKNOWN_WARN_LIMIT,
            "best_S2_revocation_ok": None if s2_best is None else float(s2_best["revocation_unlinkability_mean"]) >= REVOCATION_MIN,
        }
    return out


def build_summary(rows: list[dict[str, Any]], aggregate: list[dict[str, Any]], input_embeddings: list[dict[str, str]]) -> dict[str, Any]:
    repro = baseline_reproduction(aggregate)
    c_vs_b = build_c_vs_b_best(aggregate)
    gate_diag = build_gate_diagnostics(aggregate)
    best_gate_types = best_by_gate_type(aggregate)
    best_selectors = best_by_selector(aggregate)
    lookup = aggregate_lookup(aggregate)
    best_overall = min(
        [row for row in aggregate if row["eval_scope_group"] == "core_window" and row["gate_type"] != "none"],
        key=lambda row: float(row["stolen_key_eer_mean"]),
    )
    s0_s1_full_skipped = not any(
        row["selector_name"] in {"S0_random_selector", "S1_A_best_selector"} and row["gate_type"] == "reliability_gate"
        for row in aggregate
    )
    best_guard = c_vs_b.get("best_guardrail_C_core")
    recommend_c = bool(c_vs_b["C_beats_B_best"])
    if best_guard is not None:
        best_gate_type = best_guard["gate_type"]
        best_strength = best_guard.get("gate_strength")
        best_beta = best_guard.get("gate_beta")
    else:
        best_gate_type = best_overall["gate_type"]
        best_strength = best_overall.get("gate_strength")
        best_beta = best_overall.get("gate_beta")

    def gate_improves_selector(gate_type: str, selector_name: str) -> bool:
        baseline = lookup[(selector_name, "none", "", "", None, None, DEFAULT_CONFIDENCE_POWER, "core_window")]
        return any(
            row["gate_type"] == gate_type
            and row["selector_name"] == selector_name
            and row["eval_scope_group"] == "core_window"
            and float(row["stolen_key_eer_mean"]) < float(baseline["stolen_key_eer_mean"])
            for row in aggregate
        )

    key_findings = {
        "1_random_A_best_B_best_no_gate_reproduced": repro,
        "2_chaos_gate_improves_random_A_best_B_best": {
            "random": gate_improves_selector("chaos_gate", "S0_random_selector"),
            "A_best": gate_improves_selector("chaos_gate", "S1_A_best_selector"),
            "B_best": gate_improves_selector("chaos_gate", "S2_B_best_selector"),
        },
        "3_reliability_gate_effective_and_guardrails": gate_diag.get("reliability_gate"),
        "4_hybrid_gate_better_than_B_best": bool(c_vs_b["C_beats_B_best"]),
        "5_best_gate_type": best_gate_type,
        "6_best_gate_strength": best_strength,
        "7_best_beta": best_beta,
        "8_any_core_mean_below_0_0725": any(
            row["eval_scope_group"] == "core_window" and float(row["stolen_key_eer_mean"]) < STRONG_C_EER for row in aggregate
        ),
        "9_any_core_mean_below_0_0715_and_guardrails": bool(c_vs_b["very_strong_C_candidate"]),
        "10_C_more_worthy_than_B_as_main_scheme": bool(recommend_c),
        "11_if_C_not_better_current_main_scheme_is_B_best_confidence_aware_chaos_selector": not recommend_c,
        "12_continue_trainable_chaos_residual_block": bool(c_vs_b["very_strong_C_candidate"]),
    }
    if recommend_c:
        recommendation = (
            "C has a guardrail-passing S2 gate that improves both core_window and large_30 over B-best. "
            "Use that C candidate as the next main CTM-chaotic candidate."
        )
    else:
        recommendation = (
            "C did not produce a guardrail-passing improvement over B-best. Keep B-best as the current main "
            "scheme: iter2 confidence-aware Chebyshev selector with confidence_median/rank_fusion eta=0.05."
        )
    return {
        "config": {
            "mode": "confidence gate only",
            "raw_embedding_modified": False,
            "raw_binary_modified": False,
            "selected_bits_main_logic_modified": False,
            "training": False,
            "KC_NCT": False,
            "G": G_BITS,
            "confidence_power_default": DEFAULT_CONFIDENCE_POWER,
            "seed_prefix": "stability",
            "C4_gate_power_sensitivity": "skipped; base C grid is already large and C4 should be rerun only for final shortlisted C1/C3 candidates.",
            "auxiliary_selector_grid": (
                "S2_B_best_selector ran complete C0/C1/C2/C3. S0_random_selector and S1_A_best_selector "
                "ran C0/C1 plus a small confidence_median C3 diagnostic set; use --full-aux to run their full C2/C3 grids."
                if s0_s1_full_skipped
                else "S0/S1/S2 all ran complete C0/C1/C2/C3 because --full-aux was used."
            ),
            "B_best_reference": {
                "core_mean_stolen_key_eer": B_BEST_CORE_MEAN,
                "large30_stolen_key_eer": B_BEST_LARGE30,
                "unknown_key_mean": B_BEST_UNKNOWN_MEAN,
                "revocation_unlinkability_mean": B_BEST_REVOCATION_MEAN,
            },
            "source_B_summary": str(B_ROOT / "results" / "ctm_chaotic_B_summary.json"),
        },
        "input_embeddings": input_embeddings,
        "baseline_reproduction": repro,
        "rows": rows,
        "aggregate": aggregate,
        "best_by_selector": best_selectors,
        "best_by_gate_type": best_gate_types,
        "best_overall": best_overall,
        "C_vs_B_best": c_vs_b,
        "gate_diagnostics": gate_diag,
        "decision_flags": {
            "C_beats_B_best": bool(c_vs_b["C_beats_B_best"]),
            "strong_C_candidate": bool(c_vs_b["strong_C_candidate"]),
            "very_strong_C_candidate": bool(c_vs_b["very_strong_C_candidate"]),
            "recommend_C_as_main_scheme": bool(recommend_c),
            "keep_B_best_as_main_scheme": bool(not recommend_c),
            "C4_skipped": True,
            "S0_S1_full_C2_C3_skipped": bool(s0_s1_full_skipped),
        },
        "key_findings": key_findings,
        "recommendation": recommendation,
    }


def write_config_payload(input_embeddings: list[dict[str, str]], configs: list[dict[str, Any]], settings: list[dict[str, Any]]) -> None:
    payload = {
        "mode_line": "CTM-CHAOTIC-C MODE: confidence gate only; raw embedding and raw binary will not be modified.",
        "input_embeddings": input_embeddings,
        "num_configs": len(configs),
        "configs": [{key: value for key, value in config.items() if key not in {"selector_reliability_array", "gate_reliability_array"}} for config in configs],
        "settings": settings,
        "forbidden": [
            "training",
            "raw embedding modification",
            "raw binary modification",
            "KC-NCT",
            "KeyEncoder",
            "NeuralChaosBlock",
            "trainable chaos block",
            "old result overwrite",
            "confidence-only top-G as main scheme",
        ],
        "notes": [
            "No-gate baselines use the B-compatible full-vector mean-normalized confidence to reproduce B.",
            "Real C gates multiply selected abs(raw_embedding) confidence, then mean-normalize per sample over selected bits.",
            "C4 power sensitivity is skipped in this run and recorded in the summary JSON.",
        ],
    }
    write_json_no_overwrite(payload, CONFIG_JSON)


def collect_file_list() -> list[str]:
    return [str(path) for path in sorted(ROOT.rglob("*")) if path.is_file() and "__pycache__" not in path.parts]


def print_config_line(row: dict[str, Any], prefix: str = "  ") -> None:
    print(
        f"{prefix}{row.get('selector_name')}/{row.get('gate_type')}"
        f"/mode={row.get('gate_mode') or '-'} rel={row.get('gate_reliability_mode') or '-'} "
        f"g={row.get('gate_strength') or '-'} beta={row.get('gate_beta') or '-'} "
        f"core_mean={row.get('stolen_key_eer_mean', row.get('stolen_key_eer')):.6f} "
        f"unknown={row.get('unknown_key_eer_mean', row.get('unknown_key_eer', math.nan)):.6f} "
        f"rev={row.get('revocation_unlinkability_mean', row.get('revocation_unlinkability', math.nan)):.6f} "
        f"delta_B={row.get('delta_stolen_vs_B_best_mean', row.get('delta_stolen_vs_B_best_same_scope', math.nan)):.6f}"
    )


def print_final_report(summary: dict[str, Any]) -> None:
    print("\n新增文件列表:")
    for path in collect_file_list():
        print(f"  {path}")

    repro = summary["baseline_reproduction"]
    print("\nrandom / A-best / B-best no-gate 复现结果:")
    print(f"  random core_mean={repro['random_no_gate_core']['stolen_key_eer_mean']:.6f}")
    print(f"  A-best core_mean={repro['A_best_no_gate_core']['stolen_key_eer_mean']:.6f}")
    print(
        f"  B-best core_mean={repro['B_best_no_gate_core']['stolen_key_eer_mean']:.6f} "
        f"large_30={repro['B_best_no_gate_large_30']['stolen_key_eer_mean']:.6f}"
    )

    print("\nC1 chaos gate top 配置:")
    for row in top_aggregate_rows(summary["aggregate"], gate_type="chaos_gate", selector_name="S2_B_best_selector", limit=5):
        print_config_line(row)

    print("\nC2 reliability gate top 配置:")
    for row in top_aggregate_rows(summary["aggregate"], gate_type="reliability_gate", selector_name="S2_B_best_selector", limit=5):
        print_config_line(row)

    print("\nC3 hybrid gate top 配置:")
    for row in top_aggregate_rows(summary["aggregate"], gate_type="hybrid_gate", selector_name="S2_B_best_selector", limit=5):
        print_config_line(row)

    c_vs_b = summary["C_vs_B_best"]
    print("\nC-best vs B-best 对比:")
    raw = c_vs_b.get("raw_best_S2_gate_core")
    guard = c_vs_b.get("best_guardrail_C_core")
    if raw:
        print_config_line(raw, prefix="  raw best: ")
    if guard:
        print_config_line(guard, prefix="  guardrail best: ")
    else:
        print("  guardrail best: none")
    print(
        f"  B reference core={c_vs_b['B_best_core_reference']:.6f} "
        f"large_30={c_vs_b['B_best_large30_reference']:.6f}"
    )

    flags = summary["decision_flags"]
    print("\n判定:")
    print(f"  是否有配置超过 B-best: {flags['C_beats_B_best']}")
    print(f"  是否有配置低于 0.0725: {summary['key_findings']['8_any_core_mean_below_0_0725']}")
    stable = bool(
        c_vs_b.get("best_guardrail_C_core") is not None
        or (
            c_vs_b.get("raw_best_S2_gate_core") is not None
            and float(c_vs_b["raw_best_S2_gate_core"]["unknown_key_eer_mean"]) <= UNKNOWN_WARN_LIMIT
            and float(c_vs_b["raw_best_S2_gate_core"]["revocation_unlinkability_mean"]) >= REVOCATION_MIN
        )
    )
    print(f"  unknown/revocation 是否稳定: {stable}")
    print(f"  是否建议替换 B-best: {flags['recommend_C_as_main_scheme']}")
    print(f"  C4 power sensitivity: skipped")
    print(f"  一句话结论: {summary['recommendation']}")


def parse_max_rows() -> int | None:
    if "--max-rows" not in sys.argv:
        return None
    idx = sys.argv.index("--max-rows")
    if idx + 1 >= len(sys.argv):
        raise ValueError("--max-rows requires an integer")
    return int(sys.argv[idx + 1])


def main() -> None:
    print(
        "CTM-CHAOTIC-C MODE: confidence gate only; raw embedding and raw binary will not be modified.",
        flush=True,
    )
    if "--report-only" in sys.argv:
        with open(SUMMARY_JSON, "r", encoding="utf-8") as handle:
            print_final_report(json.load(handle))
        return

    ensure_dirs()
    input_embeddings = resolve_input_embeddings()
    sources = {item["name"]: load_embedding_source(item["name"], Path(item["path"])) for item in input_embeddings}
    configs = make_fixed_configs(full_aux_selectors=("--full-aux" in sys.argv))
    attach_reliabilities(sources, configs)
    settings = make_stability_settings(configs)
    if "--smoke" not in sys.argv:
        write_config_payload(input_embeddings, configs, settings)

    full_metrics = {name: compute_full1024_metrics(source) for name, source in sources.items()}
    rows: list[dict[str, Any]] = []
    total_rows = sum(1 for setting in settings for config in configs if config["group_name"] in set(setting["groups"]))
    max_rows = parse_max_rows()
    if max_rows is not None:
        total_rows = min(total_rows, max_rows)
    done = 0
    print(f"C_rows={total_rows} configs={len(configs)} settings={len(settings)}", flush=True)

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
                f"  [{done:04d}/{total_rows}] {row['group_name']} {row['scope_label']} "
                f"stolen={row['stolen_key_eer']:.6f} unknown={row['unknown_key_eer']:.6f} "
                f"rev={row['revocation_unlinkability']:.6f}",
                flush=True,
            )
            if max_rows is not None and done >= max_rows:
                stop = True
                break
        if stop:
            break

    if "--smoke" in sys.argv:
        print("\nsmoke run completed; outputs not written.", flush=True)
        return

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

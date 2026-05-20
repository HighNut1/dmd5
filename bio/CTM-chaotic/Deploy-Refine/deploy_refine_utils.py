from __future__ import annotations

import csv
import importlib.util
import io
import json
import math
import pickle
import sys
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np

from confidence_selector_utils import select_confidence_only_bits
from fixed_rankfusion_utils import FIX_MODE_STABLE_FIXED_RANK, fixed_rankfusion_diagnostics, select_confidence_chaos_bits
from reliability_metrics_utils import normalize_reliability
from selector_analysis_utils import (
    overlap_mean,
    seed_ids_to_string,
    selected_index_stats,
    selected_quality_summary,
    selection_frequency,
)


def assert_inside_root(root: Path, path: Path) -> None:
    root_resolved = Path(root).resolve()
    path_resolved = Path(path).resolve()
    if path_resolved != root_resolved and root_resolved not in path_resolved.parents:
        raise RuntimeError(f"refusing to write outside {root_resolved}: {path_resolved}")


def ensure_dirs(root: Path, *paths: Path) -> None:
    for path in paths:
        assert_inside_root(root, path)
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


def write_json(root: Path, path: Path, payload: Any) -> None:
    assert_inside_root(root, path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_safe(payload), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_csv(root: Path, path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    assert_inside_root(root, path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_text(root: Path, path: Path, text: str) -> None:
    assert_inside_root(root, path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def load_pickle(root: Path, path: Path) -> Any:
    assert_inside_root(root, path)
    if not path.exists():
        return None
    with path.open("rb") as handle:
        return pickle.load(handle)


def save_pickle(root: Path, path: Path, payload: Any) -> None:
    assert_inside_root(root, path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        pickle.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)


def read_csv_rows(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def safe_mean(values: list[float]) -> float:
    arr = np.asarray(values, dtype=np.float64)
    return math.nan if arr.size == 0 else float(np.mean(arr))


def safe_std(values: list[float]) -> float:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size <= 1:
        return 0.0
    return float(np.std(arr))


def safe_quantile(values: list[float], q: float) -> float:
    arr = np.asarray(values, dtype=np.float64)
    return math.nan if arr.size == 0 else float(np.quantile(arr, float(q)))


def summarize_distribution(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {
            "mean": math.nan,
            "std": math.nan,
            "min": math.nan,
            "max": math.nan,
            "median": math.nan,
            "p10": math.nan,
            "p25": math.nan,
            "p75": math.nan,
            "p90": math.nan,
        }
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)) if arr.size > 1 else 0.0,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "median": float(np.median(arr)),
        "p10": float(np.quantile(arr, 0.10)),
        "p25": float(np.quantile(arr, 0.25)),
        "p75": float(np.quantile(arr, 0.75)),
        "p90": float(np.quantile(arr, 0.90)),
    }


def percentile_against_controls(reference_score: float, control_scores: list[float]) -> float:
    arr = np.asarray(control_scores, dtype=np.float64)
    if arr.size == 0:
        return math.nan
    return float(np.mean(arr >= float(reference_score)))


def list_files(root: Path) -> list[str]:
    output: list[str] = []
    for item in sorted(Path(root).rglob("*")):
        if item.is_dir() or "__pycache__" in item.parts:
            continue
        output.append(str(item))
    return output


def _sample_impostor_pairs(user_ids: np.ndarray, max_impostor_pairs: int, sample_seed: int) -> np.ndarray:
    n = int(user_ids.shape[0])
    if max_impostor_pairs <= 0 or n <= 1:
        return np.zeros((0, 2), dtype=np.int64)

    rng = np.random.default_rng(int(sample_seed))
    pairs: set[tuple[int, int]] = set()
    attempts = 0
    max_attempts = max(max_impostor_pairs * 20, 5000)
    while len(pairs) < max_impostor_pairs and attempts < max_attempts:
        left = int(rng.integers(0, n))
        right = int(rng.integers(0, n - 1))
        if right >= left:
            right += 1
        if str(user_ids[left]) == str(user_ids[right]):
            attempts += 1
            continue
        a, b = (left, right) if left < right else (right, left)
        pairs.add((a, b))
        attempts += 1
    if not pairs:
        return np.zeros((0, 2), dtype=np.int64)
    return np.asarray(sorted(pairs), dtype=np.int64)


def _compute_genuine_flip_rates(
    binary: np.ndarray,
    grouped: dict[str, list[int]],
    max_pairs_per_user: int | None,
    sample_seed: int,
) -> tuple[np.ndarray, int]:
    rng = np.random.default_rng(int(sample_seed))
    dim = int(binary.shape[1])
    diff_sum = np.zeros(dim, dtype=np.float64)
    pair_count = 0

    for user_id in sorted(grouped):
        indices = np.asarray(grouped[user_id], dtype=np.int64)
        if indices.size < 2:
            continue
        all_pairs = list(combinations(indices.tolist(), 2))
        if max_pairs_per_user is not None and len(all_pairs) > int(max_pairs_per_user):
            chosen = rng.choice(len(all_pairs), size=int(max_pairs_per_user), replace=False)
            pairs = [all_pairs[int(i)] for i in np.sort(chosen)]
        else:
            pairs = all_pairs
        if not pairs:
            continue
        left = np.asarray([pair[0] for pair in pairs], dtype=np.int64)
        right = np.asarray([pair[1] for pair in pairs], dtype=np.int64)
        diff_sum += np.sum(binary[left] != binary[right], axis=0, dtype=np.float64)
        pair_count += int(left.size)

    if pair_count == 0:
        return np.zeros(dim, dtype=np.float64), 0
    return diff_sum / float(pair_count), int(pair_count)


def _compute_impostor_diff_rates(
    binary: np.ndarray,
    user_ids: np.ndarray,
    max_impostor_pairs: int,
    sample_seed: int,
    batch_size: int = 4096,
) -> tuple[np.ndarray, int]:
    pairs = _sample_impostor_pairs(user_ids, max_impostor_pairs=max_impostor_pairs, sample_seed=sample_seed)
    dim = int(binary.shape[1])
    if pairs.size == 0:
        return np.zeros(dim, dtype=np.float64), 0

    diff_sum = np.zeros(dim, dtype=np.float64)
    for start in range(0, int(pairs.shape[0]), int(batch_size)):
        batch = pairs[start : start + int(batch_size)]
        diff_sum += np.sum(binary[batch[:, 0]] != binary[batch[:, 1]], axis=0, dtype=np.float64)
    return diff_sum / float(pairs.shape[0]), int(pairs.shape[0])


def compute_bit_quality_profile(
    source: Any,
    dataset_name: str,
    max_genuine_pairs_per_user: int | None = None,
    max_impostor_pairs: int = 200000,
    sample_seed: int = 20260504,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    embeddings = np.asarray(source.embeddings, dtype=np.float32)
    binary = np.asarray(source.binary, dtype=np.uint8)
    confidence = np.abs(embeddings).astype(np.float32, copy=False)
    positive_ratio = np.mean(binary, axis=0).astype(np.float64, copy=False)
    binary_variance = (positive_ratio * (1.0 - positive_ratio)).astype(np.float64, copy=False)
    bit_balance_score = (1.0 - np.abs(positive_ratio - 0.5) * 2.0).astype(np.float64, copy=False)
    confidence_mean = np.mean(confidence, axis=0).astype(np.float64, copy=False)
    confidence_median = np.median(confidence, axis=0).astype(np.float64, copy=False)
    confidence_std = np.std(confidence, axis=0).astype(np.float64, copy=False)

    genuine_flip, genuine_pair_count = _compute_genuine_flip_rates(
        binary,
        grouped=source.grouped,
        max_pairs_per_user=max_genuine_pairs_per_user,
        sample_seed=sample_seed,
    )
    impostor_diff, impostor_pair_count = _compute_impostor_diff_rates(
        binary,
        user_ids=np.asarray([record.user_id for record in source.records], dtype=np.str_),
        max_impostor_pairs=max_impostor_pairs,
        sample_seed=sample_seed,
    )

    rows: list[dict[str, Any]] = []
    for bit_index in range(int(embeddings.shape[1])):
        flip = float(genuine_flip[bit_index])
        stability = float(1.0 - flip)
        diff = float(impostor_diff[bit_index])
        similarity = float(1.0 - diff)
        rows.append(
            {
                "dataset_name": str(dataset_name),
                "bit_index": int(bit_index),
                f"{dataset_name}_confidence_mean": float(confidence_mean[bit_index]),
                f"{dataset_name}_confidence_median": float(confidence_median[bit_index]),
                f"{dataset_name}_confidence_std": float(confidence_std[bit_index]),
                f"{dataset_name}_positive_ratio": float(positive_ratio[bit_index]),
                f"{dataset_name}_bit_variance": float(binary_variance[bit_index]),
                f"{dataset_name}_bit_balance_score": float(bit_balance_score[bit_index]),
                f"{dataset_name}_genuine_flip_rate": flip,
                f"{dataset_name}_genuine_stability": stability,
                f"{dataset_name}_impostor_diff_rate": diff,
                f"{dataset_name}_impostor_similarity_rate": similarity,
                f"{dataset_name}_stable_discriminative_score": float(diff - flip),
            }
        )

    meta = {
        "dataset_name": str(dataset_name),
        "num_samples": int(embeddings.shape[0]),
        "num_users": int(len(source.grouped)),
        "genuine_pair_count": int(genuine_pair_count),
        "impostor_pair_count": int(impostor_pair_count),
        "max_genuine_pairs_per_user": None if max_genuine_pairs_per_user is None else int(max_genuine_pairs_per_user),
        "max_impostor_pairs": int(max_impostor_pairs),
        "sample_seed": int(sample_seed),
    }
    return rows, meta


def merge_train_test_profiles(train_rows: list[dict[str, Any]], test_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    train_map = {int(row["bit_index"]): row for row in train_rows}
    test_map = {int(row["bit_index"]): row for row in test_rows}
    merged: list[dict[str, Any]] = []
    for bit_index in sorted(set(train_map) | set(test_map)):
        row = {"bit_index": int(bit_index)}
        row.update(train_map.get(bit_index, {}))
        row.update(test_map.get(bit_index, {}))
        row.pop("dataset_name", None)
        merged.append(row)
    return merged


def import_b_core(path: Path, module_name: str) -> Any:
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import B core from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[str(spec.name)] = module
    spec.loader.exec_module(module)
    return module


@dataclass
class ConfigRuntime:
    selected_cache: dict[tuple[str, str, str], np.ndarray]
    seed_metric_cache: dict[tuple[str, int], dict[str, float]]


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


def setting_key(setting: dict[str, Any]) -> str:
    return f"{setting['seed_prefix']}::{setting['eval_scope_group']}::{setting['scope_label']}"


def row_setting_key(row: dict[str, Any]) -> str:
    return f"{row['seed_prefix']}::{row['eval_scope_group']}::{row['scope_label']}"


def group_cache_path(group_cache_dir: Path, group_name: str) -> Path:
    safe_name = str(group_name).replace("/", "_")
    return group_cache_dir / f"{safe_name}.pkl"


def config_signature(config: dict[str, Any]) -> tuple[Any, ...]:
    params = tuple(sorted((str(key), value) for key, value in dict(config.get("params", {})).items()))
    return (
        str(config.get("selector_type") or ""),
        str(config.get("fix_mode") or ""),
        str(config.get("reliability_source") or ""),
        str(config.get("reliability_mode") or ""),
        str(config.get("reliability_formula") or ""),
        str(config.get("normalize_method") or ""),
        str(config.get("hybrid_weights") or ""),
        None if config.get("w_conf") is None else float(config["w_conf"]),
        None if config.get("w_stab") is None else float(config["w_stab"]),
        None if config.get("random_reliability_seed") is None else int(config["random_reliability_seed"]),
        None if config.get("shuffle_seed") is None else int(config["shuffle_seed"]),
        bool(config.get("inverted")),
        None if config.get("eta") is None else float(config["eta"]),
        None if config.get("G") is None else int(config["G"]),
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
    if config.get("is_control"):
        return "control"
    if config.get("is_reference"):
        return "reference"
    return "candidate"


def get_selected_indices(
    B: Any,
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
    G = int(config["G"])
    selector_type = str(config["selector_type"])
    if selector_type == "random":
        selected = B.baseline_random_indices(user_id, version_id, ctm_key, dim, G)
    elif selector_type == "prng_control":
        selected = B.get_prng_permutation(user_id, f"{ctm_key}::{version_id}", dim)[:G]
    elif selector_type == "chaos":
        selected = B.get_chaos_permutation(
            user_id,
            f"{ctm_key}::{version_id}",
            dim,
            str(config["map_type"]),
            dict(config.get("params", {})),
        )[:G]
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
    B: Any,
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
            B,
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
                B,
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
                B,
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
    B: Any,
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
                    B,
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
    summary_fields: list[str],
    base_name: str,
    full_metrics: dict[str, float],
    full1024_reference: float,
    full1024_tol: float,
    config: dict[str, Any],
    setting: dict[str, Any],
    aggregate: dict[str, float],
    bundle: dict[str, Any],
    pair_audit: dict[str, Any],
) -> dict[str, Any]:
    if config["selector_type"] == "confidence_chaos":
        diagnostics = fixed_rankfusion_diagnostics(
            np.asarray(config["reliability_array"], dtype=np.float32),
            fix_mode=str(config.get("fix_mode") or FIX_MODE_STABLE_FIXED_RANK),
        )
    else:
        diagnostics = default_diagnostics()

    row: dict[str, Any] = {
        "group_name": str(config["group_name"]),
        "stage": str(config.get("stage") or ""),
        "experiment_family": str(config["experiment_family"]),
        "eval_scope": str(setting["eval_scope"]),
        "scope_label": str(setting["scope_label"]),
        "eval_scope_group": str(setting["eval_scope_group"]),
        "seed_prefix": str(setting["seed_prefix"]),
        "ctm_seed_offset": int(setting["ctm_seed_offset"]),
        "num_ctm_seeds": int(len(setting["ctm_seed_ids"])),
        "ctm_seed_ids": seed_ids_to_string([int(item) for item in setting["ctm_seed_ids"]]),
        "base_embedding_name": base_name,
        "selector_type": str(config["selector_type"]),
        "fix_mode": str(config.get("fix_mode") or ""),
        "reliability_source": str(config.get("reliability_source") or ""),
        "reliability_formula": str(config.get("reliability_formula") or ""),
        "normalize_method": str(config.get("normalize_method") or ""),
        "w_conf": config.get("w_conf"),
        "w_stab": config.get("w_stab"),
        "eta": config.get("eta"),
        "G": int(config["G"]),
        "map_type": str(config.get("map_type") or ""),
        "order": config.get("params", {}).get("order"),
        "burn_in": config.get("params", {}).get("burn_in"),
        "random_reliability_seed": config.get("random_reliability_seed"),
        "shuffle_seed": config.get("shuffle_seed"),
        "inverted": bool(config.get("inverted")),
        "combine_mode": str(config.get("combine_mode") or ""),
        "is_reference": bool(config.get("is_reference")),
        "is_weight_refine": bool(config.get("is_weight_refine")),
        "is_eta_refine": bool(config.get("is_eta_refine")),
        "is_G_refine": bool(config.get("is_G_refine")),
        "is_chaos_refine": bool(config.get("is_chaos_refine")),
        "is_final_candidate": bool(config.get("is_final_candidate")),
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
        "selected_overlap_with_R7_original": math.nan,
        "selected_overlap_with_final_candidate": math.nan,
        "delta_stolen_vs_A_best": math.nan,
        "delta_stolen_vs_train_confidence_mean": math.nan,
        "delta_stolen_vs_R7_original": math.nan,
        "delta_stolen_vs_best_refined_candidate": math.nan,
        "pass_full1024_unchanged": bool(abs(float(full_metrics["full1024_eer"]) - full1024_reference) <= full1024_tol),
        "pass_unknown_guardrail": False,
        "pass_revocation_guardrail": False,
        "pass_strong_deploy": False,
        "pass_improves_R7": False,
        "pass_final_stability": False,
        "pass_inverted_degrades": False,
        "pass_control_mean_guardrail": False,
        "pass_overall": False,
        "status": "ok",
        "notes": str(config.get("notes") or ""),
        "control_type": control_type_for_config(config),
        "setting_key": setting_key(setting),
    }
    row.update({key: value for key, value in aggregate.items() if key in summary_fields})
    row.update({key: value for key, value in bundle["stats"].items() if key in summary_fields})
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
    *,
    a_group: str,
    conf_group: str,
    r7_group: str,
) -> None:
    setting_key_value = row_setting_key(row)

    refs = {
        "selected_overlap_with_A_best": a_group,
        "selected_overlap_with_train_confidence_mean": conf_group,
        "selected_overlap_with_R7_original": r7_group,
    }
    for field, group_name in refs.items():
        ref_bundle = reference_bundles.get((group_name, setting_key_value))
        if ref_bundle is not None:
            row[field] = overlap_mean(bundle["selected_lists"], ref_bundle["selected_lists"], int(row["G"]))

    delta_pairs = {
        "delta_stolen_vs_A_best": (a_group, "stolen_key_eer"),
        "delta_stolen_vs_train_confidence_mean": (conf_group, "stolen_key_eer"),
        "delta_stolen_vs_R7_original": (r7_group, "stolen_key_eer"),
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
        "selected_train_genuine_flip_mean": None
        if not large50_rows and not large30_rows
        else float((large50_rows[0] if large50_rows else large30_rows[0])["selected_train_genuine_flip_mean"]),
        "selected_train_confidence_mean": None
        if not large50_rows and not large30_rows
        else float((large50_rows[0] if large50_rows else large30_rows[0])["selected_train_confidence_mean"]),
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
    B: Any,
    summary_fields: list[str],
    base_name: str,
    full1024_reference: float,
    full1024_tol: float,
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
    a_group: str,
    conf_group: str,
    r7_group: str,
) -> tuple[list[dict[str, Any]], dict[tuple[str, str], dict[str, Any]]]:
    runtime = ConfigRuntime(selected_cache={}, seed_metric_cache={})
    rows: list[dict[str, Any]] = []
    stored: dict[tuple[str, str], dict[str, Any]] = {}

    relevant_settings = [setting for setting in settings if should_eval(config, setting)]
    total = len(relevant_settings)
    for index, setting in enumerate(relevant_settings, start=1):
        seed_rows = [
            evaluate_seed(B, source, config, runtime, seed_index=int(seed_id), seed_prefix=str(setting["seed_prefix"]))
            for seed_id in setting["ctm_seed_ids"]
        ]
        aggregate = B.aggregate_seed_rows(seed_rows)
        bundle = collect_selection_bundle(B, source, config, runtime, setting, profile_rows)
        row = make_row(
            summary_fields,
            base_name,
            full_metrics,
            full1024_reference,
            full1024_tol,
            config,
            setting,
            aggregate,
            bundle,
            pair_audit,
        )
        if reference_rows and reference_bundles:
            attach_reference_fields(
                row,
                bundle,
                reference_rows,
                reference_bundles,
                a_group=a_group,
                conf_group=conf_group,
                r7_group=r7_group,
            )
        if store_reference_bundle:
            stored[(row["group_name"], row["setting_key"])] = bundle
        rows.append(row)
        print(
            f"[{config['group_name']}] {index:02d}/{total:02d} {row['seed_prefix']} {row['scope_label']} "
            f"stolen={row['stolen_key_eer']:.6f} unknown={row['unknown_key_eer']:.6f} rev={row['revocation_unlinkability']:.6f}",
            flush=True,
        )
    return rows, stored


def apply_common_pass_flags(
    rows: list[dict[str, Any]],
    *,
    r7_group: str,
    strong_deploy: float,
    unknown_guardrail: float,
    revocation_guardrail: float,
) -> None:
    lookup = {(row["group_name"], row_setting_key(row)): row for row in rows}
    for row in rows:
        r7_row = lookup.get((r7_group, row_setting_key(row)))
        row["pass_unknown_guardrail"] = bool(float(row["unknown_key_eer"]) <= unknown_guardrail)
        row["pass_revocation_guardrail"] = bool(float(row["revocation_unlinkability"]) >= revocation_guardrail)
        row["pass_strong_deploy"] = bool(
            float(row["stolen_key_eer"]) <= strong_deploy
            and row["pass_unknown_guardrail"]
            and row["pass_revocation_guardrail"]
            and row["pass_full1024_unchanged"]
        )
        row["pass_improves_R7"] = bool(
            r7_row is not None and float(row["stolen_key_eer"]) < float(r7_row["stolen_key_eer"]) - 1e-12
        )
        row["pass_overall"] = bool(row["pass_strong_deploy"] and row["pass_improves_R7"])


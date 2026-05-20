from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from binarization_eval_utils import EmbeddingSource, compare_distance_sets, distance_distribution_stats
from chaos_sequence_utils import stable_hash_to_float_seed, stable_hash_to_uint64
from distance_utils import (
    cosine_distance,
    hamming_distance,
    l1_distance,
    l2_distance,
    negative_dot_distance,
    squared_l2_distance,
    weighted_cosine_distance,
    weighted_hamming_distance,
    weighted_l1_distance,
    weighted_l2_distance,
)
from fixed_rankfusion_utils import FIX_MODE_STABLE_FIXED_RANK, select_confidence_chaos_bits
from soft_binary_utils import soft_binary_tanh


CTM_MASTER_KEY_BASE = "chaotic_system_cui_3_v1_kc_nct_v1::ctm"
VERSION_ID = "v1"
REVOCATION_VERSION_ID = "v2"
CONFIDENCE_POWER = 2.0
EPS = 1e-6


@dataclass
class SelectorConfig:
    name: str
    selector_type: str
    map_type: str = "chebyshev"
    order: int = 5
    burn_in: int = 100
    G: int = 768
    eta: float | None = None
    fix_mode: str = ""
    combine_mode: str = ""
    reliability_array: np.ndarray | None = None
    reliability_source: str = ""
    reliability_formula: str = ""
    w_conf: float | None = None
    w_stab: float | None = None
    normalize_method: str = "rank_percentile"

    @property
    def params(self) -> dict[str, int]:
        return {"order": int(self.order), "burn_in": int(self.burn_in)}


@dataclass
class SelectionRuntime:
    selected_cache: dict[tuple[str, str, str, str], np.ndarray] = field(default_factory=dict)
    seed_metric_cache: dict[tuple[str, int, str, str, str, float | None], dict[str, Any]] = field(default_factory=dict)


def token_seed(token: str, master_key: str) -> int:
    digest = hashlib.sha256(f"{master_key}::{token}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=False)


def ctm_master_key(seed_index: int, seed_prefix: str, unknown: bool = False) -> str:
    key = f"{CTM_MASTER_KEY_BASE}::{seed_prefix}_{int(seed_index):03d}"
    return f"{key}::unknown" if unknown else key


def get_chaos_permutation(user_id: str, ctm_seed: str, dim: int, map_type: str, params: dict[str, Any]) -> np.ndarray:
    from chaos_sequence_utils import chaos_sequence

    seed = stable_hash_to_float_seed(str(user_id), str(ctm_seed), str(map_type), dict(params))
    seq = chaos_sequence(seed, int(dim), str(map_type), dict(params))
    return np.argsort(seq, kind="mergesort").astype(np.int64, copy=False)


def get_prng_permutation(user_id: str, ctm_seed: str, dim: int) -> np.ndarray:
    rng = np.random.default_rng(stable_hash_to_uint64(str(user_id), str(ctm_seed), "prng_control"))
    return rng.permutation(int(dim)).astype(np.int64, copy=False)


def baseline_random_indices(user_id: str, version_id: str, ctm_key: str, dim: int, G: int) -> np.ndarray:
    if int(G) == int(dim):
        return np.arange(int(dim), dtype=np.int64)
    rng = np.random.default_rng(token_seed(f"{user_id}::{version_id}", ctm_key))
    return np.sort(rng.choice(int(dim), size=int(G), replace=False)).astype(np.int64, copy=False)


def get_selected_indices(
    source: EmbeddingSource,
    config: SelectorConfig,
    runtime: SelectionRuntime,
    *,
    user_id: str,
    version_id: str,
    ctm_key: str,
    seed_prefix: str,
) -> np.ndarray:
    cache_key = (str(config.name), str(user_id), str(version_id), str(ctm_key))
    cached = runtime.selected_cache.get(cache_key)
    if cached is not None:
        return cached

    dim = int(source.dim)
    G = int(config.G)
    selector_type = str(config.selector_type)
    if selector_type == "random":
        selected = baseline_random_indices(user_id, version_id, ctm_key, dim, G)
    elif selector_type == "prng_control":
        selected = get_prng_permutation(user_id, f"{ctm_key}::{version_id}", dim)[:G]
    elif selector_type == "chaos":
        selected = get_chaos_permutation(user_id, f"{ctm_key}::{version_id}", dim, config.map_type, config.params)[:G]
    elif selector_type == "confidence_chaos":
        if config.reliability_array is None:
            raise ValueError(f"{config.name} missing reliability_array")
        selected = select_confidence_chaos_bits(
            user_id=user_id,
            ctm_seed=f"{ctm_key}::{version_id}",
            dim=dim,
            G=G,
            reliability=np.asarray(config.reliability_array, dtype=np.float32),
            map_type=str(config.map_type),
            params=dict(config.params),
            eta=float(config.eta),
            combine_mode=str(config.combine_mode),
            fix_mode=str(config.fix_mode or FIX_MODE_STABLE_FIXED_RANK),
            seed_prefix=str(seed_prefix),
        )
    else:
        raise ValueError(f"unsupported selector_type: {selector_type}")

    selected_arr = np.asarray(selected, dtype=np.int64)
    runtime.selected_cache[cache_key] = selected_arr
    return selected_arr


def make_settings(prefixes: list[str] | tuple[str, ...], include_core: bool = True, large_scopes: tuple[int, ...] = (30, 50, 100)) -> list[dict[str, Any]]:
    settings: list[dict[str, Any]] = []
    for prefix in prefixes:
        if include_core:
            for offset in (0, 10, 20, 30):
                settings.append(
                    {
                        "eval_scope": "core_window",
                        "scope_label": f"window_{offset}_{offset + 9}",
                        "eval_scope_group": "core_window",
                        "seed_prefix": str(prefix),
                        "ctm_seed_offset": int(offset),
                        "ctm_seed_ids": list(range(offset, offset + 10)),
                    }
                )
        for n in large_scopes:
            settings.append(
                {
                    "eval_scope": "large_seed",
                    "scope_label": f"large_{int(n)}",
                    "eval_scope_group": f"large_{int(n)}",
                    "seed_prefix": str(prefix),
                    "ctm_seed_offset": 0,
                    "ctm_seed_ids": list(range(int(n))),
                }
            )
    return settings


def aggregate_seed_rows(seed_rows: list[dict[str, Any]]) -> dict[str, Any]:
    metric_keys = [key for key, value in seed_rows[0].items() if isinstance(value, (int, float, np.floating)) and not key.endswith("_num")]
    out = {key: float(np.mean([float(row[key]) for row in seed_rows])) for key in metric_keys}
    for key in ("genuine_distances", "impostor_distances", "unknown_distances", "revocation_distances"):
        chunks = [np.asarray(row[key], dtype=np.float32) for row in seed_rows if key in row]
        if chunks:
            out[key] = np.concatenate(chunks).astype(np.float32, copy=False)
    return out


def _nonweighted_distance(distance_type: str) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    table = {
        "cosine": cosine_distance,
        "l2": l2_distance,
        "squared_l2": squared_l2_distance,
        "l1": l1_distance,
        "negative_dot": negative_dot_distance,
    }
    try:
        return table[str(distance_type)]
    except KeyError as exc:
        raise ValueError(f"unsupported nonweighted distance: {distance_type}") from exc


def _build_weights(
    source: EmbeddingSource,
    selected: np.ndarray,
    indices: np.ndarray,
    selector: SelectorConfig,
    weight_type: str,
) -> np.ndarray | None:
    weight_type = str(weight_type)
    if weight_type == "none":
        return None
    if weight_type == "abs_embedding":
        return source.normalized_confidence[indices][:, selected].astype(np.float32, copy=False)
    if weight_type == "reliability":
        if selector.reliability_array is None:
            raise ValueError("reliability weights require reliability_array")
        rel = np.asarray(selector.reliability_array, dtype=np.float32)[selected]
        return np.broadcast_to(rel[None, :], (int(indices.size), int(selected.size))).astype(np.float32, copy=False)
    if weight_type == "abs_embedding_x_reliability":
        if selector.reliability_array is None:
            raise ValueError("product weights require reliability_array")
        rel = np.asarray(selector.reliability_array, dtype=np.float32)[selected]
        return (source.normalized_confidence[indices][:, selected] * rel[None, :]).astype(np.float32, copy=False)
    raise ValueError(f"unsupported weight_type: {weight_type}")


def _weighted_distance(
    distance_type: str,
    enroll_vec: np.ndarray,
    probe_vec: np.ndarray,
    enroll_weights: np.ndarray,
    probe_weights: np.ndarray,
) -> np.ndarray:
    if distance_type == "weighted_l1":
        return weighted_l1_distance(enroll_vec, probe_vec, enroll_weights, probe_weights, merge="mean")
    if distance_type == "weighted_l2":
        return weighted_l2_distance(enroll_vec, probe_vec, enroll_weights, probe_weights, merge="mean")
    if distance_type == "weighted_cosine":
        return weighted_cosine_distance(enroll_vec, probe_vec, enroll_weights, probe_weights, merge="mean")
    raise ValueError(f"unsupported weighted distance: {distance_type}")


def evaluate_binary_seed(
    source: EmbeddingSource,
    selector: SelectorConfig,
    runtime: SelectionRuntime,
    *,
    seed_index: int,
    seed_prefix: str,
) -> dict[str, Any]:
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
        selected = get_selected_indices(source, selector, runtime, user_id=target_user, version_id=VERSION_ID, ctm_key=key, seed_prefix=seed_prefix)
        enroll_bits = source.binary[enroll_index, selected]
        enroll_conf = source.normalized_confidence[enroll_index, selected]

        if tail.size:
            tail_bits = source.binary[tail][:, selected]
            tail_conf = source.normalized_confidence[tail][:, selected]
            unweighted_genuine.append(hamming_distance(enroll_bits, tail_bits))
            weighted_genuine.append(weighted_hamming_distance(enroll_bits, tail_bits, enroll_conf, tail_conf, power=CONFIDENCE_POWER, merge="min"))
            rev_selected = get_selected_indices(source, selector, runtime, user_id=target_user, version_id=REVOCATION_VERSION_ID, ctm_key=key, seed_prefix=seed_prefix)
            revocation_mated.append(
                weighted_hamming_distance(
                    enroll_bits,
                    source.binary[tail][:, rev_selected],
                    enroll_conf,
                    source.normalized_confidence[tail][:, rev_selected],
                    power=CONFIDENCE_POWER,
                    merge="min",
                )
            )

        if attack.size:
            attack_bits = source.binary[attack][:, selected]
            attack_conf = source.normalized_confidence[attack][:, selected]
            unweighted_impostor.append(hamming_distance(enroll_bits, attack_bits))
            weighted_impostor.append(weighted_hamming_distance(enroll_bits, attack_bits, enroll_conf, attack_conf, power=CONFIDENCE_POWER, merge="min"))
            unknown_selected = get_selected_indices(source, selector, runtime, user_id=target_user, version_id=f"{VERSION_ID}::unknown", ctm_key=unknown_key, seed_prefix=seed_prefix)
            unknown_attack.append(
                weighted_hamming_distance(
                    enroll_bits,
                    source.binary[attack][:, unknown_selected],
                    enroll_conf,
                    source.normalized_confidence[attack][:, unknown_selected],
                    power=CONFIDENCE_POWER,
                    merge="min",
                )
            )

    ug = np.concatenate(unweighted_genuine).astype(np.float32, copy=False)
    ui = np.concatenate(unweighted_impostor).astype(np.float32, copy=False)
    wg = np.concatenate(weighted_genuine).astype(np.float32, copy=False)
    wi = np.concatenate(weighted_impostor).astype(np.float32, copy=False)
    ua = np.concatenate(unknown_attack).astype(np.float32, copy=False)
    rm = np.concatenate(revocation_mated).astype(np.float32, copy=False)
    return _seed_metric_payload(ug, ui, wg, wi, ua, rm)


def _seed_metric_payload(
    ug: np.ndarray,
    ui: np.ndarray,
    wg: np.ndarray,
    wi: np.ndarray,
    ua: np.ndarray,
    rm: np.ndarray,
) -> dict[str, Any]:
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
        "genuine_p90": float(np.quantile(wg, 0.90)),
        "genuine_p95": float(np.quantile(wg, 0.95)),
        "impostor_p1": float(np.quantile(wi, 0.01)),
        "impostor_p5": float(np.quantile(wi, 0.05)),
        "impostor_p10": float(np.quantile(wi, 0.10)),
        "genuine_distances": wg,
        "impostor_distances": wi,
        "unknown_distances": ua,
        "revocation_distances": rm,
    }


def evaluate_continuous_seed(
    source: EmbeddingSource,
    selector: SelectorConfig,
    runtime: SelectionRuntime,
    *,
    seed_index: int,
    seed_prefix: str,
    distance_type: str,
    weight_type: str = "none",
    template_override: np.ndarray | None = None,
    beta: float | None = None,
) -> dict[str, Any]:
    key = ctm_master_key(seed_index, seed_prefix)
    unknown_key = ctm_master_key(seed_index, seed_prefix, unknown=True)
    genuine: list[np.ndarray] = []
    impostor: list[np.ndarray] = []
    unknown_attack: list[np.ndarray] = []
    revocation_mated: list[np.ndarray] = []
    template = source.embeddings if template_override is None else np.asarray(template_override, dtype=np.float32)
    nonweighted = _nonweighted_distance(distance_type) if not str(distance_type).startswith("weighted_") else None

    for target_user, indices in source.grouped.items():
        enroll_index = indices[0]
        tail = np.asarray(indices[1:], dtype=np.int64)
        attack = source.attack_probe_indices[target_user]
        selected = get_selected_indices(source, selector, runtime, user_id=target_user, version_id=VERSION_ID, ctm_key=key, seed_prefix=seed_prefix)
        enroll_vec = template[enroll_index, selected]

        def dist_against(probe_indices: np.ndarray, probe_selected: np.ndarray) -> np.ndarray:
            probe_vec = template[probe_indices][:, probe_selected]
            if nonweighted is not None:
                return nonweighted(enroll_vec, probe_vec)
            enroll_w = _build_weights(source, selected, np.asarray([enroll_index], dtype=np.int64), selector, weight_type)
            probe_w = _build_weights(source, probe_selected, probe_indices, selector, weight_type)
            if enroll_w is None or probe_w is None:
                raise ValueError(f"{distance_type} requires weights")
            return _weighted_distance(distance_type, enroll_vec, probe_vec, enroll_w[0], probe_w)

        if tail.size:
            genuine.append(dist_against(tail, selected))
            rev_selected = get_selected_indices(source, selector, runtime, user_id=target_user, version_id=REVOCATION_VERSION_ID, ctm_key=key, seed_prefix=seed_prefix)
            revocation_mated.append(dist_against(tail, rev_selected))

        if attack.size:
            impostor.append(dist_against(attack, selected))
            unknown_selected = get_selected_indices(source, selector, runtime, user_id=target_user, version_id=f"{VERSION_ID}::unknown", ctm_key=unknown_key, seed_prefix=seed_prefix)
            unknown_attack.append(dist_against(attack, unknown_selected))

    wg = np.concatenate(genuine).astype(np.float32, copy=False)
    wi = np.concatenate(impostor).astype(np.float32, copy=False)
    ua = np.concatenate(unknown_attack).astype(np.float32, copy=False)
    rm = np.concatenate(revocation_mated).astype(np.float32, copy=False)
    # For continuous templates, weighted and unweighted fields describe the tested distance.
    return _seed_metric_payload(wg, wi, wg, wi, ua, rm) | {"beta": math.nan if beta is None else float(beta)}


def evaluate_scope(
    source: EmbeddingSource,
    selector: SelectorConfig,
    setting: dict[str, Any],
    *,
    template_type: str,
    binarization_type: str,
    distance_type: str,
    weight_type: str = "none",
    beta: float | None = None,
    runtime: SelectionRuntime | None = None,
) -> dict[str, Any]:
    runtime = runtime or SelectionRuntime()
    seed_rows: list[dict[str, Any]] = []
    template_override = None
    if template_type == "soft_binary":
        template_override = soft_binary_tanh(source.embeddings, float(beta))

    for seed_id in setting["ctm_seed_ids"]:
        if template_type == "binary":
            seed_rows.append(evaluate_binary_seed(source, selector, runtime, seed_index=int(seed_id), seed_prefix=str(setting["seed_prefix"])))
        else:
            seed_rows.append(
                evaluate_continuous_seed(
                    source,
                    selector,
                    runtime,
                    seed_index=int(seed_id),
                    seed_prefix=str(setting["seed_prefix"]),
                    distance_type=distance_type,
                    weight_type=weight_type,
                    template_override=template_override,
                    beta=beta,
                )
            )
    aggregate = aggregate_seed_rows(seed_rows)
    if "genuine_distances" in aggregate and "impostor_distances" in aggregate:
        aggregate.update(distance_distribution_stats(aggregate["genuine_distances"], aggregate["impostor_distances"]))
    return aggregate


def seed_ids_to_string(seed_ids: list[int]) -> str:
    ids = [int(item) for item in seed_ids]
    if not ids:
        return ""
    if ids == list(range(ids[0], ids[-1] + 1)):
        return f"{ids[0]}..{ids[-1]}"
    return ";".join(str(item) for item in ids)


def list_files(root: Path) -> list[str]:
    output: list[str] = []
    for item in sorted(Path(root).rglob("*")):
        if item.is_dir() or "__pycache__" in item.parts:
            continue
        output.append(str(item))
    return output

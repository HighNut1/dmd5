from __future__ import annotations

import functools
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from bio.chaotic_system_3.chaos.lyapunov import estimate_lyapunov_exponent
from bio.chaotic_system_3.chaos.seed_manager import build_chaos_seed
from bio.chaotic_system_3.config import ProtocolConfig
from bio.chaotic_system_3.data.protocol import (
    EmbeddingRecord,
    build_enrollment_database,
    evaluate_same_version_matching,
    evaluate_stolen_key_attack,
    evaluate_unknown_key_attack,
    group_records_by_user,
    load_embedding_records,
)
from bio.chaotic_system_3.embedding.feature_cache import save_json
from bio.chaotic_system_3.protection.bit_reliability import (
    compute_reliability_scores,
    records_to_matrix,
    select_top_reliable_indices,
    select_user_specific_subset,
    summarize_reliability,
)
from bio.chaotic_system_3.protection.dual_threshold import (
    build_chaotic_dual_threshold_template,
    estimate_deltas,
    estimate_thresholds,
)
from bio.chaotic_system_3.protection.iom import build_chaotic_iom_template
from bio.chaotic_system_3.protection.rnlsh import build_chaotic_rnlsh_template
from bio.chaotic_system_3.protection.weighted_matcher import (
    bucket_hamming_distance,
    evaluate_distance_distributions,
    index_collision_distance,
    summarize_values,
    ternary_mismatch_distance,
    weighted_hamming_distance,
    weighted_index_collision_distance,
)


TemplateBuilder = Callable[[EmbeddingRecord, str, str, str], Any]
DistanceFn = Callable[[Any, Any], float]


@dataclass(frozen=True)
class ReliabilityContext:
    scores: np.ndarray
    candidate_indices: np.ndarray | None
    selection_enabled: bool
    summary: dict[str, Any]


@dataclass(frozen=True)
class DualThresholdContext:
    tau: np.ndarray
    delta: np.ndarray
    summary: dict[str, Any]


def prepare_reliability_context(
    train_embeddings_path: Path | None,
    reliable_top_k: int,
    user_subset_size: int,
    delta_scale: float,
    threshold_stat: str,
    use_normalized_embedding: bool,
    intra_weight: float,
    inter_weight: float,
    balance_weight: float,
    force_compute: bool = False,
) -> ReliabilityContext | None:
    selection_enabled = int(reliable_top_k) > 0 or int(user_subset_size) > 0
    if not selection_enabled and not force_compute:
        return None
    if train_embeddings_path is None:
        raise ValueError("train_embeddings_path is required when reliability filtering is enabled")
    if not train_embeddings_path.exists():
        raise FileNotFoundError(f"reliability train embeddings not found: {train_embeddings_path}")

    train_records = load_embedding_records(train_embeddings_path)
    reliability = compute_reliability_scores(
        records=train_records,
        delta_scale=delta_scale,
        threshold_stat=threshold_stat,
        use_normalized_embedding=use_normalized_embedding,
        intra_weight=intra_weight,
        inter_weight=inter_weight,
        balance_weight=balance_weight,
    )
    full_scores = np.asarray(reliability["scores"], dtype=np.float32)
    candidate_indices = None
    candidate_top_k = len(full_scores)
    if selection_enabled:
        candidate_top_k = int(reliable_top_k) if int(reliable_top_k) > 0 else len(full_scores)
        candidate_indices = select_top_reliable_indices(full_scores, top_k=candidate_top_k)
    summary = summarize_reliability(reliability, top_k=min(10, len(full_scores)))
    summary.update(
        {
            "reliable_top_k": int(reliable_top_k),
            "user_subset_size": int(user_subset_size),
            "selection_enabled": bool(selection_enabled),
            "force_compute": bool(force_compute),
            "candidate_count": int(len(full_scores) if candidate_indices is None else len(candidate_indices)),
            "candidate_ratio": float(
                (len(full_scores) if candidate_indices is None else len(candidate_indices)) / max(len(full_scores), 1)
            ),
            "delta_scale": float(delta_scale),
            "threshold_stat": str(threshold_stat),
            "use_normalized_embedding": bool(use_normalized_embedding),
            "intra_weight": float(intra_weight),
            "inter_weight": float(inter_weight),
            "balance_weight": float(balance_weight),
        }
    )
    return ReliabilityContext(
        scores=full_scores,
        candidate_indices=candidate_indices,
        selection_enabled=bool(selection_enabled),
        summary=summary,
    )


def prepare_dual_threshold_context(
    train_embeddings_path: Path | None,
    delta_scale: float,
    threshold_stat: str,
    use_normalized_embedding: bool,
) -> DualThresholdContext:
    if train_embeddings_path is None:
        raise ValueError("train_embeddings_path is required for dual-threshold templates")
    if not train_embeddings_path.exists():
        raise FileNotFoundError(f"dual-threshold train embeddings not found: {train_embeddings_path}")

    train_records = load_embedding_records(train_embeddings_path)
    vectors = records_to_matrix(train_records, use_normalized_embedding=use_normalized_embedding)
    tau = estimate_thresholds(vectors, stat=threshold_stat)
    delta = estimate_deltas(vectors, tau=tau, delta_scale=delta_scale)
    summary = {
        "num_records": int(len(train_records)),
        "embedding_dim": int(vectors.shape[1]),
        "threshold_stat": str(threshold_stat),
        "delta_scale": float(delta_scale),
        "use_normalized_embedding": bool(use_normalized_embedding),
        "tau_mean": float(np.mean(tau)),
        "tau_std": float(np.std(tau)),
        "delta_mean": float(np.mean(delta)),
        "delta_std": float(np.std(delta)),
        "delta_min": float(np.min(delta)),
        "delta_max": float(np.max(delta)),
    }
    return DualThresholdContext(
        tau=tau.astype(np.float32, copy=False),
        delta=delta.astype(np.float32, copy=False),
        summary=summary,
    )


def resolve_selected_indices(
    reliability: ReliabilityContext | None,
    user_id: str,
    version_id: str,
    master_key: str,
    map_name: str,
    burn_in: int,
    user_subset_size: int,
) -> np.ndarray | None:
    if reliability is None or not reliability.selection_enabled or reliability.candidate_indices is None:
        return None
    if int(user_subset_size) > 0:
        return select_user_specific_subset(
            candidate_indices=reliability.candidate_indices,
            output_size=int(user_subset_size),
            user_id=user_id,
            version_id=version_id,
            master_key=master_key,
            map_name=map_name,
            burn_in=burn_in,
        )
    return reliability.candidate_indices


def _pack_template_for_cache(template: Any) -> Any:
    if isinstance(template, dict):
        packed = {"template": tuple(int(value) for value in np.asarray(template["template"]).tolist())}
        if template.get("weights") is not None:
            packed["weights"] = tuple(float(value) for value in np.asarray(template["weights"]).tolist())
        return packed
    return tuple(int(value) for value in np.asarray(template).tolist())


def build_template_builder(
    scheme: str,
    record_map: dict[str, EmbeddingRecord],
    map_name: str,
    burn_in: int,
    threshold_context: DualThresholdContext | None = None,
    reliability: ReliabilityContext | None = None,
    use_weighted_match: bool = False,
    user_subset_size: int = 0,
    window_size: int = 8,
    stride: int = 4,
    selector: str = "argmax",
    projection_dim: int = 512,
    num_hyperplanes: int = 256,
    bucket_bits: int = 4,
    normalize_projected: bool = True,
    dual_output_mode: str = "ternary",
    dual_uncertain_value: int = 0,
) -> tuple[TemplateBuilder, DistanceFn]:
    scheme = str(scheme).lower()
    use_weighted_match = bool(use_weighted_match)
    if use_weighted_match and reliability is None:
        raise ValueError("weighted matching requires reliability context")

    if scheme == "iom":
        @functools.lru_cache(maxsize=None)
        def cached_builder(image_path: str, user_id: str, version_id: str, master_key: str) -> Any:
            record = record_map[image_path]
            selected_indices = resolve_selected_indices(
                reliability=reliability,
                user_id=user_id,
                version_id=version_id,
                master_key=master_key,
                map_name=map_name,
                burn_in=burn_in,
                user_subset_size=user_subset_size,
            )
            template = build_chaotic_iom_template(
                embedding=record.norm_embedding,
                user_id=user_id,
                version_id=version_id,
                master_key=master_key,
                map_name=map_name,
                burn_in=burn_in,
                window_size=window_size,
                stride=stride,
                selector=selector,
                selected_indices=selected_indices,
                dimension_weights=None if reliability is None else reliability.scores,
                return_metadata=use_weighted_match,
            )
            return _pack_template_for_cache(template)

        def template_builder(record: EmbeddingRecord, user_id: str, version_id: str, master_key: str) -> Any:
            return cached_builder(record.image_path, user_id, version_id, master_key)

        distance_fn = weighted_index_collision_distance if use_weighted_match else index_collision_distance
        return template_builder, distance_fn

    if scheme == "rnlsh":
        @functools.lru_cache(maxsize=None)
        def cached_builder(image_path: str, user_id: str, version_id: str, master_key: str) -> Any:
            record = record_map[image_path]
            selected_indices = resolve_selected_indices(
                reliability=reliability,
                user_id=user_id,
                version_id=version_id,
                master_key=master_key,
                map_name=map_name,
                burn_in=burn_in,
                user_subset_size=user_subset_size,
            )
            template = build_chaotic_rnlsh_template(
                embedding=record.norm_embedding,
                user_id=user_id,
                version_id=version_id,
                master_key=master_key,
                map_name=map_name,
                burn_in=burn_in,
                projection_dim=projection_dim,
                num_hyperplanes=num_hyperplanes,
                bucket_bits=bucket_bits,
                normalize_projected=normalize_projected,
                selected_indices=selected_indices,
                dimension_weights=None if reliability is None else reliability.scores,
                return_metadata=use_weighted_match,
            )
            if use_weighted_match:
                return _pack_template_for_cache(template)
            buckets, _bits = template
            return tuple(int(value) for value in np.asarray(buckets).tolist())

        def template_builder(record: EmbeddingRecord, user_id: str, version_id: str, master_key: str) -> Any:
            return cached_builder(record.image_path, user_id, version_id, master_key)

        distance_fn = weighted_hamming_distance if use_weighted_match else bucket_hamming_distance
        return template_builder, distance_fn

    if scheme == "dual_threshold":
        if threshold_context is None:
            raise ValueError("dual-threshold scheme requires threshold context")

        @functools.lru_cache(maxsize=None)
        def cached_builder(image_path: str, user_id: str, version_id: str, master_key: str) -> Any:
            record = record_map[image_path]
            selected_indices = resolve_selected_indices(
                reliability=reliability,
                user_id=user_id,
                version_id=version_id,
                master_key=master_key,
                map_name=map_name,
                burn_in=burn_in,
                user_subset_size=user_subset_size,
            )
            template = build_chaotic_dual_threshold_template(
                embedding=record.norm_embedding,
                tau=threshold_context.tau,
                delta=threshold_context.delta,
                user_id=user_id,
                version_id=version_id,
                master_key=master_key,
                map_name=map_name,
                burn_in=burn_in,
                output_mode=dual_output_mode,
                uncertain_value=dual_uncertain_value,
                selected_indices=selected_indices,
                dimension_weights=None if reliability is None else reliability.scores,
                return_metadata=use_weighted_match,
            )
            return _pack_template_for_cache(template)

        def template_builder(record: EmbeddingRecord, user_id: str, version_id: str, master_key: str) -> Any:
            return cached_builder(record.image_path, user_id, version_id, master_key)

        if str(dual_output_mode).lower() == "binary":
            distance_fn = weighted_hamming_distance if use_weighted_match else bucket_hamming_distance
        else:
            distance_fn = ternary_mismatch_distance
        return template_builder, distance_fn

    raise ValueError(f"unsupported scheme: {scheme}")


def evaluate_cross_version_linkability(
    grouped: dict[str, list[EmbeddingRecord]],
    template_builder: TemplateBuilder,
    distance_fn: DistanceFn,
    master_key: str,
    version_a: str,
    version_b: str,
    protocol: ProtocolConfig | None = None,
) -> dict[str, Any]:
    protocol = protocol or ProtocolConfig()
    enrollment_db_v1 = build_enrollment_database(
        grouped=grouped,
        template_builder=template_builder,
        version_id=version_a,
        master_key=master_key,
        protocol=protocol,
    )
    same_version_genuine: list[float] = []
    mated_cross_version: list[float] = []
    non_mated_cross_version: list[float] = []

    for target_user_id, items in grouped.items():
        if target_user_id not in enrollment_db_v1 or len(items) < 2:
            continue
        enroll_template = enrollment_db_v1[target_user_id]["template"]

        for probe in items[int(protocol.probe_start_index):]:
            same_version_probe = template_builder(probe, target_user_id, version_a, master_key)
            cross_version_probe = template_builder(probe, target_user_id, version_b, master_key)
            same_version_genuine.append(float(distance_fn(enroll_template, same_version_probe)))
            mated_cross_version.append(float(distance_fn(enroll_template, cross_version_probe)))

        for attacker_user_id, attacker_items in grouped.items():
            if attacker_user_id == target_user_id:
                continue
            for probe in attacker_items[int(protocol.probe_start_index):]:
                cross_version_probe = template_builder(probe, attacker_user_id, version_b, master_key)
                non_mated_cross_version.append(float(distance_fn(enroll_template, cross_version_probe)))

    same_version = np.asarray(same_version_genuine, dtype=np.float32)
    mated = np.asarray(mated_cross_version, dtype=np.float32)
    non_mated = np.asarray(non_mated_cross_version, dtype=np.float32)
    linkability = evaluate_distance_distributions(mated, non_mated)

    return {
        "same_version_genuine": summarize_values(same_version),
        "mated_cross_version": summarize_values(mated),
        "non_mated_cross_version": summarize_values(non_mated),
        "cross_version_matchability": {
            "eer": float(linkability["eer"]),
            "auc": float(linkability["auc"]),
            "eer_threshold": float(linkability["eer_threshold"]),
            "margin": float(linkability["margin"]),
        },
        "revocation_shift": float(np.mean(mated) - np.mean(same_version)),
    }


def build_lyapunov_summary(
    grouped: dict[str, list[EmbeddingRecord]],
    map_name: str,
    version_id: str,
    master_key: str,
    burn_in: int,
) -> dict[str, Any]:
    sample_user_id = next(iter(grouped))
    seed = build_chaos_seed(
        user_id=sample_user_id,
        version_id=version_id,
        master_key=master_key,
        map_name=map_name,
        stream_id="lyapunov_probe",
        burn_in=burn_in,
    )
    exponent = estimate_lyapunov_exponent(
        map_name=seed.map_name,
        initial_state=seed.initial_state,
        parameter=seed.parameter,
    )
    return {
        "sample_user_id": sample_user_id,
        "map_name": seed.map_name,
        "parameter": float(seed.parameter),
        "initial_state": float(seed.initial_state),
        "lyapunov_exponent": float(exponent),
        "is_positive": bool(exponent > 0.0),
    }


def evaluate_security_summary(
    scheme: str,
    records: list[EmbeddingRecord],
    template_builder: TemplateBuilder,
    distance_fn: DistanceFn,
    version_id: str,
    revocation_version_id: str,
    master_key: str,
    map_name: str,
    burn_in: int,
    protocol: ProtocolConfig | None = None,
) -> dict[str, Any]:
    grouped = group_records_by_user(records)
    genuine, impostor = evaluate_same_version_matching(
        grouped=grouped,
        template_builder=template_builder,
        distance_fn=distance_fn,
        version_id=version_id,
        master_key=master_key,
        protocol=protocol,
    )
    matching_summary = evaluate_distance_distributions(genuine, impostor)

    unknown_key = evaluate_unknown_key_attack(
        grouped=grouped,
        template_builder=template_builder,
        distance_fn=distance_fn,
        version_id=version_id,
        master_key=master_key,
        protocol=protocol,
    )
    unknown_summary = evaluate_distance_distributions(genuine, unknown_key)

    stolen_key = evaluate_stolen_key_attack(
        grouped=grouped,
        template_builder=template_builder,
        distance_fn=distance_fn,
        version_id=version_id,
        master_key=master_key,
        protocol=protocol,
    )
    stolen_summary = evaluate_distance_distributions(genuine, stolen_key)

    revocation = evaluate_cross_version_linkability(
        grouped=grouped,
        template_builder=template_builder,
        distance_fn=distance_fn,
        master_key=master_key,
        version_a=version_id,
        version_b=revocation_version_id,
        protocol=protocol,
    )

    return {
        "scheme": scheme,
        "version_id": version_id,
        "revocation_version_id": revocation_version_id,
        "map_name": map_name,
        "burn_in": int(burn_in),
        "same_version_matching": matching_summary,
        "unknown_key": {
            "attack": summarize_values(unknown_key),
            "comparison": {
                "eer": float(unknown_summary["eer"]),
                "auc": float(unknown_summary["auc"]),
                "eer_threshold": float(unknown_summary["eer_threshold"]),
                "margin": float(unknown_summary["margin"]),
            },
        },
        "stolen_key": {
            "attack": summarize_values(stolen_key),
            "comparison": {
                "eer": float(stolen_summary["eer"]),
                "auc": float(stolen_summary["auc"]),
                "eer_threshold": float(stolen_summary["eer_threshold"]),
                "margin": float(stolen_summary["margin"]),
            },
        },
        "revocation": revocation,
        "lyapunov": build_lyapunov_summary(
            grouped=grouped,
            map_name=map_name,
            version_id=version_id,
            master_key=master_key,
            burn_in=burn_in,
        ),
    }

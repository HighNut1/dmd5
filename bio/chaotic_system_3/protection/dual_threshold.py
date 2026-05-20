from __future__ import annotations

from typing import Any

import numpy as np

from bio.chaotic_system_3.chaos.permutation import apply_permutation, build_chaos_permutation


def estimate_thresholds(vectors: np.ndarray, stat: str = "median") -> np.ndarray:
    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.ndim != 2:
        raise ValueError(f"expected 2D matrix, got shape {vectors.shape}")

    stat = str(stat).lower()
    if stat == "median":
        return np.median(vectors, axis=0).astype(np.float32, copy=False)
    if stat == "mean":
        return np.mean(vectors, axis=0).astype(np.float32, copy=False)
    raise ValueError(f"unsupported threshold statistic: {stat}")


def estimate_deltas(vectors: np.ndarray, tau: np.ndarray | None = None, delta_scale: float = 0.25) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=np.float32)
    tau = estimate_thresholds(vectors) if tau is None else np.asarray(tau, dtype=np.float32)
    mad = np.median(np.abs(vectors - tau.reshape(1, -1)), axis=0)
    deltas = np.maximum(mad * float(delta_scale), 1e-6)
    return deltas.astype(np.float32, copy=False)


def dual_threshold_binarize(
    vector: np.ndarray,
    tau: np.ndarray,
    delta: np.ndarray,
    uncertain_value: int = 0,
) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float32)
    tau = np.asarray(tau, dtype=np.float32)
    delta = np.asarray(delta, dtype=np.float32)

    if vector.shape != tau.shape or vector.shape != delta.shape:
        raise ValueError(f"shape mismatch: vector={vector.shape}, tau={tau.shape}, delta={delta.shape}")

    template = np.full(vector.shape, int(uncertain_value), dtype=np.int8)
    template[vector >= (tau + delta)] = 1
    template[vector <= (tau - delta)] = -1
    return template


def ternary_to_binary(ternary: np.ndarray, uncertain_to: int = 0) -> np.ndarray:
    ternary = np.asarray(ternary, dtype=np.int8)
    binary = np.full(ternary.shape, int(uncertain_to), dtype=np.uint8)
    binary[ternary > 0] = 1
    binary[ternary < 0] = 0
    return binary


def build_dual_threshold_template(
    vector: np.ndarray,
    tau: np.ndarray,
    delta: np.ndarray,
    output_mode: str = "ternary",
    uncertain_value: int = 0,
) -> np.ndarray:
    output_mode = str(output_mode).lower()
    if output_mode == "ternary":
        return dual_threshold_binarize(
            vector=vector,
            tau=tau,
            delta=delta,
            uncertain_value=uncertain_value,
        )
    if output_mode == "binary":
        uncertain_binary = int(uncertain_value)
        if uncertain_binary not in {0, 1}:
            raise ValueError("binary output mode requires uncertain_value to be 0 or 1")
        ternary = dual_threshold_binarize(
            vector=vector,
            tau=tau,
            delta=delta,
            uncertain_value=0,
        )
        return ternary_to_binary(ternary, uncertain_to=uncertain_binary)
    raise ValueError(f"unsupported output mode: {output_mode}")


def build_chaotic_dual_threshold_template(
    embedding: np.ndarray,
    tau: np.ndarray,
    delta: np.ndarray,
    user_id: str,
    version_id: str,
    master_key: str,
    map_name: str = "logistic",
    burn_in: int = 200,
    output_mode: str = "ternary",
    uncertain_value: int = 0,
    selected_indices: np.ndarray | None = None,
    dimension_weights: np.ndarray | None = None,
    return_metadata: bool = False,
) -> np.ndarray | dict[str, Any]:
    embedding = np.asarray(embedding, dtype=np.float32)
    tau = np.asarray(tau, dtype=np.float32)
    delta = np.asarray(delta, dtype=np.float32)

    if embedding.shape != tau.shape or embedding.shape != delta.shape:
        raise ValueError(
            f"shape mismatch before permutation: embedding={embedding.shape}, tau={tau.shape}, delta={delta.shape}"
        )

    if selected_indices is not None:
        selected_indices = np.asarray(selected_indices, dtype=np.int64)
        embedding = embedding[selected_indices]
        tau = tau[selected_indices]
        delta = delta[selected_indices]
        if dimension_weights is not None:
            dimension_weights = np.asarray(dimension_weights, dtype=np.float32)[selected_indices]

    permutation = build_chaos_permutation(
        length=len(embedding),
        user_id=user_id,
        version_id=version_id,
        master_key=master_key,
        map_name=map_name,
        burn_in=burn_in,
        stream_id="dual_threshold_permutation",
    )
    permuted_embedding = apply_permutation(embedding, permutation)
    permuted_tau = apply_permutation(tau, permutation)
    permuted_delta = apply_permutation(delta, permutation)
    template = build_dual_threshold_template(
        vector=permuted_embedding,
        tau=permuted_tau,
        delta=permuted_delta,
        output_mode=output_mode,
        uncertain_value=uncertain_value,
    )
    if not return_metadata:
        return template

    permuted_weights = None
    if dimension_weights is not None:
        permuted_weights = apply_permutation(np.asarray(dimension_weights, dtype=np.float32), permutation)

    return {
        "template": np.asarray(template),
        "weights": None if permuted_weights is None else permuted_weights.astype(np.float32, copy=False),
        "permutation": permutation.astype(np.int32, copy=False),
        "tau": permuted_tau.astype(np.float32, copy=False),
        "delta": permuted_delta.astype(np.float32, copy=False),
    }

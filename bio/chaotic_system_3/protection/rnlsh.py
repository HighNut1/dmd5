from __future__ import annotations

from typing import Any

import numpy as np

from bio.chaotic_system_3.chaos.permutation import apply_permutation, build_chaos_permutation
from bio.chaotic_system_3.chaos.projection import (
    apply_projection,
    bits_to_bucket_ids,
    bucket_weights_from_bit_weights,
    build_hyperplanes,
    build_orthogonal_projection,
)


def build_rnlsh_template(
    embedding: np.ndarray,
    hyperplanes: np.ndarray,
    bucket_bits: int = 4,
    normalize_projected: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    embedding = np.asarray(embedding, dtype=np.float32)
    hyperplanes = np.asarray(hyperplanes, dtype=np.float32)

    projected = embedding
    if normalize_projected:
        projected_norm = float(np.linalg.norm(projected))
        if projected_norm > 1e-12:
            projected = projected / projected_norm

    projections = np.matmul(projected, hyperplanes)
    bits = (projections >= 0.0).astype(np.uint8)
    buckets = bits_to_bucket_ids(bits, bucket_bits=bucket_bits)
    return buckets, bits, projections.astype(np.float32, copy=False)


def estimate_bucket_weights(
    dimension_weights: np.ndarray,
    projection: np.ndarray,
    hyperplanes: np.ndarray,
    bucket_bits: int,
) -> np.ndarray:
    dimension_weights = np.asarray(dimension_weights, dtype=np.float32)
    projection = np.asarray(projection, dtype=np.float32)
    hyperplanes = np.asarray(hyperplanes, dtype=np.float32)

    effective_matrix = np.matmul(projection, hyperplanes)
    magnitudes = np.abs(effective_matrix)
    numerator = np.sum(magnitudes * dimension_weights.reshape(-1, 1), axis=0)
    denominator = np.sum(magnitudes, axis=0) + 1e-12
    bit_weights = (numerator / denominator).astype(np.float32, copy=False)
    return bucket_weights_from_bit_weights(bit_weights, bucket_bits=bucket_bits)


def build_chaotic_rnlsh_template(
    embedding: np.ndarray,
    user_id: str,
    version_id: str,
    master_key: str,
    map_name: str = "logistic",
    burn_in: int = 200,
    projection_dim: int = 512,
    num_hyperplanes: int = 256,
    bucket_bits: int = 4,
    normalize_projected: bool = True,
    selected_indices: np.ndarray | None = None,
    dimension_weights: np.ndarray | None = None,
    return_metadata: bool = False,
) -> tuple[np.ndarray, np.ndarray] | dict[str, Any]:
    embedding = np.asarray(embedding, dtype=np.float32)
    if selected_indices is not None:
        selected_indices = np.asarray(selected_indices, dtype=np.int64)
        embedding = embedding[selected_indices]
        if dimension_weights is not None:
            dimension_weights = np.asarray(dimension_weights, dtype=np.float32)[selected_indices]

    permutation = build_chaos_permutation(
        length=len(embedding),
        user_id=user_id,
        version_id=version_id,
        master_key=master_key,
        map_name=map_name,
        burn_in=burn_in,
        stream_id="rnlsh_permutation",
    )
    permuted = apply_permutation(embedding, permutation)
    if dimension_weights is not None:
        dimension_weights = apply_permutation(np.asarray(dimension_weights, dtype=np.float32), permutation)

    projection = build_orthogonal_projection(
        input_dim=len(permuted),
        output_dim=projection_dim,
        user_id=user_id,
        version_id=version_id,
        master_key=master_key,
        map_name=map_name,
        burn_in=burn_in,
        stream_id="rnlsh_projection",
    )
    projected = apply_projection(permuted, projection)
    hyperplanes = build_hyperplanes(
        dim=projection_dim,
        num_hyperplanes=num_hyperplanes,
        user_id=user_id,
        version_id=version_id,
        master_key=master_key,
        map_name=map_name,
        burn_in=burn_in,
    )
    template, bits, _ = build_rnlsh_template(
        embedding=projected,
        hyperplanes=hyperplanes,
        bucket_bits=bucket_bits,
        normalize_projected=normalize_projected,
    )
    if not return_metadata:
        return template, bits

    bucket_weights = None
    if dimension_weights is not None:
        bucket_weights = estimate_bucket_weights(
            dimension_weights=dimension_weights,
            projection=projection,
            hyperplanes=hyperplanes,
            bucket_bits=bucket_bits,
        )

    return {
        "template": template.astype(np.int16, copy=False),
        "weights": None if bucket_weights is None else bucket_weights.astype(np.float32, copy=False),
        "bits": bits.astype(np.uint8, copy=False),
        "permutation": permutation.astype(np.int32, copy=False),
    }

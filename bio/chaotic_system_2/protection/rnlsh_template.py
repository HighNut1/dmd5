from __future__ import annotations

import numpy as np

from bio.chaotic_system_2.chaos.chaos_utils import generate_chaos_sequence, sequence_to_matrix
from bio.chaotic_system_2.chaos.orthogonal_proj import apply_orthogonal_projection, build_orthogonal_projection
from bio.chaotic_system_2.chaos.permutation import apply_permutation, build_chaos_permutation
from bio.chaotic_system_2.chaos.seed_manager import build_chaos_seed


def build_hyperplanes(
    dim: int,
    num_hyperplanes: int,
    user_id: str,
    version_id: str,
    master_key: str,
    map_name: str = "logistic",
    burn_in: int = 256,
    stream_id: str = "rnlsh_hyperplanes",
) -> np.ndarray:
    dim = int(dim)
    num_hyperplanes = int(num_hyperplanes)
    seed = build_chaos_seed(
        user_id=user_id,
        version_id=version_id,
        master_key=master_key,
        map_name=map_name,
        stream_id=stream_id,
        burn_in=burn_in,
    )
    sequence = generate_chaos_sequence(seed, length=dim * num_hyperplanes * 2)
    hyperplanes = sequence_to_matrix(sequence, rows=dim, cols=num_hyperplanes, distribution="gaussian")
    norms = np.linalg.norm(hyperplanes, axis=0, keepdims=True) + 1e-12
    return (hyperplanes / norms).astype(np.float32, copy=False)


def bits_to_bucket_ids(bits: np.ndarray, bucket_bits: int = 4) -> np.ndarray:
    bits = np.asarray(bits, dtype=np.uint8)
    bucket_bits = int(bucket_bits)
    if bucket_bits <= 0:
        raise ValueError("bucket_bits must be positive")

    remainder = len(bits) % bucket_bits
    if remainder != 0:
        pad_width = bucket_bits - remainder
        bits = np.pad(bits, (0, pad_width), mode="constant", constant_values=0)

    grouped = bits.reshape(-1, bucket_bits)
    weights = (2 ** np.arange(bucket_bits - 1, -1, -1, dtype=np.int32)).reshape(1, -1)
    buckets = np.sum(grouped.astype(np.int32) * weights, axis=1)
    return buckets.astype(np.int16, copy=False)


def build_rnlsh_template(
    embedding: np.ndarray,
    hyperplanes: np.ndarray,
    bucket_bits: int = 4,
    normalize_projected: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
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
    return buckets, bits


def build_chaotic_rnlsh_template(
    embedding: np.ndarray,
    user_id: str,
    version_id: str,
    master_key: str,
    map_name: str = "logistic",
    burn_in: int = 256,
    projection_dim: int = 512,
    num_hyperplanes: int = 256,
    bucket_bits: int = 4,
    normalize_projected: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    embedding = np.asarray(embedding, dtype=np.float32)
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
    projected = apply_orthogonal_projection(permuted, projection)
    hyperplanes = build_hyperplanes(
        dim=projection_dim,
        num_hyperplanes=num_hyperplanes,
        user_id=user_id,
        version_id=version_id,
        master_key=master_key,
        map_name=map_name,
        burn_in=burn_in,
    )
    return build_rnlsh_template(
        embedding=projected,
        hyperplanes=hyperplanes,
        bucket_bits=bucket_bits,
        normalize_projected=normalize_projected,
    )

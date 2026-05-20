from __future__ import annotations

import functools

import numpy as np

from bio.chaotic_system_3.chaos.chaos_utils import generate_chaos_sequence, sequence_to_matrix
from bio.chaotic_system_3.chaos.seed_manager import build_chaos_seed


@functools.lru_cache(maxsize=None)
def build_orthogonal_projection(
    input_dim: int,
    output_dim: int,
    user_id: str,
    version_id: str,
    master_key: str,
    map_name: str = "logistic",
    burn_in: int = 200,
    stream_id: str = "orthogonal_projection",
) -> np.ndarray:
    input_dim = int(input_dim)
    output_dim = int(output_dim)
    if input_dim <= 0 or output_dim <= 0:
        raise ValueError("projection dimensions must be positive")
    if output_dim > input_dim:
        raise ValueError(f"output_dim must not exceed input_dim: {output_dim} > {input_dim}")

    seed = build_chaos_seed(
        user_id=user_id,
        version_id=version_id,
        master_key=master_key,
        map_name=map_name,
        stream_id=stream_id,
        burn_in=burn_in,
    )
    sequence = generate_chaos_sequence(seed, length=input_dim * output_dim * 2)
    random_matrix = sequence_to_matrix(sequence, rows=input_dim, cols=output_dim, distribution="gaussian")

    q, r = np.linalg.qr(random_matrix, mode="reduced")
    diag = np.sign(np.diag(r))
    diag[diag == 0] = 1.0
    q = q * diag.reshape(1, -1)
    return q.astype(np.float32, copy=False)


def apply_projection(vector: np.ndarray, projection: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float32)
    projection = np.asarray(projection, dtype=np.float32)
    return np.matmul(vector, projection).astype(np.float32, copy=False)


@functools.lru_cache(maxsize=None)
def build_hyperplanes(
    dim: int,
    num_hyperplanes: int,
    user_id: str,
    version_id: str,
    master_key: str,
    map_name: str = "logistic",
    burn_in: int = 200,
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
        bits = np.pad(bits, (0, bucket_bits - remainder), mode="constant", constant_values=0)

    grouped = bits.reshape(-1, bucket_bits)
    weights = (2 ** np.arange(bucket_bits - 1, -1, -1, dtype=np.int32)).reshape(1, -1)
    buckets = np.sum(grouped.astype(np.int32) * weights, axis=1)
    return buckets.astype(np.int16, copy=False)


def bucket_weights_from_bit_weights(bit_weights: np.ndarray, bucket_bits: int) -> np.ndarray:
    bit_weights = np.asarray(bit_weights, dtype=np.float32)
    bucket_bits = int(bucket_bits)
    if bucket_bits <= 0:
        raise ValueError("bucket_bits must be positive")

    remainder = len(bit_weights) % bucket_bits
    if remainder != 0:
        bit_weights = np.pad(bit_weights, (0, bucket_bits - remainder), mode="edge")

    grouped = bit_weights.reshape(-1, bucket_bits)
    return np.mean(grouped, axis=1).astype(np.float32, copy=False)

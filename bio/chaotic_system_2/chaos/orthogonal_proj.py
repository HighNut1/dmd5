from __future__ import annotations

import numpy as np

from bio.chaotic_system_2.chaos.chaos_utils import generate_chaos_sequence, sequence_to_matrix
from bio.chaotic_system_2.chaos.seed_manager import build_chaos_seed


def build_orthogonal_projection(
    input_dim: int,
    output_dim: int,
    user_id: str,
    version_id: str,
    master_key: str,
    map_name: str = "logistic",
    burn_in: int = 256,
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


def apply_orthogonal_projection(vector: np.ndarray, projection: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float32)
    projection = np.asarray(projection, dtype=np.float32)
    return np.matmul(vector, projection).astype(np.float32, copy=False)

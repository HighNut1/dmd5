from __future__ import annotations

import functools

import numpy as np

from bio.chaotic_system_3.chaos.chaos_utils import generate_chaos_sequence, sequence_to_permutation
from bio.chaotic_system_3.chaos.seed_manager import build_chaos_seed


@functools.lru_cache(maxsize=None)
def build_chaos_permutation(
    length: int,
    user_id: str,
    version_id: str,
    master_key: str,
    map_name: str = "logistic",
    burn_in: int = 200,
    stream_id: str = "permutation",
) -> np.ndarray:
    seed = build_chaos_seed(
        user_id=user_id,
        version_id=version_id,
        master_key=master_key,
        map_name=map_name,
        stream_id=stream_id,
        burn_in=burn_in,
    )
    sequence = generate_chaos_sequence(seed, length=int(length))
    return sequence_to_permutation(sequence)


def apply_permutation(vector: np.ndarray, permutation: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector)
    permutation = np.asarray(permutation, dtype=np.int64)
    return vector[permutation]


def invert_permutation(permutation: np.ndarray) -> np.ndarray:
    permutation = np.asarray(permutation, dtype=np.int64)
    inverse = np.empty_like(permutation)
    inverse[permutation] = np.arange(len(permutation), dtype=np.int64)
    return inverse

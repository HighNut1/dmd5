from __future__ import annotations

import numpy as np

from chaos.chaos_utils import argsort_permutation, generate_chaos_sequence
from chaos.seed_manager import build_chaos_seed


def build_chaos_permutation(
    length: int,
    user_id: str,
    version_id: str,
    master_key: str,
    map_name: str = "logistic",
    burn_in: int = 256,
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
    return argsort_permutation(sequence)

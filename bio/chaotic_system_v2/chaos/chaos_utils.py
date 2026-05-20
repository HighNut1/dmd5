from __future__ import annotations

import numpy as np

from chaos.chaos_maps import get_chaos_map
from chaos.seed_manager import ChaosSeed


def generate_chaos_sequence(
    seed: ChaosSeed,
    length: int,
    discard: int = 0,
) -> np.ndarray:
    if int(length) <= 0:
        raise ValueError("length must be positive")

    chaos_map = get_chaos_map(seed.map_name)
    x = float(seed.initial_state)
    total_discard = int(seed.burn_in) + int(discard)

    for _ in range(total_discard):
        x = chaos_map.step(x, seed.parameter)

    sequence = np.empty(int(length), dtype=np.float64)
    for index in range(int(length)):
        x = chaos_map.step(x, seed.parameter)
        sequence[index] = x
    return sequence


def argsort_permutation(sequence: np.ndarray) -> np.ndarray:
    sequence = np.asarray(sequence, dtype=np.float64)
    return np.argsort(sequence, kind="mergesort").astype(np.int64, copy=False)

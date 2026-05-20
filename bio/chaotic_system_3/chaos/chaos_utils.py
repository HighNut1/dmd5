from __future__ import annotations

import math

import numpy as np

from bio.chaotic_system_3.chaos.chaos_maps import get_chaos_map
from bio.chaotic_system_3.chaos.seed_manager import ChaosSeed


def generate_chaos_sequence(seed: ChaosSeed, length: int, discard: int = 0) -> np.ndarray:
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


def minmax_normalize(sequence: np.ndarray) -> np.ndarray:
    sequence = np.asarray(sequence, dtype=np.float64)
    min_value = float(np.min(sequence))
    max_value = float(np.max(sequence))
    if max_value - min_value <= 1e-12:
        return np.zeros_like(sequence, dtype=np.float64)
    return (sequence - min_value) / (max_value - min_value)


def zscore_normalize(sequence: np.ndarray) -> np.ndarray:
    sequence = np.asarray(sequence, dtype=np.float64)
    mean = float(np.mean(sequence))
    std = float(np.std(sequence))
    if std <= 1e-12:
        return np.zeros_like(sequence, dtype=np.float64)
    return (sequence - mean) / std


def sequence_to_permutation(sequence: np.ndarray) -> np.ndarray:
    return np.argsort(np.asarray(sequence, dtype=np.float64), kind="mergesort").astype(np.int64, copy=False)


def unit_to_signed(sequence: np.ndarray) -> np.ndarray:
    sequence = np.asarray(sequence, dtype=np.float64)
    return 2.0 * sequence - 1.0


def sequence_to_gaussian(sequence: np.ndarray) -> np.ndarray:
    sequence = np.asarray(sequence, dtype=np.float64)
    if len(sequence) < 2:
        raise ValueError("sequence must contain at least two values for Box-Muller transform")

    usable_length = len(sequence) if len(sequence) % 2 == 0 else len(sequence) - 1
    u1 = np.clip(sequence[:usable_length:2], 1e-12, 1.0 - 1e-12)
    u2 = np.clip(sequence[1:usable_length:2], 1e-12, 1.0 - 1e-12)

    radius = np.sqrt(-2.0 * np.log(u1))
    angle = 2.0 * math.pi * u2
    z0 = radius * np.cos(angle)
    z1 = radius * np.sin(angle)

    gaussian = np.empty(usable_length, dtype=np.float64)
    gaussian[0::2] = z0
    gaussian[1::2] = z1
    return gaussian


def sequence_to_matrix(
    sequence: np.ndarray,
    rows: int,
    cols: int,
    distribution: str = "gaussian",
) -> np.ndarray:
    rows = int(rows)
    cols = int(cols)
    total = rows * cols

    if distribution == "gaussian":
        values = sequence_to_gaussian(sequence)
    elif distribution == "signed":
        values = unit_to_signed(sequence)
    else:
        raise ValueError(f"unsupported distribution: {distribution}")

    if len(values) < total:
        raise ValueError(f"sequence too short for matrix: need {total}, got {len(values)}")
    return values[:total].reshape(rows, cols).astype(np.float32, copy=False)

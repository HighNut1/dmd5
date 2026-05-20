from __future__ import annotations

import numpy as np

from bio.chaotic_system_2.chaos.permutation import apply_permutation, build_chaos_permutation


def sliding_window_indices(length: int, window_size: int, stride: int) -> list[tuple[int, int]]:
    length = int(length)
    window_size = int(window_size)
    stride = int(stride)
    if window_size <= 0 or stride <= 0:
        raise ValueError("window_size and stride must be positive")
    if window_size > length:
        raise ValueError(f"window_size={window_size} exceeds length={length}")

    windows: list[tuple[int, int]] = []
    start = 0
    while start + window_size <= length:
        windows.append((start, start + window_size))
        start += stride
    return windows


def build_iom_template(
    embedding: np.ndarray,
    window_size: int = 8,
    stride: int = 4,
    selector: str = "argmax",
) -> np.ndarray:
    embedding = np.asarray(embedding, dtype=np.float32)
    selector = str(selector).lower()
    if selector not in {"argmax", "argmin"}:
        raise ValueError(f"unsupported selector: {selector}")

    windows = sliding_window_indices(len(embedding), window_size=window_size, stride=stride)
    indices = np.empty(len(windows), dtype=np.int16)

    for index, (start, end) in enumerate(windows):
        chunk = embedding[start:end]
        if selector == "argmax":
            indices[index] = int(np.argmax(chunk))
        else:
            indices[index] = int(np.argmin(chunk))
    return indices


def build_chaotic_iom_template(
    embedding: np.ndarray,
    user_id: str,
    version_id: str,
    master_key: str,
    map_name: str = "logistic",
    burn_in: int = 256,
    window_size: int = 8,
    stride: int = 4,
    selector: str = "argmax",
) -> np.ndarray:
    embedding = np.asarray(embedding, dtype=np.float32)
    permutation = build_chaos_permutation(
        length=len(embedding),
        user_id=user_id,
        version_id=version_id,
        master_key=master_key,
        map_name=map_name,
        burn_in=burn_in,
        stream_id="iom_permutation",
    )
    permuted = apply_permutation(embedding, permutation)
    return build_iom_template(
        permuted,
        window_size=window_size,
        stride=stride,
        selector=selector,
    )

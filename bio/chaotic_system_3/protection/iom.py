from __future__ import annotations

from typing import Any

import numpy as np

from bio.chaotic_system_3.chaos.permutation import apply_permutation, build_chaos_permutation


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


def aggregate_window_weights(weights: np.ndarray, window_size: int, stride: int) -> np.ndarray:
    weights = np.asarray(weights, dtype=np.float32)
    windows = sliding_window_indices(len(weights), window_size=window_size, stride=stride)
    aggregated = np.empty(len(windows), dtype=np.float32)
    for index, (start, end) in enumerate(windows):
        aggregated[index] = float(np.mean(weights[start:end]))
    return aggregated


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
        indices[index] = int(np.argmax(chunk) if selector == "argmax" else np.argmin(chunk))
    return indices


def build_chaotic_iom_template(
    embedding: np.ndarray,
    user_id: str,
    version_id: str,
    master_key: str,
    map_name: str = "logistic",
    burn_in: int = 200,
    window_size: int = 8,
    stride: int = 4,
    selector: str = "argmax",
    selected_indices: np.ndarray | None = None,
    dimension_weights: np.ndarray | None = None,
    return_metadata: bool = False,
) -> np.ndarray | dict[str, Any]:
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
        stream_id="iom_permutation",
    )
    permuted = apply_permutation(embedding, permutation)
    template = build_iom_template(
        permuted,
        window_size=window_size,
        stride=stride,
        selector=selector,
    )
    if not return_metadata:
        return template

    window_weights = None
    if dimension_weights is not None:
        permuted_weights = apply_permutation(dimension_weights, permutation)
        window_weights = aggregate_window_weights(permuted_weights, window_size=window_size, stride=stride)

    return {
        "template": template.astype(np.int16, copy=False),
        "weights": None if window_weights is None else window_weights.astype(np.float32, copy=False),
        "permutation": permutation.astype(np.int32, copy=False),
    }

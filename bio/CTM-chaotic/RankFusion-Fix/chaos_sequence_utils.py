from __future__ import annotations

import hashlib
import json
from typing import Any

import numpy as np


EPS = 1e-6


def _canonical_item(item: Any) -> str:
    return json.dumps(item, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def stable_hash_to_float_seed(*items: Any) -> float:
    """Map arbitrary items to a process-stable seed in (0, 1)."""
    payload = "||".join(_canonical_item(item) for item in items).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    value = int.from_bytes(digest[:16], byteorder="big", signed=False)
    seed = (value + 0.5) / float(1 << 128)
    return float(np.clip(seed, EPS, 1.0 - EPS))


def stable_hash_to_uint64(*items: Any) -> int:
    payload = "||".join(_canonical_item(item) for item in items).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=False)


def logistic_sequence(seed: float, length: int, r: float = 3.99, burn_in: int = 200) -> np.ndarray:
    length = int(length)
    if length < 0:
        raise ValueError("length must be non-negative")
    x = float(np.clip(seed, EPS, 1.0 - EPS))
    out = np.empty(length, dtype=np.float64)
    for step in range(int(burn_in) + length):
        x = float(r) * x * (1.0 - x)
        x = float(np.clip(x, 0.0, 1.0))
        if step >= int(burn_in):
            out[step - int(burn_in)] = x
    return out.astype(np.float32, copy=False)


def tent_sequence(seed: float, length: int, mu: float = 1.999, burn_in: int = 200) -> np.ndarray:
    length = int(length)
    if length < 0:
        raise ValueError("length must be non-negative")
    x = float(np.clip(seed, EPS, 1.0 - EPS))
    out = np.empty(length, dtype=np.float64)
    for step in range(int(burn_in) + length):
        if x < 0.5:
            x = float(mu) * x
        else:
            x = float(mu) * (1.0 - x)
        x = float(np.clip(x, 0.0, 1.0))
        if step >= int(burn_in):
            out[step - int(burn_in)] = x
    return out.astype(np.float32, copy=False)


def chebyshev_sequence(seed: float, length: int, order: int = 3, burn_in: int = 200) -> np.ndarray:
    length = int(length)
    if length < 0:
        raise ValueError("length must be non-negative")
    x = 2.0 * float(np.clip(seed, EPS, 1.0 - EPS)) - 1.0
    x = float(np.clip(x, -1.0 + EPS, 1.0 - EPS))
    out = np.empty(length, dtype=np.float64)
    for step in range(int(burn_in) + length):
        x = float(np.cos(int(order) * np.arccos(np.clip(x, -1.0, 1.0))))
        x = float(np.clip(x, -1.0, 1.0))
        if step >= int(burn_in):
            out[step - int(burn_in)] = 0.5 * (x + 1.0)
    return out.astype(np.float32, copy=False)


def chaos_sequence(seed: float, length: int, map_type: str, params: dict[str, Any] | None = None) -> np.ndarray:
    params = dict(params or {})
    map_type = str(map_type).lower()
    burn_in = int(params.get("burn_in", 200))
    if map_type == "logistic":
        return logistic_sequence(seed, length, r=float(params.get("r", 3.99)), burn_in=burn_in)
    if map_type == "tent":
        return tent_sequence(seed, length, mu=float(params.get("mu", 1.999)), burn_in=burn_in)
    if map_type == "chebyshev":
        return chebyshev_sequence(seed, length, order=int(params.get("order", 3)), burn_in=burn_in)
    raise ValueError(f"unsupported map_type: {map_type}")


def chaos_permutation(seed: float, dim: int, map_type: str, params: dict[str, Any] | None = None) -> np.ndarray:
    dim = int(dim)
    if dim <= 0:
        raise ValueError("dim must be positive")
    seq = chaos_sequence(seed, dim, map_type, params)
    return np.argsort(seq, kind="mergesort").astype(np.int64, copy=False)


def select_chaos_bits(
    user_id: str,
    ctm_seed: str,
    dim: int,
    G: int,
    map_type: str,
    params: dict[str, Any] | None = None,
) -> np.ndarray:
    dim = int(dim)
    G = int(G)
    if G <= 0:
        raise ValueError("G must be positive")
    if G > dim:
        raise ValueError(f"G={G} cannot exceed dim={dim}")
    params = dict(params or {})
    seed = stable_hash_to_float_seed(str(user_id), str(ctm_seed), str(map_type), params)
    perm = chaos_permutation(seed, dim, map_type, params)
    return perm[:G].astype(np.int64, copy=False)

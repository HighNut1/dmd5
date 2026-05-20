from __future__ import annotations

from typing import Any

import numpy as np


def pick_first_key(keys: list[str], candidates: list[str]) -> str | None:
    key_set = set(keys)
    for name in candidates:
        if name in key_set:
            return name
    return None


def normalize_hard_binary(raw: np.ndarray) -> tuple[np.ndarray, str]:
    arr = np.asarray(raw)
    if arr.ndim != 2:
        raise ValueError(f"hard binary array must be 2-D, got shape={arr.shape}")
    finite = arr[np.isfinite(arr)] if np.issubdtype(arr.dtype, np.number) else arr.reshape(-1)
    unique_preview = sorted({str(x) for x in np.unique(finite[: min(finite.size, 100000)]).tolist()})[:10]
    if np.issubdtype(arr.dtype, np.number):
        mn = float(np.nanmin(arr))
        mx = float(np.nanmax(arr))
        if mn >= 0.0 and mx <= 1.0:
            pm1 = np.where(arr > 0, 1, -1).astype(np.int8, copy=False)
            return pm1, "{0,1}->{-1,+1}"
        pm1 = np.where(arr >= 0, 1, -1).astype(np.int8, copy=False)
        if mn >= -1.0 and mx <= 1.0:
            return pm1, "{-1,+1}/signed->kept_as_pm1"
        return pm1, f"numeric_sign_threshold; unique_preview={unique_preview}"
    raise ValueError(f"unsupported hard binary dtype={arr.dtype}")


def hard_from_z(z: np.ndarray) -> np.ndarray:
    arr = np.asarray(z, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"z array must be 2-D, got shape={arr.shape}")
    return np.where(arr >= 0.0, 1, -1).astype(np.int8, copy=False)


def normalize_binary_fields(npz: Any) -> tuple[np.ndarray, np.ndarray | None, dict[str, Any]]:
    keys = list(npz.files)
    z_key = pick_first_key(keys, ["z_prebinary", "z_global", "embeddings", "norm_embeddings"])
    hard_key = pick_first_key(keys, ["hard_binary", "hard_global", "binary"])
    z = np.asarray(npz[z_key], dtype=np.float32) if z_key is not None else None
    audit: dict[str, Any] = {
        "available_keys": keys,
        "z_field": z_key,
        "hard_field": hard_key,
        "hard_generated_from_sign_z": False,
    }
    if hard_key is not None:
        hard_pm1, mode = normalize_hard_binary(np.asarray(npz[hard_key]))
        audit["hard_normalization"] = mode
    elif z is not None:
        hard_pm1 = hard_from_z(z)
        audit["hard_generated_from_sign_z"] = True
        audit["hard_normalization"] = "sign(z>=0)->{-1,+1}"
    else:
        raise ValueError("no z or hard binary field found")
    if z is None:
        audit["z_available"] = False
    else:
        audit["z_available"] = True
        audit["z_shape"] = list(z.shape)
    audit["hard_shape"] = list(hard_pm1.shape)
    audit["hard_values"] = sorted({int(x) for x in np.unique(hard_pm1).tolist()})
    return hard_pm1, z, audit

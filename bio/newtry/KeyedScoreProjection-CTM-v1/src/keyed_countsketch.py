from __future__ import annotations

import base64
import hashlib
from functools import lru_cache
from typing import Any

import numpy as np

from . import BETA_SOFT, SELECTED_G, TAU_TERNARY


MASTER_KEY = "ksp_ctm_v1_master_key_frozen_20260521"


def seed_from(*parts: object) -> int:
    text = "|".join(str(part) for part in parts)
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "big", signed=False)


@lru_cache(maxsize=200000)
def sketch_map(user_id: str, version_id: str, component: str, m: int, g: int = SELECTED_G, master_key: str = MASTER_KEY) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed_from(master_key, user_id, version_id, component, m, g))
    h = rng.integers(0, int(m), size=int(g), endpoint=False, dtype=np.int64)
    signs = rng.integers(0, 2, size=int(g), endpoint=False, dtype=np.int8)
    r = (signs * 2 - 1).astype(np.float32)
    return h, r


def selected_features(z_sel: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    z_sel = np.asarray(z_sel, dtype=np.float32)
    soft = np.tanh(float(BETA_SOFT) * z_sel).astype(np.float32, copy=False)
    active = (np.abs(z_sel) >= float(TAU_TERNARY)).astype(np.float32)
    ternary = np.where(z_sel >= 0.0, 1.0, -1.0).astype(np.float32) * active
    return soft, ternary, active


def sketch_one(z_sel: np.ndarray, user_id: str, version_id: str, m: int) -> dict[str, np.ndarray]:
    soft, ternary, active = selected_features(z_sel)
    out: dict[str, np.ndarray] = {}
    for name, values in (("soft", soft), ("ternary", ternary), ("active", active)):
        h, r = sketch_map(str(user_id), str(version_id), name, int(m), int(values.size))
        out[name] = np.bincount(h, weights=(r * values).astype(np.float32), minlength=int(m)).astype(np.float32)
    return out


def sketch_many(z_selected: np.ndarray, user_id: str, version_id: str, m: int) -> dict[str, np.ndarray]:
    z_selected = np.asarray(z_selected, dtype=np.float32)
    out = {
        "soft": np.zeros((z_selected.shape[0], int(m)), dtype=np.float32),
        "ternary": np.zeros((z_selected.shape[0], int(m)), dtype=np.float32),
        "active": np.zeros((z_selected.shape[0], int(m)), dtype=np.float32),
    }
    for row_idx in range(z_selected.shape[0]):
        sk = sketch_one(z_selected[row_idx], user_id, version_id, int(m))
        for key in out:
            out[key][row_idx] = sk[key]
    return out


def fit_quant_scales(sketches: list[dict[str, np.ndarray]], q_bits: int | None) -> dict[str, Any]:
    if q_bits is None:
        return {"q_bits": None, "scales": {}, "source": "float_unquantized"}
    scales: dict[str, float] = {}
    for comp in ("soft", "ternary", "active"):
        vals = np.concatenate([np.abs(item[comp]).ravel() for item in sketches]).astype(np.float32)
        scale = float(np.percentile(vals, 99.5))
        scales[comp] = max(scale, 1e-6)
    return {"q_bits": int(q_bits), "scales": scales, "source": "calibration_validation_only"}


def quantize(sketch: np.ndarray, comp: str, quant: dict[str, Any]) -> np.ndarray:
    q_bits = quant.get("q_bits")
    if q_bits is None:
        return np.asarray(sketch, dtype=np.float32)
    max_int = (1 << (int(q_bits) - 1)) - 1
    scale = float(quant["scales"][comp])
    clipped = np.clip(np.asarray(sketch, dtype=np.float32), -scale, scale)
    return np.rint(clipped / scale * max_int).astype(np.int16)


def dequantize(qsketch: np.ndarray, comp: str, quant: dict[str, Any]) -> np.ndarray:
    q_bits = quant.get("q_bits")
    if q_bits is None:
        return np.asarray(qsketch, dtype=np.float32)
    max_int = (1 << (int(q_bits) - 1)) - 1
    scale = float(quant["scales"][comp])
    return (np.asarray(qsketch, dtype=np.float32) / float(max_int) * scale).astype(np.float32)


def quantize_dequantize(sketch: np.ndarray, comp: str, quant: dict[str, Any]) -> np.ndarray:
    return dequantize(quantize(sketch, comp, quant), comp, quant)


def encode_quantized(values: np.ndarray) -> str:
    arr = np.asarray(values, dtype=np.int16)
    return base64.b64encode(arr.tobytes()).decode("ascii")


def sketch_hash(sketches: dict[str, np.ndarray]) -> str:
    digest = hashlib.sha256()
    for key in ("soft", "ternary", "active"):
        digest.update(np.asarray(sketches[key]).tobytes())
    return digest.hexdigest()


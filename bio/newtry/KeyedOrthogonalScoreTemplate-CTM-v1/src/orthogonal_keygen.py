from __future__ import annotations

import hashlib
from functools import lru_cache
from typing import Any

import numpy as np

from . import RESULTS_DIR, SELECTED_G, write_json


MASTER_KEY = "kost_ctm_v1_master_key_frozen_20260521"


def seed_from(*parts: object) -> int:
    text = "|".join(str(part) for part in parts)
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "big", signed=False)


def _rng(*parts: object) -> np.random.Generator:
    return np.random.default_rng(seed_from(MASTER_KEY, *parts))


@lru_cache(maxsize=64)
def hadamard_matrix(n: int) -> np.ndarray:
    if n < 1 or (n & (n - 1)) != 0:
        raise ValueError(f"Hadamard size must be power of two, got {n}")
    h = np.array([[1.0]], dtype=np.float32)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]]).astype(np.float32, copy=False)
    return h / np.sqrt(float(n))


def features_from_z(z_sel: np.ndarray) -> dict[str, np.ndarray]:
    z_sel = np.asarray(z_sel, dtype=np.float32)
    active = (np.abs(z_sel) >= 0.02).astype(np.float32)
    return {
        "soft": np.tanh(10.0 * z_sel).astype(np.float32),
        "ternary": np.where(z_sel >= 0.0, 1.0, -1.0).astype(np.float32) * active,
        "active": active,
    }


@lru_cache(maxsize=200000)
def signed_permutation_params(user_id: str, version_id: str, component: str, dim: int = SELECTED_G) -> tuple[np.ndarray, np.ndarray]:
    rng = _rng("signed_permutation", user_id, version_id, component, dim)
    perm = rng.permutation(int(dim)).astype(np.int64)
    signs = rng.choice(np.asarray([-1.0, 1.0], dtype=np.float32), size=int(dim)).astype(np.float32)
    return perm, signs


def apply_signed_permutation(x: np.ndarray, user_id: str, version_id: str, component: str, m: int | None = None) -> np.ndarray:
    perm, signs = signed_permutation_params(str(user_id), str(version_id), component, int(x.shape[-1]))
    y = np.asarray(x, dtype=np.float32)[..., perm] * signs
    return y[..., : int(m)] if m is not None and int(m) < y.shape[-1] else y


@lru_cache(maxsize=200000)
def hadamard_params(user_id: str, version_id: str, component: str, dim: int = SELECTED_G, block: int = 256) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if int(dim) % int(block) != 0:
        raise ValueError("Hadamard block must divide dim")
    rng = _rng("hadamard", user_id, version_id, component, dim, block)
    p1 = rng.permutation(int(dim)).astype(np.int64)
    p2 = rng.permutation(int(dim)).astype(np.int64)
    signs = rng.choice(np.asarray([-1.0, 1.0], dtype=np.float32), size=int(dim)).astype(np.float32)
    return p1, p2, signs


def _block_hadamard_apply(x: np.ndarray, block: int = 256) -> np.ndarray:
    h = hadamard_matrix(int(block))
    arr = np.asarray(x, dtype=np.float32).reshape(-1, int(block))
    return (arr @ h.T).reshape(np.asarray(x).shape).astype(np.float32)


def apply_hadamard(x: np.ndarray, user_id: str, version_id: str, component: str, m: int | None = None) -> np.ndarray:
    p1, p2, signs = hadamard_params(str(user_id), str(version_id), component, int(x.shape[-1]), 256)
    y = np.asarray(x, dtype=np.float32)[..., p1] * signs
    y = _block_hadamard_apply(y, 256)
    y = y[..., p2]
    return y[..., : int(m)] if m is not None and int(m) < y.shape[-1] else y


@lru_cache(maxsize=200000)
def block_orthogonal_matrix(user_id: str, version_id: str, component: str, block_id: int, block_size: int) -> np.ndarray:
    rng = _rng("block_orthogonal", user_id, version_id, component, block_id, block_size)
    mat = rng.normal(size=(int(block_size), int(block_size))).astype(np.float64)
    q, r = np.linalg.qr(mat)
    signs = np.sign(np.diag(r))
    signs[signs == 0] = 1.0
    q = q * signs
    return q.astype(np.float32)


def apply_block_orthogonal(x: np.ndarray, user_id: str, version_id: str, component: str, block_size: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    blocks = []
    for block_id, start in enumerate(range(0, x.shape[-1], int(block_size))):
        mat = block_orthogonal_matrix(str(user_id), str(version_id), component, block_id, int(block_size))
        blocks.append(x[..., start : start + int(block_size)] @ mat)
    return np.concatenate(blocks, axis=-1).astype(np.float32)


def transform_component(x: np.ndarray, candidate: dict[str, Any], user_id: str, version_id: str, component: str) -> np.ndarray:
    transform = candidate["transform"]
    m = int(candidate["M"]) if int(candidate.get("M") or 0) > 0 else None
    if transform in {"oracle", "identity"}:
        y = np.asarray(x, dtype=np.float32)
    elif transform == "signed_permutation":
        y = apply_signed_permutation(x, user_id, version_id, component)
    elif transform in {"hadamard_orthogonal", "compressed_hadamard"}:
        y = apply_hadamard(x, user_id, version_id, component)
    elif transform == "block_orthogonal":
        y = apply_block_orthogonal(x, user_id, version_id, component, int(candidate["block_size"]))
    else:
        raise ValueError(f"unknown transform {transform}")
    if m is not None and m < y.shape[-1]:
        y = y[..., :m]
    return y.astype(np.float32, copy=False)


def fit_quant_scales(vectors: list[dict[str, np.ndarray]], q_bits: int | None) -> dict[str, Any]:
    if q_bits is None:
        return {"q_bits": None, "scales": {}, "source": "float_unquantized"}
    scales: dict[str, float] = {}
    for comp in ("soft", "ternary", "active"):
        vals = np.concatenate([np.abs(item[comp]).ravel() for item in vectors]).astype(np.float32)
        scales[comp] = max(float(np.percentile(vals, 99.5)), 1e-6)
    return {"q_bits": int(q_bits), "scales": scales, "source": "calibration_validation_only"}


def quantize(values: np.ndarray, comp: str, quant: dict[str, Any]) -> np.ndarray:
    q_bits = quant.get("q_bits")
    if q_bits is None:
        return np.asarray(values, dtype=np.float32)
    max_int = (1 << (int(q_bits) - 1)) - 1
    scale = float(quant["scales"][comp])
    return np.rint(np.clip(np.asarray(values, dtype=np.float32), -scale, scale) / scale * max_int).astype(np.int16)


def dequantize(values: np.ndarray, comp: str, quant: dict[str, Any]) -> np.ndarray:
    q_bits = quant.get("q_bits")
    if q_bits is None:
        return np.asarray(values, dtype=np.float32)
    max_int = (1 << (int(q_bits) - 1)) - 1
    scale = float(quant["scales"][comp])
    return (np.asarray(values, dtype=np.float32) / max_int * scale).astype(np.float32)


def quantize_dequantize(values: np.ndarray, comp: str, quant: dict[str, Any]) -> np.ndarray:
    return dequantize(quantize(values, comp, quant), comp, quant)


def transformed_features(z_sel: np.ndarray, candidate: dict[str, Any], user_id: str, version_id: str, quant: dict[str, Any] | None = None) -> dict[str, np.ndarray]:
    feats = features_from_z(z_sel)
    out = {comp: transform_component(vals, candidate, user_id, version_id, comp) for comp, vals in feats.items()}
    if quant is not None:
        out = {comp: quantize_dequantize(vals, comp, quant) for comp, vals in out.items()}
    return out


def _dot_error(candidate: dict[str, Any], version_id: str = "v1") -> tuple[float, float]:
    rng = np.random.default_rng(123)
    x = rng.normal(size=SELECTED_G).astype(np.float32)
    y = rng.normal(size=SELECTED_G).astype(np.float32)
    comp = "soft"
    tx = transform_component(x, candidate, "selftest_user", version_id, comp)
    ty = transform_component(y, candidate, "selftest_user", version_id, comp)
    expected = float(np.dot(x, y))
    actual = float(np.dot(tx, ty))
    denom = max(1.0, abs(expected))
    return abs(actual - expected), abs(actual - expected) / denom


def run_orthogonal_selftest() -> dict[str, Any]:
    candidates = [
        {"candidate": "identity", "transform": "identity", "M": SELECTED_G},
        {"candidate": "signed_permutation", "transform": "signed_permutation", "M": SELECTED_G},
        {"candidate": "hadamard_orthogonal", "transform": "hadamard_orthogonal", "M": SELECTED_G},
        {"candidate": "block32_orthogonal", "transform": "block_orthogonal", "M": SELECTED_G, "block_size": 32},
        {"candidate": "block64_orthogonal", "transform": "block_orthogonal", "M": SELECTED_G, "block_size": 64},
        {"candidate": "compressed_hadamard_m512", "transform": "compressed_hadamard", "M": 512},
    ]
    rows = []
    full_errors = []
    for cand in candidates:
        abs_err, rel_err = _dot_error(cand)
        wrong_abs_err, _ = _dot_error(cand, version_id="wrong_key")
        full_rank = int(cand["M"]) == SELECTED_G
        if full_rank:
            full_errors.append(abs_err)
        rows.append(
            {
                "transform": cand["candidate"],
                "M": cand["M"],
                "block_size": cand.get("block_size"),
                "full_rank": full_rank,
                "dot_preservation_abs_error": abs_err,
                "dot_preservation_rel_error": rel_err,
                "wrong_key_dot_delta_diagnostic": wrong_abs_err,
            }
        )
    payload = {
        "transform_types": [row["transform"] for row in rows],
        "implementation_note": "Hadamard uses three 256-dimensional normalized Hadamard blocks with deterministic signed/permutation wrappers; compressed variants keep first M transformed rows.",
        "rows": rows,
        "max_full_rank_dot_preservation_error": max(full_errors),
        "wrong_key_randomization_diagnostic": "wrong version/key changes R; same-vector cross-key dot is not preserved",
        "selftest_pass": bool(max(full_errors) <= 1e-4),
        "final_test_used": False,
    }
    write_json(RESULTS_DIR / "orthogonal_keygen_selftest.json", payload)
    return payload


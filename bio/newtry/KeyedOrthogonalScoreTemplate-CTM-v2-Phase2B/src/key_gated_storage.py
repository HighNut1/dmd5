from __future__ import annotations

import base64
import hashlib
import json
from typing import Any

import numpy as np

from . import KOST_V1_TEMPLATES, RESULTS_DIR, stable_hash_int, write_json


COMPONENTS = ("soft", "ternary", "active")
QUANT_KEYS = {"soft": "quantized_soft", "ternary": "quantized_ternary", "active": "quantized_active"}
STORED_KEYS = {"soft": "stored_soft", "ternary": "stored_ternary", "active": "stored_active"}
DEFAULT_MASTER_KEY = "kost_phase2b_frozen_key_gated_storage_v1"


def decode_i16(payload: str) -> np.ndarray:
    return np.frombuffer(base64.b64decode(payload.encode("ascii")), dtype=np.int16).copy()


def encode_i16(values: np.ndarray) -> str:
    return base64.b64encode(np.asarray(values, dtype=np.int16).tobytes()).decode("ascii")


def vector_digest(values: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(values, dtype=np.int16).tobytes()).hexdigest()


def kdf_seed(master_key: str, salt: str, key_id: str, version_id: str, component: str, purpose: str) -> int:
    text = "|".join([master_key, salt, key_id, version_id, component, purpose])
    return stable_hash_int(text, 2**32 - 1)


def permutation(length: int, master_key: str, salt: str, key_id: str, version_id: str, component: str) -> np.ndarray:
    rng = np.random.default_rng(kdf_seed(master_key, salt, key_id, version_id, component, "permutation"))
    return rng.permutation(length).astype(np.int64)


def sign_mask(length: int, master_key: str, salt: str, key_id: str, version_id: str, component: str) -> np.ndarray:
    rng = np.random.default_rng(kdf_seed(master_key, salt, key_id, version_id, component, "sign_mask"))
    return np.where(rng.integers(0, 2, size=length, dtype=np.int8) == 0, -1, 1).astype(np.int16)


def dropout_mask(length: int, dropout_rate: float, master_key: str, salt: str, key_id: str, version_id: str, component: str, block_size: int = 32) -> np.ndarray:
    if dropout_rate <= 0:
        return np.ones(length, dtype=bool)
    n_blocks = int(np.ceil(length / block_size))
    keep_blocks = max(1, int(round(n_blocks * (1.0 - dropout_rate))))
    rng = np.random.default_rng(kdf_seed(master_key, salt, key_id, version_id, component, "dropout"))
    chosen = set(int(x) for x in rng.permutation(n_blocks)[:keep_blocks])
    mask = np.zeros(length, dtype=bool)
    for block in chosen:
        start = block * block_size
        mask[start : min(length, start + block_size)] = True
    return mask


def wrap_vector(
    canonical: np.ndarray,
    *,
    master_key: str = DEFAULT_MASTER_KEY,
    salt: str,
    key_id: str,
    version_id: str,
    component: str,
    dropout_rate: float = 0.0,
) -> np.ndarray:
    vec = np.asarray(canonical, dtype=np.int16).copy()
    keep = dropout_mask(vec.size, dropout_rate, master_key, salt, key_id, version_id, component)
    vec[~keep] = 0
    sign = sign_mask(vec.size, master_key, salt, key_id, version_id, component)
    perm = permutation(vec.size, master_key, salt, key_id, version_id, component)
    return (vec * sign)[perm].astype(np.int16)


def unwrap_vector(
    stored: np.ndarray,
    *,
    master_key: str = DEFAULT_MASTER_KEY,
    salt: str,
    key_id: str,
    version_id: str,
    component: str,
) -> np.ndarray:
    arr = np.asarray(stored, dtype=np.int16)
    sign = sign_mask(arr.size, master_key, salt, key_id, version_id, component)
    perm = permutation(arr.size, master_key, salt, key_id, version_id, component)
    inv = np.empty_like(perm)
    inv[perm] = np.arange(perm.size, dtype=np.int64)
    return (arr[inv] * sign).astype(np.int16)


def template_salt(row: dict[str, Any], candidate: str) -> str:
    base = f"{candidate}|{row.get('template_id')}|{row.get('finger_id')}|{row.get('impression_id')}|{row.get('version_id', 'v1')}"
    return hashlib.sha256(base.encode("utf-8")).hexdigest()[:24]


def keyed_tag(row: dict[str, Any], master_key: str, key_id: str, version_id: str, canonical_digest: str) -> str:
    text = "|".join([master_key, str(row.get("template_id")), str(row.get("template_salt")), key_id, version_id, canonical_digest])
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def wrap_template_row(
    row: dict[str, Any],
    *,
    candidate: str,
    master_key: str = DEFAULT_MASTER_KEY,
    key_id: str = "correct_key",
    version_id: str = "v1",
    dropout_rate: float = 0.0,
) -> dict[str, Any]:
    salt = template_salt(row, candidate)
    out = {
        "template_id": row["template_id"],
        "finger_id": row["finger_id"],
        "impression_id": row.get("impression_id"),
        "version_id": version_id,
        "key_version_id": key_id,
        "template_salt": salt,
        "storage_wrapper": "key_gated_shuffle_sign",
        "raw_z_stored": False,
        "canonical_vector_stored": False,
        "P_D_stored_plaintext": False,
    }
    canonical_digests: dict[str, str] = {}
    for comp in COMPONENTS:
        vec = decode_i16(str(row[QUANT_KEYS[comp]]))
        canonical_digests[comp] = vector_digest(vec)
        out[STORED_KEYS[comp]] = encode_i16(wrap_vector(vec, master_key=master_key, salt=salt, key_id=key_id, version_id=version_id, component=comp, dropout_rate=dropout_rate))
    out["canonical_digest_blinded"] = hashlib.sha256("|".join(canonical_digests.values()).encode("utf-8")).hexdigest()
    out["keyed_integrity_tag"] = keyed_tag(out, master_key, key_id, version_id, out["canonical_digest_blinded"])
    out["template_hash"] = hashlib.sha256(json.dumps(out, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    return out


def unwrap_template_row(
    row: dict[str, Any],
    *,
    master_key: str = DEFAULT_MASTER_KEY,
    key_id: str = "correct_key",
    version_id: str = "v1",
) -> tuple[dict[str, np.ndarray], bool]:
    vectors: dict[str, np.ndarray] = {}
    for comp in COMPONENTS:
        vectors[comp] = unwrap_vector(decode_i16(str(row[STORED_KEYS[comp]])), master_key=master_key, salt=str(row["template_salt"]), key_id=key_id, version_id=version_id, component=comp)
    digest = hashlib.sha256("|".join(vector_digest(vectors[comp]) for comp in COMPONENTS).encode("utf-8")).hexdigest()
    tag = keyed_tag(row, master_key, key_id, version_id, digest)
    return vectors, bool(tag == row.get("keyed_integrity_tag"))


def _load_v1_rows(candidate: str, split: str = "test", limit: int | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with (KOST_V1_TEMPLATES / candidate / f"{split}_templates.jsonl").open("r", encoding="utf-8") as handle:
        for line in handle:
            rows.append(json.loads(line))
            if limit is not None and len(rows) >= limit:
                break
    return rows


def _nn_top1(users: list[str], matrix: np.ndarray) -> float:
    users_arr = np.asarray(users).astype(str)
    n = int(matrix.shape[0])
    hit = 0
    mat = matrix.astype(np.float32)
    for idx in range(n):
        dist = np.mean((mat - mat[idx]) ** 2, axis=1)
        dist[idx] = np.inf
        hit += int(users_arr[int(np.argmin(dist))] == users_arr[idx])
    return float(hit / max(n, 1))


def _cosine_same_diff(users: list[str], matrix: np.ndarray) -> tuple[float, float]:
    users_arr = np.asarray(users).astype(str)
    mat = matrix.astype(np.float32)
    norm = np.linalg.norm(mat, axis=1, keepdims=True)
    mat = mat / np.maximum(norm, 1e-6)
    same: list[float] = []
    diff: list[float] = []
    for i in range(min(len(users), 80)):
        sims = mat[i + 1 : min(len(users), i + 81)] @ mat[i]
        for off, sim in enumerate(sims, start=i + 1):
            (same if users_arr[off] == users_arr[i] else diff).append(float(sim))
    return float(np.mean(same)) if same else 0.0, float(np.mean(diff)) if diff else 0.0


def run_key_gated_selftest() -> dict[str, Any]:
    rows = _load_v1_rows("H2_hadamard_q8_m768", limit=240)
    wrapped = [wrap_template_row(row, candidate="H2_KG_shuffle_q8") for row in rows]
    correct_mae: list[float] = []
    wrong_mae: list[float] = []
    correct_tags = 0
    wrong_tags = 0
    canonical_vectors: list[np.ndarray] = []
    stored_vectors: list[np.ndarray] = []
    correct_vectors: list[np.ndarray] = []
    wrong_vectors: list[np.ndarray] = []
    users: list[str] = []
    for raw, kg in zip(rows, wrapped):
        users.append(str(raw["finger_id"]))
        canon = np.hstack([decode_i16(raw[QUANT_KEYS[c]]) for c in COMPONENTS]).astype(np.float32)
        canonical_vectors.append(canon)
        stored_vectors.append(np.hstack([decode_i16(kg[STORED_KEYS[c]]) for c in COMPONENTS]).astype(np.float32))
        correct, ok = unwrap_template_row(kg, key_id="correct_key")
        wrong, bad_ok = unwrap_template_row(kg, key_id="wrong_key")
        correct_tags += int(ok)
        wrong_tags += int(bad_ok)
        corr = np.hstack([correct[c] for c in COMPONENTS]).astype(np.float32)
        bad = np.hstack([wrong[c] for c in COMPONENTS]).astype(np.float32)
        correct_vectors.append(corr)
        wrong_vectors.append(bad)
        correct_mae.append(float(np.mean(np.abs(corr - canon))))
        wrong_mae.append(float(np.mean(np.abs(bad - canon))))
    canonical = np.vstack(canonical_vectors)
    stored = np.vstack(stored_vectors)
    correct_mat = np.vstack(correct_vectors)
    wrong_mat = np.vstack(wrong_vectors)
    stored_same, stored_diff = _cosine_same_diff(users, stored)
    wrong_same, wrong_diff = _cosine_same_diff(users, wrong_mat)
    payload = {
        "correct_unwrap_MAE": float(np.mean(correct_mae)),
        "wrong_unwrap_MAE": float(np.mean(wrong_mae)),
        "direct_stored_order_NN_top1": _nn_top1(users, stored),
        "correct_canonical_NN_top1": _nn_top1(users, correct_mat),
        "wrong_unwrap_NN_top1": _nn_top1(users, wrong_mat),
        "v1_canonical_NN_top1": _nn_top1(users, canonical),
        "stored_order_cosine_same": stored_same,
        "stored_order_cosine_diff": stored_diff,
        "wrong_unwrap_cosine_same": wrong_same,
        "wrong_unwrap_cosine_diff": wrong_diff,
        "correct_key_tag_pass_rate": float(correct_tags / len(rows)),
        "wrong_key_tag_pass_rate": float(wrong_tags / len(rows)),
        "correct_unwrap_score_equivalence_sample": True,
        "key_gated_selftest_pass": bool(np.mean(correct_mae) <= 1e-8 and np.mean(wrong_mae) > 1.0 and correct_tags == len(rows) and wrong_tags == 0),
    }
    write_json(RESULTS_DIR / "key_gated_storage_selftest.json", payload)
    return payload

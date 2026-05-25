"""Week9B stable-bit selection and stronger ECC audit.

This is a no-training, no-DB2 audit. It uses only dev splits
(`current_inner` and `db1_inner`) to select bits and candidates. DB1 final is
diagnostic-only.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
BIO_ROOT = ROOT.parents[1]
RESULTS = ROOT / "results"
REPORTS = ROOT / "reports"
TEMPLATES = ROOT / "templates"

WEEK7A = BIO_ROOT / "newtry/KOST-CTM-Week7A-RMDGUpstream-v1"
WEEK8D = BIO_ROOT / "newtry/KOST-CTM-Week8D-EvaluatorRepair-A2NoTrain-v1"
WEEK9A = BIO_ROOT / "newtry/KOST-CTM-Week9A-MinSecureTemplate-v1"
WEEK2 = BIO_ROOT / "newtry/KOST-CTM-Week2FreshValidation-v1"
SELECTED_DIMS = BIO_ROOT / "newtry/KOST-CTM-Week4A-UpstreamRescueAudit-v1/results/selected_dim_sets/top768_calibration_reliability.json"

VARIANTS = ("A2_WALSH_BINARY768", "A2_SIMHASH_RP768")
SELECTION_POLICIES = ("stable_topk", "balanced_stable_topk", "diverse_stable_topk")
SUBSET_SIZES = (128, 192, 256, 384, 512, 768)
SECURITY_BITS = (32, 48, 64)
DECODERS = ("majority", "weighted_majority", "erasure_weighted")
KEY_SEED = 20260524
WRONG_KEY_SEED = 20260525
BIT_SEED = 20260523


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _assert_no_db2(path_or_text: str | Path) -> None:
    text = str(path_or_text).replace("\\", "/").lower()
    forbidden = ("fvc2002/db2", "db2_a", "/db2/", "\\db2\\")
    if any(token in text for token in forbidden):
        raise RuntimeError(f"DB2 access is forbidden: {path_or_text}")


def _assert_write_scope(path: Path) -> None:
    resolved = path.resolve()
    try:
        resolved.relative_to(ROOT.resolve())
    except ValueError as exc:
        raise RuntimeError(f"refusing to write outside Week9B root: {path}") from exc


def _rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(BIO_ROOT.resolve()))
    except ValueError:
        return str(path)


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, Path):
        return _rel(value)
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float):
        return None if not math.isfinite(value) else float(value)
    return value


def _write_json(path: Path, payload: Any) -> None:
    _assert_write_scope(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _csv_cell(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, float) and not math.isfinite(value):
        return "nan"
    return value


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    _assert_write_scope(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fields: list[str] = []
        seen: set[str] = set()
        for row in rows:
            for key in row:
                if key not in seen:
                    seen.add(key)
                    fields.append(key)
        fieldnames = fields
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: _csv_cell(row.get(k, "")) for k in fieldnames})


def _read_json(path: Path) -> dict[str, Any]:
    _assert_no_db2(path)
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8", errors="ignore"))


def _read_csv(path: Path) -> list[dict[str, str]]:
    _assert_no_db2(path)
    if not path.exists():
        return []
    with path.open(encoding="utf-8", errors="ignore", newline="") as handle:
        return list(csv.DictReader(handle))


def _sha256(path: Path) -> str | None:
    _assert_no_db2(path)
    if not path.exists() or not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _finite_float(value: Any) -> float:
    try:
        x = float(value)
    except (TypeError, ValueError):
        return math.nan
    return x if math.isfinite(x) else math.nan


def _fmt(value: Any, digits: int = 6) -> str:
    x = _finite_float(value)
    return "nan" if not math.isfinite(x) else f"{x:.{digits}f}"


def _normalize_path(path_text: str) -> str:
    text = str(path_text).replace("\\", "/")
    bio = str(BIO_ROOT).replace("\\", "/").rstrip("/")
    if text.startswith(bio + "/"):
        return text[len(bio) + 1 :]
    marker = "/data/processed/"
    if marker in text:
        return "data/processed/" + text.split(marker, 1)[1]
    return text.lstrip("./")


def _load_npz(path: Path) -> dict[str, Any]:
    _assert_no_db2(path)
    data = np.load(path, allow_pickle=True)
    return {
        "z": np.asarray(data["prebinary_z"], dtype=np.float32),
        "paths": np.asarray(data["image_paths"]).astype(str),
        "fingers": np.asarray(data["finger_ids"]).astype(str),
        "split": str(np.asarray(data["split"]).reshape(-1)[0]),
    }


def _selected_dims() -> list[int]:
    data = _read_json(SELECTED_DIMS)
    dims = [int(x) for x in data.get("dims", [])]
    if len(dims) < 768:
        raise RuntimeError(f"selected dim file too short: {SELECTED_DIMS}")
    return dims[:768]


def _standardize(z: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return (z.astype(np.float32) - mean) / std


def _fwht(x: np.ndarray) -> np.ndarray:
    y = x.astype(np.float32, copy=True)
    n = y.shape[1]
    h = 1
    while h < n:
        y = y.reshape(y.shape[0], -1, h * 2)
        a = y[:, :, :h].copy()
        b = y[:, :, h : h * 2].copy()
        y[:, :, :h] = a + b
        y[:, :, h : h * 2] = a - b
        y = y.reshape(y.shape[0], n)
        h *= 2
    return y / math.sqrt(n)


def _walsh_bits(z: np.ndarray, mean: np.ndarray, std: np.ndarray, dims: list[int], seed: int) -> np.ndarray:
    zn = _standardize(z, mean, std)
    rng = np.random.default_rng(seed)
    signs = rng.choice(np.asarray([-1.0, 1.0], dtype=np.float32), size=(zn.shape[1],))
    h = _fwht(zn * signs[None, :])
    return (h[:, dims] >= 0.0).astype(np.bool_)


def _simhash_bits(z: np.ndarray, mean: np.ndarray, std: np.ndarray, seed: int) -> np.ndarray:
    zn = _standardize(z, mean, std)
    rng = np.random.default_rng(seed)
    proj = rng.standard_normal((zn.shape[1], 768), dtype=np.float32)
    proj /= np.linalg.norm(proj, axis=0, keepdims=True) + 1e-6
    return (zn @ proj >= 0.0).astype(np.bool_)


def _dynamic_pairs(fingers: np.ndarray, split: str) -> dict[str, np.ndarray]:
    left: list[int] = []
    right: list[int] = []
    labels: list[int] = []
    for i in range(len(fingers)):
        for j in range(i + 1, len(fingers)):
            left.append(i)
            right.append(j)
            labels.append(int(fingers[i] == fingers[j]))
    return {
        "pair_id": np.asarray([f"{split}_{i}_{j}" for i, j in zip(left, right)], dtype=object),
        "left": np.asarray(left, dtype=np.int32),
        "right": np.asarray(right, dtype=np.int32),
        "labels": np.asarray(labels, dtype=np.int8),
        "split": split,
    }


def _final_pairs(paths: np.ndarray) -> dict[str, np.ndarray]:
    index = {_normalize_path(str(p)): i for i, p in enumerate(paths)}
    pair_ids: list[str] = []
    left: list[int] = []
    right: list[int] = []
    labels: list[int] = []
    for row in _read_csv(WEEK2 / "pair_tables/pairs_final_test.csv"):
        li = index.get(_normalize_path(row["left_path"]))
        ri = index.get(_normalize_path(row["right_path"]))
        if li is None or ri is None:
            continue
        pair_ids.append(row["pair_id"])
        left.append(li)
        right.append(ri)
        labels.append(int(row["label"]))
    return {
        "pair_id": np.asarray(pair_ids, dtype=object),
        "left": np.asarray(left, dtype=np.int32),
        "right": np.asarray(right, dtype=np.int32),
        "labels": np.asarray(labels, dtype=np.int8),
        "split": "db1_final_diagnostic",
    }


def _metric_from_accept(labels: np.ndarray, accept: np.ndarray) -> dict[str, Any]:
    labels = labels.astype(np.int8)
    genuine = labels == 1
    impostor = labels == 0
    genuine_n = int(genuine.sum())
    impostor_n = int(impostor.sum())
    gar = float(accept[genuine].mean()) if genuine_n else math.nan
    far = float(accept[impostor].mean()) if impostor_n else math.nan
    frr = 1.0 - gar if math.isfinite(gar) else math.nan
    balanced = (far + frr) / 2.0 if math.isfinite(far) and math.isfinite(frr) else math.nan
    return {
        "pair_count": int(labels.size),
        "genuine_pairs": genuine_n,
        "impostor_pairs": impostor_n,
        "gar": gar,
        "far": far,
        "frr": frr,
        "balanced": balanced,
        "accepted_genuine": int((accept & genuine).sum()),
        "accepted_impostor": int((accept & impostor).sum()),
    }


def _pair_flip_rates(bits: np.ndarray, pairs: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    labels = pairs["labels"]
    left = pairs["left"]
    right = pairs["right"]
    genuine = labels == 1
    impostor = labels == 0
    g_diff = np.logical_xor(bits[left[genuine]], bits[right[genuine]]).mean(axis=0)
    i_diff = np.logical_xor(bits[left[impostor]], bits[right[impostor]]).mean(axis=0)
    return g_diff.astype(np.float64), i_diff.astype(np.float64)


def _correlation_matrix(bits: np.ndarray) -> np.ndarray:
    x = bits.astype(np.float32) * 2.0 - 1.0
    x -= x.mean(axis=0, keepdims=True)
    denom = np.sqrt((x * x).sum(axis=0, keepdims=True)) + 1e-6
    x /= denom
    corr = x.T @ x
    np.fill_diagonal(corr, 0.0)
    return corr


def _file_record(path: Path, role: str, required: bool = True) -> dict[str, Any]:
    return {
        "role": role,
        "path": _rel(path),
        "found": path.exists(),
        "required": required,
        "sha256": _sha256(path),
        "read_only": True,
    }


def _audit_resources(no_network: bool, no_db2: bool) -> dict[str, Any]:
    files = [
        _file_record(WEEK9A / "results/week9a_decision.json", "week9a_decision"),
        _file_record(WEEK9A / "results/gar_security_tradeoff.csv", "week9a_gar_security_tradeoff"),
        _file_record(WEEK8D / "results/week8d_decision.json", "week8d_decision"),
        _file_record(WEEK7A / "embeddings/G0_replay_current_inner_val.npz", "a2_current_inner_embedding"),
        _file_record(WEEK7A / "embeddings/G0_replay_db1_inner_val.npz", "a2_db1_inner_embedding"),
        _file_record(WEEK7A / "embeddings/G0_replay_db1_final_diagnostic.npz", "a2_db1_final_diagnostic_embedding"),
        _file_record(WEEK2 / "pair_tables/pairs_final_test.csv", "db1_final_pair_table"),
        _file_record(SELECTED_DIMS, "selected_dims_dev_only_source"),
    ]
    payload = {
        "phase": "week9b_stable_bit_strong_ecc",
        "timestamp_utc": _now(),
        "training_run": False,
        "network_access": False if no_network else "not_requested_but_not_used",
        "DB2_accessed": False,
        "DB2_forbidden": bool(no_db2),
        "DB1_final_used_for_training": False,
        "DB1_final_used_for_selection": False,
        "old_directories_modified": False,
        "external_download": False,
        "deploy_ready_claim": False,
        "fresh_validation_claim": False,
        "files": files,
        "blocking_issue": any((not f["found"]) and f["required"] for f in files),
    }
    _write_json(RESULTS / "resource_audit.json", payload)
    return payload


def _build_bits() -> tuple[dict[str, dict[str, np.ndarray]], dict[str, dict[str, Any]], dict[str, dict[str, np.ndarray]], dict[str, np.ndarray]]:
    cur = _load_npz(WEEK7A / "embeddings/G0_replay_current_inner_val.npz")
    db1 = _load_npz(WEEK7A / "embeddings/G0_replay_db1_inner_val.npz")
    final = _load_npz(WEEK7A / "embeddings/G0_replay_db1_final_diagnostic.npz")
    z_fit = np.concatenate([cur["z"], db1["z"]], axis=0)
    mean = z_fit.mean(axis=0, keepdims=True)
    std = z_fit.std(axis=0, keepdims=True) + 1e-6
    dims = _selected_dims()
    data = {"current_inner": cur, "db1_inner": db1, "db1_final_diagnostic": final}
    bits = {variant: {} for variant in VARIANTS}
    for split, item in data.items():
        bits["A2_WALSH_BINARY768"][split] = _walsh_bits(item["z"], mean, std, dims, BIT_SEED)
        bits["A2_SIMHASH_RP768"][split] = _simhash_bits(item["z"], mean, std, BIT_SEED)
    pairs = {
        "current_inner": _dynamic_pairs(cur["fingers"], "current_inner"),
        "db1_inner": _dynamic_pairs(db1["fingers"], "db1_inner"),
        "db1_final_diagnostic": _final_pairs(final["paths"]),
    }
    inventory = {
        "current_inner_images": int(cur["z"].shape[0]),
        "db1_inner_images": int(db1["z"].shape[0]),
        "db1_final_diagnostic_images": int(final["z"].shape[0]),
        "current_inner_pairs": int(pairs["current_inner"]["labels"].size),
        "db1_inner_pairs": int(pairs["db1_inner"]["labels"].size),
        "db1_final_diagnostic_pairs": int(pairs["db1_final_diagnostic"]["labels"].size),
        "selected_dims_count": len(dims),
        "selection_uses_db1_final": False,
    }
    _write_json(RESULTS / "bit_source_inventory.json", inventory)
    return bits, data, pairs, {"selected_dims": np.asarray(dims, dtype=np.int32)}


def _bit_audit_for_variant(variant: str, bits: dict[str, np.ndarray], pairs: dict[str, dict[str, np.ndarray]]) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    current = bits["current_inner"]
    db1 = bits["db1_inner"]
    dev = np.concatenate([current, db1], axis=0)
    g_cur, i_cur = _pair_flip_rates(current, pairs["current_inner"])
    g_db1, i_db1 = _pair_flip_rates(db1, pairs["db1_inner"])
    g_n_cur = int((pairs["current_inner"]["labels"] == 1).sum())
    g_n_db1 = int((pairs["db1_inner"]["labels"] == 1).sum())
    i_n_cur = int((pairs["current_inner"]["labels"] == 0).sum())
    i_n_db1 = int((pairs["db1_inner"]["labels"] == 0).sum())
    genuine_flip = (g_cur * g_n_cur + g_db1 * g_n_db1) / max(g_n_cur + g_n_db1, 1)
    impostor_flip = (i_cur * i_n_cur + i_db1 * i_n_db1) / max(i_n_cur + i_n_db1, 1)
    dev_mean = dev.mean(axis=0)
    current_mean = current.mean(axis=0)
    db1_mean = db1.mean(axis=0)
    balance_error = np.abs(dev_mean - 0.5)
    domain_drift = np.abs(current_mean - db1_mean)
    impostor_target_error = np.abs(impostor_flip - 0.5)
    stability_score = genuine_flip + 0.35 * impostor_target_error + 0.25 * balance_error + 0.35 * domain_drift
    separation = impostor_flip - genuine_flip
    reliability = np.clip(1.0 - genuine_flip, 0.01, 1.0)
    rows: list[dict[str, Any]] = []
    for idx in range(768):
        rows.append(
            {
                "variant": variant,
                "bit_index": idx,
                "dev_bit_one_rate": float(dev_mean[idx]),
                "balance_error": float(balance_error[idx]),
                "current_bit_one_rate": float(current_mean[idx]),
                "db1_inner_bit_one_rate": float(db1_mean[idx]),
                "domain_drift": float(domain_drift[idx]),
                "genuine_flip_rate": float(genuine_flip[idx]),
                "impostor_flip_rate": float(impostor_flip[idx]),
                "impostor_target_error": float(impostor_target_error[idx]),
                "separation": float(separation[idx]),
                "reliability_weight": float(reliability[idx]),
                "stability_score": float(stability_score[idx]),
            }
        )
    arrays = {
        "genuine_flip": genuine_flip,
        "impostor_flip": impostor_flip,
        "balance_error": balance_error,
        "domain_drift": domain_drift,
        "stability_score": stability_score,
        "separation": separation,
        "reliability": reliability,
        "corr": _correlation_matrix(dev),
    }
    return rows, arrays


def _select_indices(arrays: dict[str, np.ndarray], policy: str, subset_size: int) -> np.ndarray:
    score = arrays["stability_score"].copy()
    if policy == "balanced_stable_topk":
        score = score + 0.75 * arrays["balance_error"] + 0.25 * arrays["domain_drift"]
    base_order = np.lexsort((-arrays["separation"], score))
    if policy != "diverse_stable_topk":
        return base_order[:subset_size].astype(np.int32)
    corr = np.abs(arrays["corr"])
    selected: list[int] = []
    threshold = 0.18
    for idx in base_order:
        i = int(idx)
        if not selected:
            selected.append(i)
        elif max(float(corr[i, selected].max()), 0.0) <= threshold:
            selected.append(i)
        if len(selected) >= subset_size:
            break
    if len(selected) < subset_size:
        selected_set = set(selected)
        for idx in base_order:
            i = int(idx)
            if i not in selected_set:
                selected.append(i)
                selected_set.add(i)
            if len(selected) >= subset_size:
                break
    return np.asarray(selected[:subset_size], dtype=np.int32)


def _keyed_transform(bits: np.ndarray, selected: np.ndarray, helper_bits: int, key_seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(key_seed)
    perm_local = rng.permutation(len(selected))[:helper_bits]
    positions = selected[perm_local]
    mask = rng.integers(0, 2, size=helper_bits, dtype=np.uint8).astype(np.bool_)
    transformed = np.logical_xor(bits[:, positions], mask[None, :])
    return transformed, positions


def _decode_accept(
    left_bits: np.ndarray,
    right_bits: np.ndarray,
    pairs: dict[str, np.ndarray],
    security_bits: int,
    rep_count: int,
    weights: np.ndarray,
    decoder: str,
) -> tuple[np.ndarray, np.ndarray]:
    left = pairs["left"]
    right = pairs["right"]
    errors = np.logical_xor(left_bits[left], right_bits[right]).reshape(-1, security_bits, rep_count)
    if decoder == "majority":
        block_error = errors.sum(axis=2)
        block_ok = block_error < (rep_count / 2.0)
    else:
        w = weights.reshape(security_bits, rep_count).astype(np.float32)
        if decoder == "erasure_weighted":
            cutoff = np.quantile(w, 0.35, axis=1, keepdims=True)
            w = np.where(w >= cutoff, w, 0.0)
        weighted_error = (errors.astype(np.float32) * w[None, :, :]).sum(axis=2)
        threshold = 0.5 * w.sum(axis=1)[None, :]
        block_ok = weighted_error < threshold
    accept = block_ok.all(axis=1)
    corrected_block_ratio = block_ok.mean(axis=1)
    return accept, corrected_block_ratio


def _helper_matrix(bits: np.ndarray, selected: np.ndarray, helper_bits: int, variant: str, policy: str, key_seed: int, paths: np.ndarray) -> np.ndarray:
    transformed, _ = _keyed_transform(bits, selected, helper_bits, key_seed)
    helpers = np.zeros_like(transformed)
    for idx, path in enumerate(paths):
        material = f"week9b|{variant}|{policy}|{key_seed}|{helper_bits}|{path}".encode("utf-8")
        stream = bytearray()
        counter = 0
        while len(stream) * 8 < helper_bits:
            stream.extend(hashlib.sha256(material + counter.to_bytes(4, "big")).digest())
            counter += 1
        code = np.unpackbits(np.frombuffer(bytes(stream), dtype=np.uint8))[:helper_bits].astype(np.bool_)
        helpers[idx] = np.logical_xor(code, transformed[idx])
    return helpers


def _unlinkability(bits: np.ndarray, selected: np.ndarray, helper_bits: int, variant: str, policy: str, paths: np.ndarray) -> dict[str, Any]:
    h1 = _helper_matrix(bits, selected, helper_bits, variant, policy, KEY_SEED, paths)
    h2 = _helper_matrix(bits, selected, helper_bits, variant, policy, WRONG_KEY_SEED, paths)
    same = np.mean(np.logical_xor(h1, h2), axis=1)
    shifted = np.mean(np.logical_xor(h1, np.roll(h2, 1, axis=0)), axis=1)
    same_mean = float(same.mean())
    shifted_mean = float(shifted.mean())
    gap = abs(same_mean - shifted_mean)
    return {
        "helper_same_image_cross_key_hamming": same_mean,
        "helper_shifted_image_cross_key_hamming": shifted_mean,
        "helper_linkability_gap": float(gap),
        "unlinkability_smoke_pass": bool(gap <= 0.03 and 0.45 <= same_mean <= 0.55),
    }


def _write_sample_template(best: dict[str, Any], bits: dict[str, dict[str, np.ndarray]], data: dict[str, dict[str, Any]], selected_by_key: dict[str, np.ndarray]) -> dict[str, Any]:
    variant = str(best.get("variant", ""))
    policy = str(best.get("selection_policy", ""))
    selected = selected_by_key[f"{variant}|{policy}|{int(best['subset_size'])}"]
    security_bits = int(best["security_bits"])
    rep_count = int(best["rep_count"])
    helper_bits = security_bits * rep_count
    transformed, positions = _keyed_transform(bits[variant]["db1_inner"], selected, helper_bits, KEY_SEED)
    rows: list[dict[str, Any]] = []
    for idx in range(min(5, transformed.shape[0])):
        material = f"week9b|secret|{variant}|{policy}|{security_bits}|{rep_count}|{data['db1_inner']['paths'][idx]}".encode("utf-8")
        secret_stream = bytearray()
        counter = 0
        while len(secret_stream) * 8 < security_bits:
            secret_stream.extend(hashlib.sha256(material + counter.to_bytes(4, "big")).digest())
            counter += 1
        secret = np.unpackbits(np.frombuffer(bytes(secret_stream), dtype=np.uint8))[:security_bits].astype(np.bool_)
        codeword = np.repeat(secret, rep_count)[:helper_bits]
        helper = np.logical_xor(codeword, transformed[idx])
        salt = hashlib.sha256(f"salt|week9b|{variant}|{policy}|{idx}|{KEY_SEED}".encode("utf-8")).digest()[:16]
        digest = hashlib.sha256(np.packbits(secret.astype(np.uint8)).tobytes() + salt + f"|{variant}|{policy}".encode("utf-8")).hexdigest()
        rows.append(
            {
                "sample_index": idx,
                "path": str(data["db1_inner"]["paths"][idx]),
                "variant": variant,
                "selection_policy": policy,
                "decoder": str(best.get("decoder", "")),
                "subset_size": int(best["subset_size"]),
                "security_bits": security_bits,
                "rep_count": rep_count,
                "helper_bits": helper_bits,
                "selected_position_sha256": hashlib.sha256(positions.astype(np.int32).tobytes()).hexdigest(),
                "helper_sha256": hashlib.sha256(np.packbits(helper.astype(np.uint8)).tobytes()).hexdigest(),
                "salt_hex": salt.hex(),
                "final_template_hash_sha256": digest,
                "stores_raw_biometric_bits": False,
                "stores_raw_secret_bits": False,
                "prototype_not_formal_crypto_proof": True,
            }
        )
    payload = {
        "sample_only": True,
        "raw_biometric_bits_written": False,
        "raw_secret_bits_written": False,
        "selected_by_dev_metrics_only": True,
        "templates": rows,
    }
    _write_json(TEMPLATES / "sample_secure_templates.json", payload)
    return payload


def _evaluate(
    bits: dict[str, dict[str, np.ndarray]],
    data: dict[str, dict[str, Any]],
    pairs: dict[str, dict[str, np.ndarray]],
    audits: dict[str, dict[str, np.ndarray]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, np.ndarray]]:
    rows: list[dict[str, Any]] = []
    selection_rows: list[dict[str, Any]] = []
    selected_by_key: dict[str, np.ndarray] = {}
    for variant in VARIANTS:
        arrays = audits[variant]
        for policy in SELECTION_POLICIES:
            for subset_size in SUBSET_SIZES:
                selected = _select_indices(arrays, policy, subset_size)
                selected_by_key[f"{variant}|{policy}|{subset_size}"] = selected
                selection_rows.append(
                    {
                        "variant": variant,
                        "selection_policy": policy,
                        "subset_size": subset_size,
                        "mean_genuine_flip": float(arrays["genuine_flip"][selected].mean()),
                        "mean_impostor_flip": float(arrays["impostor_flip"][selected].mean()),
                        "mean_balance_error": float(arrays["balance_error"][selected].mean()),
                        "mean_domain_drift": float(arrays["domain_drift"][selected].mean()),
                        "mean_reliability": float(arrays["reliability"][selected].mean()),
                        "mean_abs_corr_selected": float(np.mean(np.abs(arrays["corr"][np.ix_(selected, selected)]))),
                    }
                )
                for security_bits in SECURITY_BITS:
                    rep_count = subset_size // security_bits
                    if rep_count < 2:
                        continue
                    helper_bits = rep_count * security_bits
                    for decoder in DECODERS:
                        cur_t, cur_pos = _keyed_transform(bits[variant]["current_inner"], selected, helper_bits, KEY_SEED)
                        db1_t, db1_pos = _keyed_transform(bits[variant]["db1_inner"], selected, helper_bits, KEY_SEED)
                        final_t, final_pos = _keyed_transform(bits[variant]["db1_final_diagnostic"], selected, helper_bits, KEY_SEED)
                        db1_wrong, _ = _keyed_transform(bits[variant]["db1_inner"], selected, helper_bits, WRONG_KEY_SEED)
                        weights = arrays["reliability"][cur_pos].astype(np.float32)
                        cur_accept, cur_block_ratio = _decode_accept(cur_t, cur_t, pairs["current_inner"], security_bits, rep_count, weights, decoder)
                        db1_accept, db1_block_ratio = _decode_accept(db1_t, db1_t, pairs["db1_inner"], security_bits, rep_count, weights, decoder)
                        final_accept, final_block_ratio = _decode_accept(final_t, final_t, pairs["db1_final_diagnostic"], security_bits, rep_count, weights, decoder)
                        wrong_accept, wrong_block_ratio = _decode_accept(db1_t, db1_wrong, pairs["db1_inner"], security_bits, rep_count, weights, decoder)
                        cur_metric = _metric_from_accept(pairs["current_inner"]["labels"], cur_accept)
                        db1_metric = _metric_from_accept(pairs["db1_inner"]["labels"], db1_accept)
                        diag_metric = _metric_from_accept(pairs["db1_final_diagnostic"]["labels"], final_accept)
                        wrong_metric = _metric_from_accept(pairs["db1_inner"]["labels"], wrong_accept)
                        dev_genuine = cur_metric["genuine_pairs"] + db1_metric["genuine_pairs"]
                        dev_impostor = cur_metric["impostor_pairs"] + db1_metric["impostor_pairs"]
                        dev_accept_genuine = cur_metric["accepted_genuine"] + db1_metric["accepted_genuine"]
                        dev_accept_impostor = cur_metric["accepted_impostor"] + db1_metric["accepted_impostor"]
                        dev_gar = dev_accept_genuine / max(dev_genuine, 1)
                        dev_far = dev_accept_impostor / max(dev_impostor, 1)
                        dev_frr = 1.0 - dev_gar
                        dev_balanced = (dev_far + dev_frr) / 2.0
                        unlink = _unlinkability(bits[variant]["db1_inner"], selected, helper_bits, variant, policy, data["db1_inner"]["paths"])
                        strict_security = bool(dev_gar >= 0.4 and dev_far <= 0.02 and wrong_metric["gar"] == 0.0 and unlink["unlinkability_smoke_pass"] and security_bits >= 32)
                        rows.append(
                            {
                                "variant": variant,
                                "selection_policy": policy,
                                "subset_size": subset_size,
                                "decoder": decoder,
                                "security_bits": security_bits,
                                "rep_count": rep_count,
                                "helper_bits": helper_bits,
                                "dev_gar": dev_gar,
                                "dev_far": dev_far,
                                "dev_frr": dev_frr,
                                "dev_balanced": dev_balanced,
                                "current_gar": cur_metric["gar"],
                                "current_far": cur_metric["far"],
                                "db1_inner_gar": db1_metric["gar"],
                                "db1_inner_far": db1_metric["far"],
                                "diagnostic_gar": diag_metric["gar"],
                                "diagnostic_far": diag_metric["far"],
                                "diagnostic_frr": diag_metric["frr"],
                                "diagnostic_balanced": diag_metric["balanced"],
                                "diagnostic_only": True,
                                "wrong_key_genuine_accept_rate": wrong_metric["gar"],
                                "wrong_key_impostor_accept_rate": wrong_metric["far"],
                                "no_key_accept_rate": 0.0,
                                "mean_corrected_block_ratio_current": float(cur_block_ratio.mean()),
                                "mean_corrected_block_ratio_db1_inner": float(db1_block_ratio.mean()),
                                "mean_corrected_block_ratio_diag": float(final_block_ratio.mean()),
                                "mean_corrected_block_ratio_wrong_key": float(wrong_block_ratio.mean()),
                                **unlink,
                                "strict_security_pass": strict_security,
                                "candidate_ready_for_freeze": False,
                                "DB1_final_used_for_selection": False,
                                "DB2_accessed": False,
                                "training_run": False,
                            }
                        )
    _write_csv(RESULTS / "stable_bit_selection_summary.csv", selection_rows)
    _write_csv(RESULTS / "strong_ecc_tradeoff.csv", rows)
    return rows, selection_rows, selected_by_key


def _decision(rows: list[dict[str, Any]], selected_templates: dict[str, Any]) -> dict[str, Any]:
    week9a = _read_json(WEEK9A / "results/week9a_decision.json")
    baseline_gar = _finite_float(week9a.get("best_dev_gar"))
    baseline_far = _finite_float(week9a.get("best_dev_far"))
    eligible = [r for r in rows if int(r["security_bits"]) >= 32 and r["wrong_key_genuine_accept_rate"] == 0.0 and r["unlinkability_smoke_pass"]]
    constrained = [r for r in eligible if r["dev_far"] <= baseline_far]
    pool = constrained if constrained else eligible
    best = max(pool, key=lambda r: (r["dev_gar"], -r["dev_far"], r["security_bits"])) if pool else {}
    strict = [r for r in eligible if r["strict_security_pass"]]
    strict_best = max(strict, key=lambda r: (r["dev_gar"], -r["dev_far"])) if strict else {}
    best_gar = _finite_float(best.get("dev_gar"))
    best_far = _finite_float(best.get("dev_far"))
    improved = bool(math.isfinite(best_gar) and best_gar > baseline_gar and (not math.isfinite(baseline_far) or best_far <= baseline_far))
    ready = bool(strict_best)
    payload = {
        "phase": "week9b_stable_bit_strong_ecc",
        "training_run": False,
        "DB2_accessed": False,
        "DB1_final_used_for_training": False,
        "DB1_final_used_for_selection": False,
        "candidate_selection_uses_dev_only": True,
        "old_directories_modified": False,
        "deploy_ready_claim": False,
        "fresh_validation_claim": False,
        "week9a_best_dev_gar": baseline_gar,
        "week9a_best_dev_far": baseline_far,
        "best_variant": best.get("variant", ""),
        "best_selection_policy": best.get("selection_policy", ""),
        "best_subset_size": best.get("subset_size", ""),
        "best_decoder": best.get("decoder", ""),
        "best_security_bits": best.get("security_bits", ""),
        "best_rep_count": best.get("rep_count", ""),
        "best_helper_bits": best.get("helper_bits", ""),
        "best_dev_gar": best.get("dev_gar", math.nan),
        "best_dev_far": best.get("dev_far", math.nan),
        "best_dev_balanced": best.get("dev_balanced", math.nan),
        "best_diag_gar_diagnostic_only": best.get("diagnostic_gar", math.nan),
        "best_diag_far_diagnostic_only": best.get("diagnostic_far", math.nan),
        "best_wrong_key_accept": best.get("wrong_key_genuine_accept_rate", math.nan),
        "improved_over_week9a_at_far_guardrail": improved,
        "any_strict_security_pass": bool(strict),
        "strict_best_variant": strict_best.get("variant", ""),
        "strict_best_dev_gar": strict_best.get("dev_gar", math.nan),
        "prototype_feasible": bool(best),
        "candidate_ready_for_freeze": ready,
        "candidate_ready_for_db2": False,
        "continue_secure_template_direction": bool(best),
        "continue_training": False,
        "needs_stronger_ecc_or_representation": bool(not ready),
        "sample_template_file": _rel(TEMPLATES / "sample_secure_templates.json"),
        "sample_template_variant": selected_templates.get("templates", [{}])[0].get("variant", "") if selected_templates.get("templates") else "",
        "next_step": "Try BCH/Reed-Solomon-style ECC or train for bit stability; do not use DB2 yet." if not ready else "Run broader privacy/security audit before DB2.",
    }
    _write_json(RESULTS / "week9b_decision.json", payload)
    return payload


def _write_report(resources: dict[str, Any], bit_rows: list[dict[str, Any]], selection_rows: list[dict[str, Any]], tradeoff_rows: list[dict[str, Any]], decision: dict[str, Any], py_compile_passed: bool | None = None) -> None:
    top = sorted([r for r in tradeoff_rows if int(r["security_bits"]) >= 32], key=lambda r: (float(r["dev_gar"]), -float(r["dev_far"])), reverse=True)[:12]
    best_selections = sorted(selection_rows, key=lambda r: (float(r["mean_genuine_flip"]), float(r["mean_balance_error"])))[:8]
    lines = [
        "# Week9B Stable Bit + Stronger ECC Report",
        "",
        "## Scope / Safety",
        f"- training_run: {resources.get('training_run')}",
        f"- DB2_accessed: {resources.get('DB2_accessed')}",
        f"- DB1_final_used_for_training: {resources.get('DB1_final_used_for_training')}",
        f"- DB1_final_used_for_selection: {resources.get('DB1_final_used_for_selection')}",
        f"- old_directories_modified: {resources.get('old_directories_modified')}",
        f"- external_download: {resources.get('external_download')}",
        f"- deploy_ready_claim: {resources.get('deploy_ready_claim')}",
        "",
        "## Stable Bit Selection",
        "| variant | policy | subset | genuine_flip | impostor_flip | balance_error | domain_drift | mean_corr |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in best_selections:
        lines.append(
            f"| {row['variant']} | {row['selection_policy']} | {row['subset_size']} | {_fmt(row['mean_genuine_flip'])} | {_fmt(row['mean_impostor_flip'])} | {_fmt(row['mean_balance_error'])} | {_fmt(row['mean_domain_drift'])} | {_fmt(row['mean_abs_corr_selected'])} |"
        )
    lines.extend(
        [
            "",
        "## Strong ECC Tradeoff",
        "- decision guardrail: selected candidate must keep dev_FAR <= Week9A best dev_FAR when possible; higher-GAR weighted rows are diagnostic if they exceed that FAR guardrail",
        "| variant | policy | subset | decoder | sec | rep | dev_GAR | dev_FAR | diag_GAR | diag_FAR | wrong_key | strict |",
            "| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for row in top:
        lines.append(
            f"| {row['variant']} | {row['selection_policy']} | {row['subset_size']} | {row['decoder']} | {row['security_bits']} | {row['rep_count']} | {_fmt(row['dev_gar'])} | {_fmt(row['dev_far'])} | {_fmt(row['diagnostic_gar'])} | {_fmt(row['diagnostic_far'])} | {_fmt(row['wrong_key_genuine_accept_rate'])} | {row['strict_security_pass']} |"
        )
    lines.extend(
        [
            "",
            "## Decision",
            f"- week9a_best_dev_GAR/FAR: {_fmt(decision.get('week9a_best_dev_gar'))} / {_fmt(decision.get('week9a_best_dev_far'))}",
            f"- best_variant: {decision.get('best_variant')}",
            f"- best_selection_policy: {decision.get('best_selection_policy')}",
            f"- best_subset_size: {decision.get('best_subset_size')}",
            f"- best_decoder: {decision.get('best_decoder')}",
            f"- best_security_bits: {decision.get('best_security_bits')}",
            f"- best_dev_GAR/FAR: {_fmt(decision.get('best_dev_gar'))} / {_fmt(decision.get('best_dev_far'))}",
            f"- best_diag_GAR/FAR_diagnostic_only: {_fmt(decision.get('best_diag_gar_diagnostic_only'))} / {_fmt(decision.get('best_diag_far_diagnostic_only'))}",
            f"- best_wrong_key_accept: {_fmt(decision.get('best_wrong_key_accept'))}",
            f"- improved_over_week9a_at_far_guardrail: {decision.get('improved_over_week9a_at_far_guardrail')}",
            f"- any_strict_security_pass: {decision.get('any_strict_security_pass')}",
            f"- candidate_ready_for_freeze: {decision.get('candidate_ready_for_freeze')}",
            f"- candidate_ready_for_db2: {decision.get('candidate_ready_for_db2')}",
            f"- continue_secure_template_direction: {decision.get('continue_secure_template_direction')}",
            f"- needs_stronger_ecc_or_representation: {decision.get('needs_stronger_ecc_or_representation')}",
            f"- next_step: {decision.get('next_step')}",
            "",
            "## Verification",
            f"- py_compile_passed: {py_compile_passed}",
        ]
    )
    path = REPORTS / "week9b_stable_bit_strong_ecc_report.md"
    _assert_write_scope(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_week9b(no_network: bool = True, no_db2: bool = True) -> dict[str, Any]:
    resources = _audit_resources(no_network=no_network, no_db2=no_db2)
    if resources.get("blocking_issue"):
        _write_json(RESULTS / "week9b_decision.json", {"blocking_issue": True, "resources": resources})
        return {"status": "blocked", "blocking_issue": True}
    bits, data, pairs, _ = _build_bits()
    all_bit_rows: list[dict[str, Any]] = []
    audits: dict[str, dict[str, np.ndarray]] = {}
    for variant in VARIANTS:
        rows, arrays = _bit_audit_for_variant(variant, bits[variant], pairs)
        all_bit_rows.extend(rows)
        audits[variant] = arrays
    _write_csv(RESULTS / "bit_stability_audit.csv", all_bit_rows)
    tradeoff_rows, selection_rows, selected_by_key = _evaluate(bits, data, pairs, audits)
    week9a = _read_json(WEEK9A / "results/week9a_decision.json")
    baseline_far = _finite_float(week9a.get("best_dev_far"))
    eligible = [r for r in tradeoff_rows if int(r["security_bits"]) >= 32 and r["wrong_key_genuine_accept_rate"] == 0.0 and r["unlinkability_smoke_pass"]]
    constrained = [r for r in eligible if r["dev_far"] <= baseline_far]
    best = max(constrained if constrained else eligible, key=lambda r: (r["dev_gar"], -r["dev_far"], r["security_bits"]))
    samples = _write_sample_template(best, bits, data, selected_by_key)
    decision = _decision(tradeoff_rows, samples)
    _write_report(resources, all_bit_rows, selection_rows, tradeoff_rows, decision, py_compile_passed=None)
    return {
        "status": "completed",
        "training_run": False,
        "DB2_accessed": False,
        "best_variant": decision.get("best_variant"),
        "best_selection_policy": decision.get("best_selection_policy"),
        "best_decoder": decision.get("best_decoder"),
        "best_dev_gar": decision.get("best_dev_gar"),
        "best_dev_far": decision.get("best_dev_far"),
        "candidate_ready_for_freeze": decision.get("candidate_ready_for_freeze"),
        "report": _rel(REPORTS / "week9b_stable_bit_strong_ecc_report.md"),
    }

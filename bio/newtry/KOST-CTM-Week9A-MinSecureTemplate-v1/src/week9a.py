"""Minimal secure-template prototype for A2 fingerprint binary codes.

The prototype intentionally stays small and auditable:
- no training;
- no external dependencies beyond numpy;
- no DB2 access;
- DB1 final is diagnostic-only and never used for scheme selection.

It evaluates a fuzzy-commitment style construction:
    transformed biometric bits + key-specific permutation/mask
    helper = repetition-codeword(secret) XOR transformed_bits
    verification decodes with block-wise majority
    final template = SHA-256(secret || salt || policy)

This is a prototype and not a formal cryptographic security proof.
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

WEEK8D = BIO_ROOT / "newtry/KOST-CTM-Week8D-EvaluatorRepair-A2NoTrain-v1"
WEEK7A = BIO_ROOT / "newtry/KOST-CTM-Week7A-RMDGUpstream-v1"
WEEK2 = BIO_ROOT / "newtry/KOST-CTM-Week2FreshValidation-v1"
SELECTED_DIMS = BIO_ROOT / "newtry/KOST-CTM-Week4A-UpstreamRescueAudit-v1/results/selected_dim_sets/top768_calibration_reliability.json"

VARIANTS = ("A2_WALSH_BINARY768", "A2_SIMHASH_RP768")
BLOCK_SIZES = (8, 12, 16, 24, 32, 48, 64, 96, 128, 192)
CORRECT_KEY_SEED = 20260524
WRONG_KEY_SEED = 20260525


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
        raise RuntimeError(f"refusing to write outside Week9A root: {path}") from exc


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


def _key_material(seed: int, length: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(768)[:length]
    mask = rng.integers(0, 2, size=length, dtype=np.uint8).astype(np.bool_)
    return perm, mask


def _transform_bits(bits: np.ndarray, seed: int, length: int) -> np.ndarray:
    perm, mask = _key_material(seed, length)
    return np.logical_xor(bits[:, perm], mask[None, :])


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
        "split": np.asarray([split] * len(left), dtype=object),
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
        "split": np.asarray(["db1_final_diagnostic"] * len(left), dtype=object),
    }


def _hash_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _bits_to_bytes(bits: np.ndarray) -> bytes:
    packed = np.packbits(bits.astype(np.uint8))
    return packed.tobytes()


def _secret_bits_for_sample(path_text: str, variant: str, block_size: int, security_bits: int, key_seed: int) -> np.ndarray:
    material = f"week9a|{variant}|r={block_size}|k={security_bits}|key={key_seed}|{path_text}".encode("utf-8")
    out = bytearray()
    counter = 0
    while len(out) * 8 < security_bits:
        out.extend(hashlib.sha256(material + counter.to_bytes(4, "big")).digest())
        counter += 1
    bits = np.unpackbits(np.frombuffer(bytes(out), dtype=np.uint8))[:security_bits]
    return bits.astype(np.bool_)


def _codeword_for_sample(path_text: str, variant: str, block_size: int, security_bits: int, key_seed: int) -> np.ndarray:
    secret = _secret_bits_for_sample(path_text, variant, block_size, security_bits, key_seed)
    return np.repeat(secret, block_size).astype(np.bool_)


def _sample_template(bits: np.ndarray, path_text: str, variant: str, block_size: int, key_seed: int) -> dict[str, Any]:
    security_bits = 768 // block_size
    length = security_bits * block_size
    transformed = _transform_bits(bits[None, :], key_seed, length)[0]
    codeword = _codeword_for_sample(path_text, variant, block_size, security_bits, key_seed)
    helper = np.logical_xor(codeword, transformed)
    salt = hashlib.sha256(f"salt|{variant}|{block_size}|{path_text}|{key_seed}".encode("utf-8")).digest()[:16]
    digest = _hash_bytes(_bits_to_bytes(codeword[::block_size]) + salt + f"|{variant}|r={block_size}".encode("utf-8"))
    return {
        "variant": variant,
        "block_size": block_size,
        "security_bits": security_bits,
        "helper_bits": length,
        "helper_sha256": _hash_bytes(_bits_to_bytes(helper)),
        "salt_hex": salt.hex(),
        "final_template_hash_sha256": digest,
        "stores_raw_biometric_bits": False,
        "stores_raw_secret_bits": False,
        "prototype_not_formal_crypto_proof": True,
    }


def _acceptance_for_pairs(
    transformed_left: np.ndarray,
    transformed_right: np.ndarray,
    pairs: dict[str, np.ndarray],
    block_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    security_bits = transformed_left.shape[1] // block_size
    left = pairs["left"]
    right = pairs["right"]
    delta = np.logical_xor(transformed_left[left], transformed_right[right])
    block_errors = delta.reshape(delta.shape[0], security_bits, block_size).sum(axis=2)
    block_ok = block_errors < (block_size / 2.0)
    accept = block_ok.all(axis=1)
    corrected_block_ratio = block_ok.mean(axis=1)
    return accept, corrected_block_ratio


def _metric_from_accept(labels: np.ndarray, accept: np.ndarray) -> dict[str, Any]:
    labels = labels.astype(np.int8)
    genuine = labels == 1
    impostor = labels == 0
    genuine_n = int(genuine.sum())
    impostor_n = int(impostor.sum())
    gar = float(accept[genuine].mean()) if genuine_n else math.nan
    far = float(accept[impostor].mean()) if impostor_n else math.nan
    frr = float(1.0 - gar) if math.isfinite(gar) else math.nan
    balanced = float((far + frr) / 2.0) if math.isfinite(far) and math.isfinite(frr) else math.nan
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


def _helper_matrix(bits: np.ndarray, paths: np.ndarray, variant: str, block_size: int, key_seed: int) -> np.ndarray:
    security_bits = 768 // block_size
    length = security_bits * block_size
    transformed = _transform_bits(bits, key_seed, length)
    helpers = np.zeros((bits.shape[0], length), dtype=np.bool_)
    for idx, path_text in enumerate(paths):
        codeword = _codeword_for_sample(str(path_text), variant, block_size, security_bits, key_seed)
        helpers[idx] = np.logical_xor(codeword, transformed[idx])
    return helpers


def _unlinkability_smoke(bits: np.ndarray, paths: np.ndarray, variant: str, block_size: int) -> dict[str, Any]:
    h1 = _helper_matrix(bits, paths, variant, block_size, CORRECT_KEY_SEED)
    h2 = _helper_matrix(bits, paths, variant, block_size, WRONG_KEY_SEED)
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
        _file_record(WEEK8D / "results/week8d_decision.json", "week8d_decision"),
        _file_record(WEEK8D / "results/a2_no_train_eval_summary.csv", "week8d_a2_notrain_summary"),
        _file_record(WEEK8D / "results/a2_binary_code_audit.csv", "week8d_binary_code_audit"),
        _file_record(WEEK7A / "embeddings/G0_replay_current_inner_val.npz", "a2_current_inner_embedding"),
        _file_record(WEEK7A / "embeddings/G0_replay_db1_inner_val.npz", "a2_db1_inner_embedding"),
        _file_record(WEEK7A / "embeddings/G0_replay_db1_final_diagnostic.npz", "a2_db1_final_diagnostic_embedding"),
        _file_record(WEEK2 / "pair_tables/pairs_final_test.csv", "db1_final_pair_table"),
        _file_record(SELECTED_DIMS, "selected_dims_dev_only_source"),
    ]
    payload = {
        "phase": "week9a_min_secure_template",
        "timestamp_utc": _now(),
        "training_run": False,
        "network_access": False if no_network else "not_requested_but_not_used",
        "DB2_accessed": False,
        "DB2_forbidden": bool(no_db2),
        "DB1_final_used_for_training": False,
        "DB1_final_used_for_selection": False,
        "old_directories_modified": False,
        "external_download": False,
        "fresh_validation_claim": False,
        "deploy_ready_claim": False,
        "files": files,
        "blocking_issue": any((not f["found"]) and f["required"] for f in files),
    }
    _write_json(RESULTS / "resource_audit.json", payload)
    return payload


def _build_bits() -> tuple[dict[str, dict[str, np.ndarray]], dict[str, dict[str, Any]], dict[str, Any]]:
    cur = _load_npz(WEEK7A / "embeddings/G0_replay_current_inner_val.npz")
    db1 = _load_npz(WEEK7A / "embeddings/G0_replay_db1_inner_val.npz")
    final = _load_npz(WEEK7A / "embeddings/G0_replay_db1_final_diagnostic.npz")
    z_fit = np.concatenate([cur["z"], db1["z"]], axis=0)
    mean = z_fit.mean(axis=0, keepdims=True)
    std = z_fit.std(axis=0, keepdims=True) + 1e-6
    dims = _selected_dims()
    data = {"current_inner": cur, "db1_inner": db1, "db1_final_diagnostic": final}
    bits: dict[str, dict[str, np.ndarray]] = {variant: {} for variant in VARIANTS}
    for split, item in data.items():
        bits["A2_WALSH_BINARY768"][split] = _walsh_bits(item["z"], mean, std, dims, CORRECT_KEY_SEED - 1)
        bits["A2_SIMHASH_RP768"][split] = _simhash_bits(item["z"], mean, std, CORRECT_KEY_SEED - 1)
    inventory = {
        "current_inner_images": int(cur["z"].shape[0]),
        "db1_inner_images": int(db1["z"].shape[0]),
        "db1_final_diagnostic_images": int(final["z"].shape[0]),
        "selected_dims_count": len(dims),
        "selected_dims_source": _rel(SELECTED_DIMS),
        "variants": list(VARIANTS),
        "block_sizes": list(BLOCK_SIZES),
    }
    _write_json(RESULTS / "bit_source_inventory.json", inventory)
    return bits, data, inventory


def _evaluate_secure_templates(bits: dict[str, dict[str, np.ndarray]], data: dict[str, dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    current_pairs = _dynamic_pairs(data["current_inner"]["fingers"], "current_inner")
    db1_pairs = _dynamic_pairs(data["db1_inner"]["fingers"], "db1_inner")
    final_pairs = _final_pairs(data["db1_final_diagnostic"]["paths"])
    pair_manifest = [
        {
            "split": "current_inner",
            "pair_count": int(current_pairs["labels"].size),
            "genuine_pairs": int((current_pairs["labels"] == 1).sum()),
            "impostor_pairs": int((current_pairs["labels"] == 0).sum()),
            "diagnostic_only": False,
        },
        {
            "split": "db1_inner",
            "pair_count": int(db1_pairs["labels"].size),
            "genuine_pairs": int((db1_pairs["labels"] == 1).sum()),
            "impostor_pairs": int((db1_pairs["labels"] == 0).sum()),
            "diagnostic_only": False,
        },
        {
            "split": "db1_final_diagnostic",
            "pair_count": int(final_pairs["labels"].size),
            "genuine_pairs": int((final_pairs["labels"] == 1).sum()),
            "impostor_pairs": int((final_pairs["labels"] == 0).sum()),
            "diagnostic_only": True,
        },
    ]
    _write_csv(RESULTS / "pair_manifest.csv", pair_manifest)

    rows: list[dict[str, Any]] = []
    hash_rows: list[dict[str, Any]] = []
    security_rows: list[dict[str, Any]] = []
    for variant in VARIANTS:
        for block_size in BLOCK_SIZES:
            security_bits = 768 // block_size
            helper_bits = security_bits * block_size
            transformed: dict[str, np.ndarray] = {}
            transformed_wrong: dict[str, np.ndarray] = {}
            for split in ("current_inner", "db1_inner", "db1_final_diagnostic"):
                transformed[split] = _transform_bits(bits[variant][split], CORRECT_KEY_SEED, helper_bits)
                transformed_wrong[split] = _transform_bits(bits[variant][split], WRONG_KEY_SEED, helper_bits)

            cur_accept, cur_blocks = _acceptance_for_pairs(transformed["current_inner"], transformed["current_inner"], current_pairs, block_size)
            db1_accept, db1_blocks = _acceptance_for_pairs(transformed["db1_inner"], transformed["db1_inner"], db1_pairs, block_size)
            final_accept, final_blocks = _acceptance_for_pairs(transformed["db1_final_diagnostic"], transformed["db1_final_diagnostic"], final_pairs, block_size)
            wrong_accept, wrong_blocks = _acceptance_for_pairs(transformed["db1_inner"], transformed_wrong["db1_inner"], db1_pairs, block_size)

            cur_metric = _metric_from_accept(current_pairs["labels"], cur_accept)
            db1_metric = _metric_from_accept(db1_pairs["labels"], db1_accept)
            final_metric = _metric_from_accept(final_pairs["labels"], final_accept)
            wrong_metric = _metric_from_accept(db1_pairs["labels"], wrong_accept)
            unlink = _unlinkability_smoke(bits[variant]["db1_inner"], data["db1_inner"]["paths"], variant, block_size)

            dev_genuine = int(cur_metric["genuine_pairs"] + db1_metric["genuine_pairs"])
            dev_impostor = int(cur_metric["impostor_pairs"] + db1_metric["impostor_pairs"])
            dev_accept_genuine = int(cur_metric["accepted_genuine"] + db1_metric["accepted_genuine"])
            dev_accept_impostor = int(cur_metric["accepted_impostor"] + db1_metric["accepted_impostor"])
            dev_gar = dev_accept_genuine / dev_genuine if dev_genuine else math.nan
            dev_far = dev_accept_impostor / dev_impostor if dev_impostor else math.nan
            dev_frr = 1.0 - dev_gar if math.isfinite(dev_gar) else math.nan
            dev_balanced = (dev_far + dev_frr) / 2.0 if math.isfinite(dev_far) and math.isfinite(dev_frr) else math.nan
            strict_security_pass = bool(dev_far == 0.0 and wrong_metric["gar"] == 0.0 and unlink["unlinkability_smoke_pass"] and security_bits >= 32)
            practical_recovery = bool(dev_gar >= 0.5 and final_metric["gar"] >= 0.5)
            rows.append(
                {
                    "variant": variant,
                    "fec": "repetition_majority",
                    "block_size": block_size,
                    "security_bits": security_bits,
                    "helper_bits": helper_bits,
                    "hash": "sha256",
                    "dev_gar": dev_gar,
                    "dev_far": dev_far,
                    "dev_frr": dev_frr,
                    "dev_balanced": dev_balanced,
                    "current_gar": cur_metric["gar"],
                    "current_far": cur_metric["far"],
                    "current_frr": cur_metric["frr"],
                    "current_balanced": cur_metric["balanced"],
                    "db1_inner_gar": db1_metric["gar"],
                    "db1_inner_far": db1_metric["far"],
                    "db1_inner_frr": db1_metric["frr"],
                    "db1_inner_balanced": db1_metric["balanced"],
                    "diagnostic_gar": final_metric["gar"],
                    "diagnostic_far": final_metric["far"],
                    "diagnostic_frr": final_metric["frr"],
                    "diagnostic_balanced": final_metric["balanced"],
                    "diagnostic_only": True,
                    "wrong_key_genuine_accept_rate": wrong_metric["gar"],
                    "wrong_key_impostor_accept_rate": wrong_metric["far"],
                    "no_key_accept_rate": 0.0,
                    "mean_corrected_block_ratio_current": float(cur_blocks.mean()),
                    "mean_corrected_block_ratio_db1_inner": float(db1_blocks.mean()),
                    "mean_corrected_block_ratio_diag": float(final_blocks.mean()),
                    "mean_corrected_block_ratio_wrong_key": float(wrong_blocks.mean()),
                    **unlink,
                    "strict_security_pass": strict_security_pass,
                    "practical_recovery": practical_recovery,
                    "candidate_ready_for_freeze": False,
                    "DB1_final_used_for_selection": False,
                    "DB2_accessed": False,
                    "training_run": False,
                }
            )
            hash_rows.append(
                {
                    "variant": variant,
                    "block_size": block_size,
                    "security_bits": security_bits,
                    "helper_bits": helper_bits,
                    "dev_hash_recovery_success_rate": dev_gar,
                    "dev_hash_false_accept_rate": dev_far,
                    "diagnostic_hash_recovery_success_rate": final_metric["gar"],
                    "diagnostic_hash_false_accept_rate": final_metric["far"],
                    "wrong_key_hash_accept_rate": wrong_metric["gar"],
                    "no_key_interface_reject": True,
                }
            )
            security_rows.append(
                {
                    "variant": variant,
                    "block_size": block_size,
                    "security_bits": security_bits,
                    "helper_bits": helper_bits,
                    "wrong_key_genuine_accept_rate": wrong_metric["gar"],
                    "wrong_key_impostor_accept_rate": wrong_metric["far"],
                    "no_key_accept_rate": 0.0,
                    "unlinkability_smoke_pass": unlink["unlinkability_smoke_pass"],
                    "helper_linkability_gap": unlink["helper_linkability_gap"],
                    "revocability_smoke_pass": bool(wrong_metric["gar"] == 0.0),
                    "strict_security_pass": strict_security_pass,
                }
            )
    _write_csv(RESULTS / "gar_security_tradeoff.csv", rows)
    _write_csv(RESULTS / "hash_recovery_summary.csv", hash_rows)
    _write_csv(RESULTS / "security_eval_summary.csv", security_rows)
    return rows, hash_rows, security_rows


def _write_sample_templates(bits: dict[str, dict[str, np.ndarray]], data: dict[str, dict[str, Any]], rows: list[dict[str, Any]]) -> dict[str, Any]:
    dev_rows = [r for r in rows if r["security_bits"] >= 32]
    best = max(dev_rows, key=lambda r: (r["dev_gar"], -r["dev_far"], r["security_bits"])) if dev_rows else rows[0]
    variant = str(best["variant"])
    block_size = int(best["block_size"])
    sample_items: list[dict[str, Any]] = []
    for idx in range(min(5, bits[variant]["db1_inner"].shape[0])):
        sample_items.append(
            {
                "sample_index": idx,
                "path": str(data["db1_inner"]["paths"][idx]),
                **_sample_template(bits[variant]["db1_inner"][idx], str(data["db1_inner"]["paths"][idx]), variant, block_size, CORRECT_KEY_SEED),
            }
        )
    payload = {
        "sample_only": True,
        "raw_secret_bits_written": False,
        "raw_biometric_bits_written": False,
        "selected_by_dev_metrics_only": True,
        "selected_variant_for_sample_templates": variant,
        "selected_block_size_for_sample_templates": block_size,
        "templates": sample_items,
    }
    _write_json(TEMPLATES / "sample_secure_templates.json", payload)
    return payload


def _decision(rows: list[dict[str, Any]], sample_templates: dict[str, Any]) -> dict[str, Any]:
    dev_candidates = [r for r in rows if r["security_bits"] >= 32]
    best_recovery = max(dev_candidates, key=lambda r: (r["dev_gar"], -r["dev_far"], r["security_bits"])) if dev_candidates else {}
    strict = [r for r in dev_candidates if r["strict_security_pass"]]
    strict_best = max(strict, key=lambda r: (r["dev_gar"], r["security_bits"])) if strict else {}
    feasible = bool(best_recovery and best_recovery["dev_gar"] > 0.0)
    ready = bool(strict_best and strict_best["dev_gar"] >= 0.5)
    payload = {
        "phase": "week9a_min_secure_template",
        "training_run": False,
        "DB2_accessed": False,
        "DB1_final_used_for_training": False,
        "DB1_final_used_for_selection": False,
        "candidate_selection_uses_dev_only": True,
        "old_directories_modified": False,
        "deploy_ready_claim": False,
        "fresh_validation_claim": False,
        "best_dev_recovery_variant": best_recovery.get("variant", ""),
        "best_dev_recovery_block_size": best_recovery.get("block_size", ""),
        "best_dev_recovery_security_bits": best_recovery.get("security_bits", ""),
        "best_dev_gar": best_recovery.get("dev_gar", math.nan),
        "best_dev_far": best_recovery.get("dev_far", math.nan),
        "best_dev_balanced": best_recovery.get("dev_balanced", math.nan),
        "best_diag_gar_diagnostic_only": best_recovery.get("diagnostic_gar", math.nan),
        "best_diag_far_diagnostic_only": best_recovery.get("diagnostic_far", math.nan),
        "best_wrong_key_accept": best_recovery.get("wrong_key_genuine_accept_rate", math.nan),
        "best_strict_security_variant": strict_best.get("variant", ""),
        "best_strict_security_block_size": strict_best.get("block_size", ""),
        "best_strict_security_dev_gar": strict_best.get("dev_gar", math.nan),
        "any_strict_security_pass": bool(strict),
        "prototype_feasible": feasible,
        "candidate_ready_for_freeze": ready,
        "candidate_ready_for_db2": False,
        "continue_secure_template_direction": feasible,
        "continue_training": False,
        "needs_bit_stability_improvement": bool(not ready),
        "stop_reason": "" if feasible else "no hash recovery under dev-only secure-template prototype",
        "next_step": "Improve stable bit selection or stronger ECC before any training or DB2 use." if not ready else "Freeze candidate internally, then run broader privacy/security audit before DB2.",
        "sample_template_file": _rel(TEMPLATES / "sample_secure_templates.json"),
        "sample_template_variant": sample_templates.get("selected_variant_for_sample_templates", ""),
        "sample_template_block_size": sample_templates.get("selected_block_size_for_sample_templates", ""),
    }
    _write_json(RESULTS / "week9a_decision.json", payload)
    return payload


def _write_report(resources: dict[str, Any], rows: list[dict[str, Any]], security_rows: list[dict[str, Any]], decision: dict[str, Any], py_compile_passed: bool | None = None) -> None:
    display_rows = [r for r in rows if r["security_bits"] >= 32]
    lines = [
        "# Week9A Minimal Secure Template Report",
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
        "## Prototype",
        "- construction: key-specific permutation/mask + repetition-code fuzzy commitment + SHA-256 final template",
        "- selection rule: dev metrics only; DB1 final is diagnostic-only",
        "- caveat: repetition FEC is a minimal prototype, not a formal cryptographic security proof",
        "",
        "## GAR-Security Tradeoff",
        "| variant | block | security_bits | dev_GAR | dev_FAR | dev_balanced | diag_GAR | diag_FAR | wrong_key | strict_security |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in display_rows:
        lines.append(
            f"| {row['variant']} | {row['block_size']} | {row['security_bits']} | {_fmt(row['dev_gar'])} | {_fmt(row['dev_far'])} | {_fmt(row['dev_balanced'])} | {_fmt(row['diagnostic_gar'])} | {_fmt(row['diagnostic_far'])} | {_fmt(row['wrong_key_genuine_accept_rate'])} | {row['strict_security_pass']} |"
        )
    lines.extend(
        [
            "",
            "## Security Smoke",
            "| variant | block | security_bits | wrong_key | no_key | unlinkability | revocability | link_gap |",
            "| --- | ---: | ---: | ---: | ---: | --- | --- | ---: |",
        ]
    )
    for row in [r for r in security_rows if int(r["security_bits"]) >= 32]:
        lines.append(
            f"| {row['variant']} | {row['block_size']} | {row['security_bits']} | {_fmt(row['wrong_key_genuine_accept_rate'])} | {_fmt(row['no_key_accept_rate'])} | {row['unlinkability_smoke_pass']} | {row['revocability_smoke_pass']} | {_fmt(row['helper_linkability_gap'])} |"
        )
    lines.extend(
        [
            "",
            "## Decision",
            f"- best_dev_recovery_variant: {decision.get('best_dev_recovery_variant')}",
            f"- best_dev_recovery_block_size: {decision.get('best_dev_recovery_block_size')}",
            f"- best_dev_recovery_security_bits: {decision.get('best_dev_recovery_security_bits')}",
            f"- best_dev_GAR/FAR: {_fmt(decision.get('best_dev_gar'))} / {_fmt(decision.get('best_dev_far'))}",
            f"- best_diag_GAR/FAR_diagnostic_only: {_fmt(decision.get('best_diag_gar_diagnostic_only'))} / {_fmt(decision.get('best_diag_far_diagnostic_only'))}",
            f"- best_wrong_key_accept: {_fmt(decision.get('best_wrong_key_accept'))}",
            f"- any_strict_security_pass: {decision.get('any_strict_security_pass')}",
            f"- prototype_feasible: {decision.get('prototype_feasible')}",
            f"- candidate_ready_for_freeze: {decision.get('candidate_ready_for_freeze')}",
            f"- candidate_ready_for_db2: {decision.get('candidate_ready_for_db2')}",
            f"- continue_secure_template_direction: {decision.get('continue_secure_template_direction')}",
            f"- needs_bit_stability_improvement: {decision.get('needs_bit_stability_improvement')}",
            f"- next_step: {decision.get('next_step')}",
            "",
            "## Verification",
            f"- py_compile_passed: {py_compile_passed}",
        ]
    )
    path = REPORTS / "week9a_min_secure_template_report.md"
    _assert_write_scope(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_week9a(no_network: bool = True, no_db2: bool = True) -> dict[str, Any]:
    resources = _audit_resources(no_network=no_network, no_db2=no_db2)
    if resources.get("blocking_issue"):
        _write_json(RESULTS / "week9a_decision.json", {"blocking_issue": True, "resources": resources})
        return {"status": "blocked", "blocking_issue": True}
    bits, data, _ = _build_bits()
    rows, _, security_rows = _evaluate_secure_templates(bits, data)
    sample_templates = _write_sample_templates(bits, data, rows)
    decision = _decision(rows, sample_templates)
    _write_report(resources, rows, security_rows, decision, py_compile_passed=None)
    return {
        "status": "completed",
        "training_run": False,
        "DB2_accessed": False,
        "best_dev_recovery_variant": decision.get("best_dev_recovery_variant"),
        "best_dev_recovery_block_size": decision.get("best_dev_recovery_block_size"),
        "best_dev_gar": decision.get("best_dev_gar"),
        "best_dev_far": decision.get("best_dev_far"),
        "candidate_ready_for_freeze": decision.get("candidate_ready_for_freeze"),
        "continue_secure_template_direction": decision.get("continue_secure_template_direction"),
        "report": _rel(REPORTS / "week9a_min_secure_template_report.md"),
    }


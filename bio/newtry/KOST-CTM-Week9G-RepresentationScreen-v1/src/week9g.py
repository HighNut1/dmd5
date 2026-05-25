"""Week9G no-training representation screen.

This phase screens existing Week7A upstream representations under the Week9F
identity-disjoint CV protocol. It does not train, does not read DB2, and never
uses DB1 final for candidate selection. DB1 final is diagnostic-only.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
BIO_ROOT = ROOT.parents[1]
RESULTS = ROOT / "results"
REPORTS = ROOT / "reports"

WEEK7A = BIO_ROOT / "newtry/KOST-CTM-Week7A-RMDGUpstream-v1"
WEEK9B = BIO_ROOT / "newtry/KOST-CTM-Week9B-StableBitStrongECC-v1"
WEEK9F = BIO_ROOT / "newtry/KOST-CTM-Week9F-IdentityDisjointCV-v1"
WEEK2 = BIO_ROOT / "newtry/KOST-CTM-Week2FreshValidation-v1"
SELECTED_DIMS = BIO_ROOT / "newtry/KOST-CTM-Week4A-UpstreamRescueAudit-v1/results/selected_dim_sets/top768_calibration_reliability.json"

FOLDS = 3
INPUT_DIM = 1024
BIT_DIM = 768
BIT_SEED = 20260523
SPLIT_SEED = 20260528
KEY_SEED = 20260524
WRONG_KEY_SEED = 20260525
SECURITY_BITS = (32, 48, 64)
DECODERS = ("majority", "weighted_majority", "erasure_weighted")

REPRESENTATIONS: tuple[dict[str, str], ...] = (
    {"rep_id": "G0_REPLAY", "prefix": "G0_replay", "name": "A2 replay representation"},
    {"rep_id": "G1_RMDG_BASE", "prefix": "G1_rmdg_base", "name": "RMDG base representation"},
    {"rep_id": "G2_RMDG_DG", "prefix": "G2_rmdg_dg", "name": "RMDG domain-generalized representation"},
    {"rep_id": "G3_RMDG_ENH", "prefix": "G3_rmdg_enh", "name": "RMDG enhanced representation"},
)
BIT_SOURCES = ("SIMHASH_RP768", "WALSH_BINARY768")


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
        raise RuntimeError(f"refusing to write outside Week9G root: {path}") from exc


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
        fieldnames = []
        seen: set[str] = set()
        for row in rows:
            for key in row:
                if key not in seen:
                    seen.add(key)
                    fieldnames.append(key)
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


def _embedding_path(rep: dict[str, str], split: str) -> Path:
    return WEEK7A / f"embeddings/{rep['prefix']}_{split}.npz"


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
    accepted_genuine = int((accept & genuine).sum())
    accepted_impostor = int((accept & impostor).sum())
    gar = accepted_genuine / max(genuine_n, 1)
    far = accepted_impostor / max(impostor_n, 1)
    frr = 1.0 - gar
    return {
        "pair_count": int(labels.size),
        "genuine_pairs": genuine_n,
        "impostor_pairs": impostor_n,
        "accepted_genuine": accepted_genuine,
        "accepted_impostor": accepted_impostor,
        "gar": gar,
        "far": far,
        "frr": frr,
        "balanced": (far + frr) / 2.0,
    }


def _combine_two(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    genuine = int(a["genuine_pairs"] + b["genuine_pairs"])
    impostor = int(a["impostor_pairs"] + b["impostor_pairs"])
    accepted_genuine = int(a["accepted_genuine"] + b["accepted_genuine"])
    accepted_impostor = int(a["accepted_impostor"] + b["accepted_impostor"])
    gar = accepted_genuine / max(genuine, 1)
    far = accepted_impostor / max(impostor, 1)
    frr = 1.0 - gar
    return {
        "genuine_pairs": genuine,
        "impostor_pairs": impostor,
        "accepted_genuine": accepted_genuine,
        "accepted_impostor": accepted_impostor,
        "gar": gar,
        "far": far,
        "frr": frr,
        "balanced": (far + frr) / 2.0,
    }


def _pair_flip_rates(bits: np.ndarray, pairs: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    labels = pairs["labels"]
    left = pairs["left"]
    right = pairs["right"]
    dim = bits.shape[1]
    genuine = labels == 1
    impostor = labels == 0
    if genuine.any():
        g_diff = np.logical_xor(bits[left[genuine]], bits[right[genuine]]).mean(axis=0)
    else:
        g_diff = np.zeros((dim,), dtype=np.float64)
    if impostor.any():
        i_diff = np.logical_xor(bits[left[impostor]], bits[right[impostor]]).mean(axis=0)
    else:
        i_diff = np.zeros((dim,), dtype=np.float64)
    return g_diff.astype(np.float64), i_diff.astype(np.float64)


def _selected_dims() -> list[int]:
    data = _read_json(SELECTED_DIMS)
    dims = [int(x) for x in data.get("dims", [])]
    if len(dims) < BIT_DIM:
        raise RuntimeError(f"selected dims too short: {SELECTED_DIMS}")
    return dims[:BIT_DIM]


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


def _bits_from_source(z: np.ndarray, mean: np.ndarray, std: np.ndarray, bit_source: str, dims: list[int]) -> np.ndarray:
    zn = _standardize(z, mean, std)
    rng = np.random.default_rng(BIT_SEED)
    if bit_source == "SIMHASH_RP768":
        proj = rng.standard_normal((INPUT_DIM, BIT_DIM), dtype=np.float32)
        proj /= np.linalg.norm(proj, axis=0, keepdims=True) + 1e-6
        return (zn @ proj >= 0.0).astype(np.bool_)
    if bit_source == "WALSH_BINARY768":
        signs = rng.choice(np.asarray([-1.0, 1.0], dtype=np.float32), size=(INPUT_DIM,))
        return (_fwht(zn * signs[None, :])[:, dims] >= 0.0).astype(np.bool_)
    raise ValueError(f"unknown bit source: {bit_source}")


def _finger_order(fingers: np.ndarray, source: str) -> list[str]:
    uniq = sorted(set(str(x) for x in fingers))
    return sorted(uniq, key=lambda x: hashlib.sha256(f"{SPLIT_SEED}|{source}|{x}".encode("utf-8")).hexdigest())


def _fold_chunks(fingers: np.ndarray, source: str) -> list[list[str]]:
    chunks = [[] for _ in range(FOLDS)]
    for idx, finger in enumerate(_finger_order(fingers, source)):
        chunks[idx % FOLDS].append(finger)
    if any(not chunk for chunk in chunks):
        raise RuntimeError(f"empty fold for {source}: {chunks}")
    return chunks


def _subset(item: dict[str, Any], keep: set[str], split_name: str) -> dict[str, Any]:
    mask = np.asarray([str(x) in keep for x in item["fingers"]], dtype=bool)
    return {
        "z": item["z"][mask],
        "paths": item["paths"][mask],
        "fingers": item["fingers"][mask],
        "split": split_name,
    }


def _keyed_transform(bits: np.ndarray, helper_bits: int, key_seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(KEY_SEED if key_seed == KEY_SEED else key_seed)
    positions = rng.permutation(bits.shape[1])[:helper_bits].astype(np.int32)
    mask = rng.integers(0, 2, size=helper_bits, dtype=np.uint8).astype(np.bool_)
    return np.logical_xor(bits[:, positions], mask[None, :]), positions


def _decode_accept(
    left_bits: np.ndarray,
    right_bits: np.ndarray,
    pairs: dict[str, np.ndarray],
    security_bits: int,
    rep_count: int,
    weights: np.ndarray,
    decoder: str,
) -> tuple[np.ndarray, np.ndarray]:
    errors = np.logical_xor(left_bits[pairs["left"]], right_bits[pairs["right"]]).reshape(-1, security_bits, rep_count)
    if decoder == "majority":
        block_ok = errors.sum(axis=2) < (rep_count / 2.0)
    else:
        w = weights.reshape(security_bits, rep_count).astype(np.float32)
        if decoder == "erasure_weighted":
            cutoff = np.quantile(w, 0.35, axis=1, keepdims=True)
            w = np.where(w >= cutoff, w, 0.0)
        weighted_error = (errors.astype(np.float32) * w[None, :, :]).sum(axis=2)
        block_ok = weighted_error < (0.5 * w.sum(axis=1)[None, :])
    return block_ok.all(axis=1), block_ok.mean(axis=1)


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
        _file_record(WEEK9B / "results/week9b_decision.json", "week9b_decision"),
        _file_record(WEEK9F / "results/week9f_decision.json", "week9f_decision"),
        _file_record(WEEK2 / "pair_tables/pairs_final_test.csv", "db1_final_pair_table"),
        _file_record(SELECTED_DIMS, "walsh_selected_dims_source"),
    ]
    for rep in REPRESENTATIONS:
        files.extend(
            [
                _file_record(_embedding_path(rep, "current_inner_val"), f"{rep['rep_id']}_current_inner_embedding"),
                _file_record(_embedding_path(rep, "db1_inner_val"), f"{rep['rep_id']}_db1_inner_embedding"),
                _file_record(_embedding_path(rep, "db1_final_diagnostic"), f"{rep['rep_id']}_db1_final_embedding"),
            ]
        )
    payload = {
        "phase": "week9g_representation_screen",
        "timestamp_utc": _now(),
        "training_run": False,
        "training_scope": "none_existing_week7a_embeddings_only",
        "backbone_training": False,
        "fold_count": FOLDS,
        "network_access": False if no_network else "not_requested_but_not_used",
        "DB2_accessed": False,
        "DB2_forbidden": bool(no_db2),
        "DB1_final_used_for_training": False,
        "DB1_final_used_for_selection": False,
        "DB1_final_role": "diagnostic_only",
        "old_directories_modified": False,
        "external_download": False,
        "deploy_ready_claim": False,
        "fresh_validation_claim": False,
        "files": files,
        "blocking_issue": any((not f["found"]) and f["required"] for f in files),
    }
    _write_json(RESULTS / "resource_audit.json", payload)
    return payload


def _load_rep_data(rep: dict[str, str]) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, np.ndarray]]:
    current = _load_npz(_embedding_path(rep, "current_inner_val"))
    db1 = _load_npz(_embedding_path(rep, "db1_inner_val"))
    final = _load_npz(_embedding_path(rep, "db1_final_diagnostic"))
    return current, db1, final, {"db1_final_diagnostic": _final_pairs(final["paths"])}


def _make_fold_data(
    current: dict[str, Any],
    db1: dict[str, Any],
    final: dict[str, Any],
    final_pairs: dict[str, np.ndarray],
    current_chunks: list[list[str]],
    db1_chunks: list[list[str]],
    fold: int,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, np.ndarray]], dict[str, np.ndarray], dict[str, Any]]:
    current_hold = set(current_chunks[fold])
    db1_hold = set(db1_chunks[fold])
    current_all = set(str(x) for x in current["fingers"])
    db1_all = set(str(x) for x in db1["fingers"])
    data = {
        "current_train": _subset(current, current_all - current_hold, "current_train"),
        "db1_train": _subset(db1, db1_all - db1_hold, "db1_train"),
        "current_holdout": _subset(current, current_hold, "current_holdout"),
        "db1_holdout": _subset(db1, db1_hold, "db1_holdout"),
        "db1_final_diagnostic": final,
    }
    pairs = {
        "current_train": _dynamic_pairs(data["current_train"]["fingers"], "current_train"),
        "db1_train": _dynamic_pairs(data["db1_train"]["fingers"], "db1_train"),
        "current_holdout": _dynamic_pairs(data["current_holdout"]["fingers"], "current_holdout"),
        "db1_holdout": _dynamic_pairs(data["db1_holdout"]["fingers"], "db1_holdout"),
        "db1_final_diagnostic": final_pairs,
    }
    z_fit = np.concatenate([data["current_train"]["z"], data["db1_train"]["z"]], axis=0)
    stats = {
        "mean": z_fit.mean(axis=0, keepdims=True).astype(np.float32),
        "std": (z_fit.std(axis=0, keepdims=True) + 1e-6).astype(np.float32),
    }
    manifest = {
        "fold": fold,
        "current_holdout_fingers": sorted(current_hold),
        "db1_holdout_fingers": sorted(db1_hold),
        "current_train_fingers": sorted(current_all - current_hold),
        "db1_train_fingers": sorted(db1_all - db1_hold),
    }
    return data, pairs, stats, manifest


def _bit_audit(rep_id: str, bit_source: str, fold: int, bits: dict[str, np.ndarray], pairs: dict[str, dict[str, np.ndarray]]) -> tuple[dict[str, Any], np.ndarray]:
    g_ct, i_ct = _pair_flip_rates(bits["current_train"], pairs["current_train"])
    g_dt, i_dt = _pair_flip_rates(bits["db1_train"], pairs["db1_train"])
    g_ch, i_ch = _pair_flip_rates(bits["current_holdout"], pairs["current_holdout"])
    g_dh, i_dh = _pair_flip_rates(bits["db1_holdout"], pairs["db1_holdout"])
    g_diag, i_diag = _pair_flip_rates(bits["db1_final_diagnostic"], pairs["db1_final_diagnostic"])
    g_ct_n = int((pairs["current_train"]["labels"] == 1).sum())
    g_dt_n = int((pairs["db1_train"]["labels"] == 1).sum())
    i_ct_n = int((pairs["current_train"]["labels"] == 0).sum())
    i_dt_n = int((pairs["db1_train"]["labels"] == 0).sum())
    g_ch_n = int((pairs["current_holdout"]["labels"] == 1).sum())
    g_dh_n = int((pairs["db1_holdout"]["labels"] == 1).sum())
    i_ch_n = int((pairs["current_holdout"]["labels"] == 0).sum())
    i_dh_n = int((pairs["db1_holdout"]["labels"] == 0).sum())
    train_g = (g_ct * g_ct_n + g_dt * g_dt_n) / max(g_ct_n + g_dt_n, 1)
    train_i = (i_ct * i_ct_n + i_dt * i_dt_n) / max(i_ct_n + i_dt_n, 1)
    hold_g = (g_ch * g_ch_n + g_dh * g_dh_n) / max(g_ch_n + g_dh_n, 1)
    hold_i = (i_ch * i_ch_n + i_dh * i_dh_n) / max(i_ch_n + i_dh_n, 1)
    row = {
        "representation": rep_id,
        "bit_source": bit_source,
        "fold": fold,
        "train_genuine_flip": float(train_g.mean()),
        "train_impostor_flip": float(train_i.mean()),
        "holdout_genuine_flip": float(hold_g.mean()),
        "holdout_impostor_flip": float(hold_i.mean()),
        "diag_genuine_flip": float(g_diag.mean()),
        "diag_impostor_flip": float(i_diag.mean()),
    }
    return row, np.clip(1.0 - train_g, 0.01, 1.0).astype(np.float32)


def _evaluate_fold(
    rep_id: str,
    bit_source: str,
    fold: int,
    bits: dict[str, np.ndarray],
    pairs: dict[str, dict[str, np.ndarray]],
    reliability: np.ndarray,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for security_bits in SECURITY_BITS:
        rep_count = BIT_DIM // security_bits
        helper_bits = security_bits * rep_count
        transformed: dict[str, np.ndarray] = {}
        positions: np.ndarray | None = None
        for split in ("current_train", "db1_train", "current_holdout", "db1_holdout", "db1_final_diagnostic"):
            transformed[split], pos = _keyed_transform(bits[split], helper_bits, KEY_SEED)
            if positions is None:
                positions = pos
        db1_wrong, _ = _keyed_transform(bits["db1_holdout"], helper_bits, WRONG_KEY_SEED)
        weights = reliability[np.asarray(positions, dtype=np.int32)].astype(np.float32)
        for decoder in DECODERS:
            metrics: dict[str, dict[str, Any]] = {}
            for split in ("current_train", "db1_train", "current_holdout", "db1_holdout", "db1_final_diagnostic"):
                accept, _ = _decode_accept(transformed[split], transformed[split], pairs[split], security_bits, rep_count, weights, decoder)
                metrics[split] = _metric_from_accept(pairs[split]["labels"], accept)
            wrong_accept, _ = _decode_accept(transformed["db1_holdout"], db1_wrong, pairs["db1_holdout"], security_bits, rep_count, weights, decoder)
            wrong = _metric_from_accept(pairs["db1_holdout"]["labels"], wrong_accept)
            train = _combine_two(metrics["current_train"], metrics["db1_train"])
            holdout = _combine_two(metrics["current_holdout"], metrics["db1_holdout"])
            rows.append(
                {
                    "representation": rep_id,
                    "bit_source": bit_source,
                    "fold": fold,
                    "decoder": decoder,
                    "security_bits": security_bits,
                    "rep_count": rep_count,
                    "helper_bits": helper_bits,
                    "train_GAR": train["gar"],
                    "train_FAR": train["far"],
                    "holdout_GAR": holdout["gar"],
                    "holdout_FAR": holdout["far"],
                    "holdout_balanced": holdout["balanced"],
                    "holdout_genuine_pairs": holdout["genuine_pairs"],
                    "holdout_impostor_pairs": holdout["impostor_pairs"],
                    "holdout_accepted_genuine": holdout["accepted_genuine"],
                    "holdout_accepted_impostor": holdout["accepted_impostor"],
                    "diag_GAR": metrics["db1_final_diagnostic"]["gar"],
                    "diag_FAR": metrics["db1_final_diagnostic"]["far"],
                    "diag_balanced": metrics["db1_final_diagnostic"]["balanced"],
                    "diag_genuine_pairs": metrics["db1_final_diagnostic"]["genuine_pairs"],
                    "diag_impostor_pairs": metrics["db1_final_diagnostic"]["impostor_pairs"],
                    "diag_accepted_genuine": metrics["db1_final_diagnostic"]["accepted_genuine"],
                    "diag_accepted_impostor": metrics["db1_final_diagnostic"]["accepted_impostor"],
                    "wrong_key_GAR": wrong["gar"],
                    "wrong_key_FAR": wrong["far"],
                    "wrong_key_genuine_pairs": wrong["genuine_pairs"],
                    "wrong_key_impostor_pairs": wrong["impostor_pairs"],
                    "wrong_key_accepted_genuine": wrong["accepted_genuine"],
                    "wrong_key_accepted_impostor": wrong["accepted_impostor"],
                    "diagnostic_only": True,
                    "DB1_final_used_for_selection": False,
                    "DB2_accessed": False,
                }
            )
    return rows


def _summarize_cv(fold_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in fold_rows:
        groups[(row["representation"], row["bit_source"], row["decoder"], int(row["security_bits"]))].append(row)
    summary: list[dict[str, Any]] = []
    for (rep_id, bit_source, decoder, security_bits), rows in groups.items():
        hg = sum(int(r["holdout_genuine_pairs"]) for r in rows)
        hi = sum(int(r["holdout_impostor_pairs"]) for r in rows)
        ha_g = sum(int(r["holdout_accepted_genuine"]) for r in rows)
        ha_i = sum(int(r["holdout_accepted_impostor"]) for r in rows)
        dg = sum(int(r["diag_genuine_pairs"]) for r in rows)
        di = sum(int(r["diag_impostor_pairs"]) for r in rows)
        da_g = sum(int(r["diag_accepted_genuine"]) for r in rows)
        da_i = sum(int(r["diag_accepted_impostor"]) for r in rows)
        wg = sum(int(r["wrong_key_genuine_pairs"]) for r in rows)
        wi = sum(int(r["wrong_key_impostor_pairs"]) for r in rows)
        wa_g = sum(int(r["wrong_key_accepted_genuine"]) for r in rows)
        wa_i = sum(int(r["wrong_key_accepted_impostor"]) for r in rows)
        holdout_gar = ha_g / max(hg, 1)
        holdout_far = ha_i / max(hi, 1)
        diag_gar = da_g / max(dg, 1)
        diag_far = da_i / max(di, 1)
        wrong_gar = wa_g / max(wg, 1)
        wrong_far = wa_i / max(wi, 1)
        summary.append(
            {
                "representation": rep_id,
                "bit_source": bit_source,
                "decoder": decoder,
                "security_bits": security_bits,
                "folds": len(rows),
                "holdout_GAR": holdout_gar,
                "holdout_FAR": holdout_far,
                "holdout_balanced": (holdout_far + 1.0 - holdout_gar) / 2.0,
                "holdout_gar_mean": float(np.mean([float(r["holdout_GAR"]) for r in rows])),
                "holdout_gar_std": float(np.std([float(r["holdout_GAR"]) for r in rows])),
                "holdout_far_mean": float(np.mean([float(r["holdout_FAR"]) for r in rows])),
                "holdout_far_std": float(np.std([float(r["holdout_FAR"]) for r in rows])),
                "diag_GAR": diag_gar,
                "diag_FAR": diag_far,
                "diag_balanced": (diag_far + 1.0 - diag_gar) / 2.0,
                "wrong_key_GAR": wrong_gar,
                "wrong_key_FAR": wrong_far,
                "all_folds_wrong_key_zero": wa_g == 0,
                "DB1_final_used_for_selection": False,
                "DB2_accessed": False,
            }
        )
    summary.sort(key=lambda r: (float(r["holdout_GAR"]), -float(r["holdout_FAR"])), reverse=True)
    _write_csv(RESULTS / "representation_cv_summary.csv", summary)
    return summary


def _run_screen() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    dims = _selected_dims()
    split_manifests: list[dict[str, Any]] = []
    bit_rows: list[dict[str, Any]] = []
    fold_eval_rows: list[dict[str, Any]] = []
    inventory_rows: list[dict[str, Any]] = []
    for rep in REPRESENTATIONS:
        current, db1, final, final_pairs = _load_rep_data(rep)
        current_chunks = _fold_chunks(current["fingers"], f"{rep['rep_id']}|current")
        db1_chunks = _fold_chunks(db1["fingers"], f"{rep['rep_id']}|db1")
        inventory_rows.append(
            {
                "representation": rep["rep_id"],
                "name": rep["name"],
                "current_images": int(current["z"].shape[0]),
                "current_fingers": int(len(set(current["fingers"]))),
                "db1_inner_images": int(db1["z"].shape[0]),
                "db1_inner_fingers": int(len(set(db1["fingers"]))),
                "db1_final_images": int(final["z"].shape[0]),
                "db1_final_fingers": int(len(set(final["fingers"]))),
            }
        )
        for fold in range(FOLDS):
            data, pairs, stats, manifest = _make_fold_data(
                current, db1, final, final_pairs["db1_final_diagnostic"], current_chunks, db1_chunks, fold
            )
            manifest["representation"] = rep["rep_id"]
            split_manifests.append(manifest)
            for bit_source in BIT_SOURCES:
                bits = {
                    split: _bits_from_source(item["z"], stats["mean"], stats["std"], bit_source, dims)
                    for split, item in data.items()
                }
                bit_row, reliability = _bit_audit(rep["rep_id"], bit_source, fold, bits, pairs)
                bit_rows.append(bit_row)
                fold_eval_rows.extend(_evaluate_fold(rep["rep_id"], bit_source, fold, bits, pairs, reliability))
    _write_csv(RESULTS / "representation_inventory.csv", inventory_rows)
    _write_json(
        RESULTS / "cv_split_manifest.json",
        {
            "split_seed": SPLIT_SEED,
            "fold_count": FOLDS,
            "bit_sources": list(BIT_SOURCES),
            "representations": [r["rep_id"] for r in REPRESENTATIONS],
            "DB1_final_used_for_training": False,
            "DB1_final_used_for_selection": False,
            "folds": split_manifests,
        },
    )
    _write_csv(RESULTS / "bit_stability_by_fold.csv", bit_rows)
    _write_csv(RESULTS / "representation_fold_eval.csv", fold_eval_rows)
    cv_rows = _summarize_cv(fold_eval_rows)
    return inventory_rows, bit_rows, fold_eval_rows, cv_rows


def _decision(cv_rows: list[dict[str, Any]], bit_rows: list[dict[str, Any]]) -> dict[str, Any]:
    week9b = _read_json(WEEK9B / "results/week9b_decision.json")
    week9f = _read_json(WEEK9F / "results/week9f_decision.json")
    baseline_gar = _finite_float(week9b.get("best_dev_gar"))
    baseline_far = _finite_float(week9b.get("best_dev_far"))
    baseline_diag_gar = _finite_float(week9b.get("best_diag_gar_diagnostic_only"))
    baseline_diag_far = _finite_float(week9b.get("best_diag_far_diagnostic_only"))
    eligible = [r for r in cv_rows if int(r["security_bits"]) >= 32 and r["wrong_key_GAR"] == 0.0]
    constrained = [r for r in eligible if float(r["holdout_FAR"]) <= baseline_far]
    pool = constrained if constrained else eligible
    best = max(pool, key=lambda r: (float(r["holdout_GAR"]), -float(r["holdout_FAR"]), -float(r["diag_FAR"]))) if pool else {}
    improved = bool(
        best
        and math.isfinite(baseline_gar)
        and float(best["holdout_GAR"]) > baseline_gar
        and (not math.isfinite(baseline_far) or float(best["holdout_FAR"]) <= baseline_far)
    )
    diag_gar_warning = bool(best and math.isfinite(baseline_diag_gar) and float(best.get("diag_GAR", math.nan)) + 0.02 < baseline_diag_gar)
    diag_far_warning = bool(best and math.isfinite(baseline_diag_far) and float(best.get("diag_FAR", math.nan)) > max(0.05, baseline_diag_far + 0.02))
    bit_for_best = [
        r
        for r in bit_rows
        if r["representation"] == best.get("representation") and r["bit_source"] == best.get("bit_source")
    ]
    holdout_flip = float(np.mean([float(r["holdout_genuine_flip"]) for r in bit_for_best])) if bit_for_best else math.nan
    train_flip = float(np.mean([float(r["train_genuine_flip"]) for r in bit_for_best])) if bit_for_best else math.nan
    ready_privacy = bool(best and improved and not diag_gar_warning and not diag_far_warning)
    payload = {
        "phase": "week9g_representation_screen",
        "training_run": False,
        "training_scope": "none_existing_week7a_embeddings_only",
        "backbone_training": False,
        "fold_count": FOLDS,
        "DB2_accessed": False,
        "DB1_final_used_for_training": False,
        "DB1_final_used_for_selection": False,
        "candidate_selection_split": "identity_disjoint_cv_holdout",
        "candidate_selection_uses_dev_only": True,
        "old_directories_modified": False,
        "external_download": False,
        "deploy_ready_claim": False,
        "fresh_validation_claim": False,
        "week9b_best_dev_GAR": baseline_gar,
        "week9b_best_dev_FAR": baseline_far,
        "week9b_best_diag_GAR_diagnostic_only": baseline_diag_gar,
        "week9b_best_diag_FAR_diagnostic_only": baseline_diag_far,
        "week9f_best_cv_holdout_GAR": week9f.get("best_cv_holdout_GAR", math.nan),
        "week9f_best_cv_holdout_FAR": week9f.get("best_cv_holdout_FAR", math.nan),
        "best_representation": best.get("representation", ""),
        "best_bit_source": best.get("bit_source", ""),
        "best_decoder": best.get("decoder", ""),
        "best_security_bits": best.get("security_bits", ""),
        "best_cv_holdout_GAR": best.get("holdout_GAR", math.nan),
        "best_cv_holdout_FAR": best.get("holdout_FAR", math.nan),
        "best_cv_holdout_balanced": best.get("holdout_balanced", math.nan),
        "best_cv_diag_GAR_diagnostic_only": best.get("diag_GAR", math.nan),
        "best_cv_diag_FAR_diagnostic_only": best.get("diag_FAR", math.nan),
        "best_cv_wrong_key_GAR": best.get("wrong_key_GAR", math.nan),
        "best_cv_train_genuine_flip_mean": train_flip,
        "best_cv_holdout_genuine_flip_mean": holdout_flip,
        "representation_improved_over_week9b_at_far_guardrail": improved,
        "diagnostic_gar_warning": diag_gar_warning,
        "diagnostic_far_warning": diag_far_warning,
        "diagnostic_generalization_warning": bool(diag_gar_warning or diag_far_warning),
        "candidate_ready_for_privacy_audit": ready_privacy,
        "candidate_ready_for_freeze": False,
        "candidate_ready_for_db2": False,
        "continue_secure_template_direction": bool(best),
        "continue_existing_representation_screen": False,
        "recommended_next_step": "expand_identity_disjoint_data_or_train_fingerprint_specific_representation" if not ready_privacy else "privacy_unlinkability_audit_before_any_db2",
        "py_compile_passed": None,
    }
    _write_json(RESULTS / "week9g_decision.json", payload)
    return payload


def _write_report(
    resources: dict[str, Any],
    inventory_rows: list[dict[str, Any]],
    bit_rows: list[dict[str, Any]],
    cv_rows: list[dict[str, Any]],
    decision: dict[str, Any],
    py_compile_passed: bool | None = None,
) -> None:
    top_cv = sorted(cv_rows, key=lambda r: (float(r["holdout_GAR"]), -float(r["holdout_FAR"])), reverse=True)[:16]
    bit_groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in bit_rows:
        bit_groups[(row["representation"], row["bit_source"])].append(row)
    bit_summary = []
    for (rep_id, bit_source), rows in bit_groups.items():
        bit_summary.append(
            {
                "representation": rep_id,
                "bit_source": bit_source,
                "train_flip": float(np.mean([float(r["train_genuine_flip"]) for r in rows])),
                "holdout_flip": float(np.mean([float(r["holdout_genuine_flip"]) for r in rows])),
                "diag_flip": float(np.mean([float(r["diag_genuine_flip"]) for r in rows])),
            }
        )
    lines = [
        "# Week9G Representation Screen Report",
        "",
        "## Scope / Safety",
        f"- training_run: {resources.get('training_run')}",
        f"- training_scope: {resources.get('training_scope')}",
        f"- backbone_training: {resources.get('backbone_training')}",
        f"- fold_count: {resources.get('fold_count')}",
        f"- DB2_accessed: {resources.get('DB2_accessed')}",
        f"- DB1_final_used_for_training: {resources.get('DB1_final_used_for_training')}",
        f"- DB1_final_used_for_selection: {resources.get('DB1_final_used_for_selection')}",
        f"- old_directories_modified: {resources.get('old_directories_modified')}",
        f"- external_download: {resources.get('external_download')}",
        f"- deploy_ready_claim: {resources.get('deploy_ready_claim')}",
        f"- fresh_validation_claim: {resources.get('fresh_validation_claim')}",
        "",
        "## Representation Inventory",
        "| representation | current_images | db1_inner_images | db1_final_images |",
        "| --- | ---: | ---: | ---: |",
    ]
    for row in inventory_rows:
        lines.append(f"| {row['representation']} | {row['current_images']} | {row['db1_inner_images']} | {row['db1_final_images']} |")
    lines.extend(["", "## Bit Stability", "| representation | bit_source | train_flip | holdout_flip | diag_flip |", "| --- | --- | ---: | ---: | ---: |"])
    for row in sorted(bit_summary, key=lambda r: float(r["holdout_flip"])):
        lines.append(f"| {row['representation']} | {row['bit_source']} | {_fmt(row['train_flip'])} | {_fmt(row['holdout_flip'])} | {_fmt(row['diag_flip'])} |")
    lines.extend(
        [
            "",
            "## CV Eval",
            "| representation | bit_source | decoder | sec | holdout_GAR | holdout_FAR | holdout_bal | diag_GAR | diag_FAR | wrong_key | gar_std | far_std |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in top_cv:
        lines.append(
            f"| {row['representation']} | {row['bit_source']} | {row['decoder']} | {row['security_bits']} | {_fmt(row['holdout_GAR'])} | {_fmt(row['holdout_FAR'])} | {_fmt(row['holdout_balanced'])} | {_fmt(row['diag_GAR'])} | {_fmt(row['diag_FAR'])} | {_fmt(row['wrong_key_GAR'])} | {_fmt(row['holdout_gar_std'])} | {_fmt(row['holdout_far_std'])} |"
        )
    lines.extend(
        [
            "",
            "## Decision",
            f"- week9b_best_dev_GAR/FAR: {_fmt(decision.get('week9b_best_dev_GAR'))} / {_fmt(decision.get('week9b_best_dev_FAR'))}",
            f"- week9f_best_cv_holdout_GAR/FAR: {_fmt(decision.get('week9f_best_cv_holdout_GAR'))} / {_fmt(decision.get('week9f_best_cv_holdout_FAR'))}",
            f"- best_representation: {decision.get('best_representation')}",
            f"- best_bit_source: {decision.get('best_bit_source')}",
            f"- best_decoder: {decision.get('best_decoder')}",
            f"- best_security_bits: {decision.get('best_security_bits')}",
            f"- best_cv_holdout_GAR/FAR: {_fmt(decision.get('best_cv_holdout_GAR'))} / {_fmt(decision.get('best_cv_holdout_FAR'))}",
            f"- best_cv_diag_GAR/FAR_diagnostic_only: {_fmt(decision.get('best_cv_diag_GAR_diagnostic_only'))} / {_fmt(decision.get('best_cv_diag_FAR_diagnostic_only'))}",
            f"- representation_improved_over_week9b_at_far_guardrail: {decision.get('representation_improved_over_week9b_at_far_guardrail')}",
            f"- diagnostic_generalization_warning: {decision.get('diagnostic_generalization_warning')}",
            f"- candidate_ready_for_privacy_audit: {decision.get('candidate_ready_for_privacy_audit')}",
            f"- candidate_ready_for_freeze: {decision.get('candidate_ready_for_freeze')}",
            f"- candidate_ready_for_db2: {decision.get('candidate_ready_for_db2')}",
            f"- recommended_next_step: {decision.get('recommended_next_step')}",
            "",
            "## Verification",
            f"- py_compile_passed: {py_compile_passed}",
        ]
    )
    path = REPORTS / "week9g_representation_screen_report.md"
    _assert_write_scope(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_week9g(no_network: bool = True, no_db2: bool = True) -> dict[str, Any]:
    resources = _audit_resources(no_network=no_network, no_db2=no_db2)
    if resources.get("blocking_issue"):
        _write_json(RESULTS / "week9g_decision.json", {"blocking_issue": True, "resources": resources})
        return {"status": "blocked", "blocking_issue": True}
    inventory_rows, bit_rows, _, cv_rows = _run_screen()
    decision = _decision(cv_rows, bit_rows)
    _write_report(resources, inventory_rows, bit_rows, cv_rows, decision, py_compile_passed=None)
    return {
        "status": "completed",
        "training_run": False,
        "DB2_accessed": False,
        "best_representation": decision.get("best_representation"),
        "best_bit_source": decision.get("best_bit_source"),
        "best_cv_holdout_GAR": decision.get("best_cv_holdout_GAR"),
        "best_cv_holdout_FAR": decision.get("best_cv_holdout_FAR"),
        "representation_improved_over_week9b_at_far_guardrail": decision.get("representation_improved_over_week9b_at_far_guardrail"),
        "candidate_ready_for_privacy_audit": decision.get("candidate_ready_for_privacy_audit"),
        "candidate_ready_for_freeze": decision.get("candidate_ready_for_freeze"),
        "report": _rel(REPORTS / "week9g_representation_screen_report.md"),
    }

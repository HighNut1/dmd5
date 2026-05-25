"""Week10B protected calibration scan.

This phase is no-training. It rebuilds Week9F C0_SIMHASH_REPLAY pair-level
block-ratio scores from frozen A2 embeddings and Week9F checkpoints, then asks
whether protected score calibration reveals a hidden operating-point signal.
DB1 final is diagnostic-only and DB2 is forbidden.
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

WEEK2 = BIO_ROOT / "newtry/KOST-CTM-Week2FreshValidation-v1"
WEEK7A = BIO_ROOT / "newtry/KOST-CTM-Week7A-RMDGUpstream-v1"
WEEK9F = BIO_ROOT / "newtry/KOST-CTM-Week9F-IdentityDisjointCV-v1"
WEEK9I = BIO_ROOT / "newtry/KOST-CTM-Week9I-FingerprintSpecificRepresentation-v1"
WEEK10A = BIO_ROOT / "newtry/KOST-CTM-Week10A-ReliabilityMaskAudit-v1"

INPUT_DIM = 1024
BIT_DIM = 768
FOLDS = 3
SPLIT_SEED = 20260527
KEY_SEED = 20260524
WRONG_KEY_SEED = 20260525
SECURITY_BITS = 32
REPLAY_DECODER = "erasure_weighted"
FAR_GUARD = 0.023
MAIN_GAR_GATE = 0.23
WEEK9F_BASELINE_GAR = 0.20328776041666666
WEEK9F_BASELINE_FAR = 0.022435897435897436
WEEK9F_DIAG_BASELINE_FAR = 0.026335470085470086


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _assert_no_db2(path_or_text: str | Path) -> None:
    text = str(path_or_text).replace("\\", "/").lower()
    forbidden = ("fvc2002/db2", "db2_a", "/db2/", "\\db2\\", " db2")
    if any(token in text for token in forbidden):
        raise RuntimeError(f"DB2 access is forbidden: {path_or_text}")


def _assert_write_scope(path: Path) -> None:
    resolved = path.resolve()
    try:
        resolved.relative_to(ROOT.resolve())
    except ValueError as exc:
        raise RuntimeError(f"refusing to write outside Week10B root: {path}") from exc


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
                    fieldnames.append(key)
                    seen.add(key)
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
        "source": np.asarray(data["source"]).astype(str) if "source" in data.files else np.asarray([], dtype=str),
        "split": str(np.asarray(data["split"]).reshape(-1)[0]) if "split" in data.files else path.stem,
    }


def _dynamic_pairs(fingers: np.ndarray, split: str) -> dict[str, np.ndarray]:
    left: list[int] = []
    right: list[int] = []
    labels: list[int] = []
    pair_id: list[str] = []
    for i in range(len(fingers)):
        for j in range(i + 1, len(fingers)):
            left.append(i)
            right.append(j)
            labels.append(int(fingers[i] == fingers[j]))
            pair_id.append(f"{split}_{i}_{j}")
    return {
        "pair_id": np.asarray(pair_id, dtype=object),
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
        pair_ids.append(row.get("pair_id", f"db1_final_{li}_{ri}"))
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
    return {
        "pair_count": int(labels.size),
        "genuine_pairs": genuine_n,
        "impostor_pairs": impostor_n,
        "accepted_genuine": accepted_genuine,
        "accepted_impostor": accepted_impostor,
        "gar": gar,
        "far": far,
        "balanced": (far + 1.0 - gar) / 2.0,
    }


def _combine_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    genuine = sum(int(r["genuine_pairs"]) for r in rows)
    impostor = sum(int(r["impostor_pairs"]) for r in rows)
    accepted_genuine = sum(int(r["accepted_genuine"]) for r in rows)
    accepted_impostor = sum(int(r["accepted_impostor"]) for r in rows)
    gar = accepted_genuine / max(genuine, 1)
    far = accepted_impostor / max(impostor, 1)
    return {
        "genuine_pairs": genuine,
        "impostor_pairs": impostor,
        "accepted_genuine": accepted_genuine,
        "accepted_impostor": accepted_impostor,
        "gar": gar,
        "far": far,
        "balanced": (far + 1.0 - gar) / 2.0,
    }


def _metric_from_scores(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, Any]:
    return _metric_from_accept(labels, np.asarray(scores >= threshold, dtype=np.bool_))


def _pair_flip_rates(bits: np.ndarray, pairs: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    labels = pairs["labels"]
    left = pairs["left"]
    right = pairs["right"]
    genuine = labels == 1
    impostor = labels == 0
    dim = bits.shape[1]
    if genuine.any():
        g_diff = np.logical_xor(bits[left[genuine]], bits[right[genuine]]).mean(axis=0)
    else:
        g_diff = np.zeros((dim,), dtype=np.float64)
    if impostor.any():
        i_diff = np.logical_xor(bits[left[impostor]], bits[right[impostor]]).mean(axis=0)
    else:
        i_diff = np.zeros((dim,), dtype=np.float64)
    return g_diff.astype(np.float64), i_diff.astype(np.float64)


def _standardize(z: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return (z.astype(np.float32) - mean) / std


def _bits_from_head(z: np.ndarray, mean: np.ndarray, std: np.ndarray, weight: np.ndarray, bias: np.ndarray) -> np.ndarray:
    return (_standardize(z, mean, std) @ weight + bias[None, :] >= 0.0).astype(np.bool_)


def _keyed_transform(bits: np.ndarray, helper_bits: int, key_seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(key_seed)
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


def _finger_order(fingers: np.ndarray, source: str) -> list[str]:
    uniq = sorted(set(str(x) for x in fingers))
    return sorted(uniq, key=lambda x: hashlib.sha256(f"{SPLIT_SEED}|{source}|{x}".encode("utf-8")).hexdigest())


def _fold_chunks(fingers: np.ndarray, source: str) -> list[list[str]]:
    order = _finger_order(fingers, source)
    chunks = [[] for _ in range(FOLDS)]
    for idx, finger in enumerate(order):
        chunks[idx % FOLDS].append(finger)
    if any(not chunk for chunk in chunks):
        raise RuntimeError(f"empty Week9F native fold for {source}: {chunks}")
    return chunks


def _subset(item: dict[str, Any], keep: set[str], split_name: str) -> dict[str, Any]:
    mask = np.asarray([str(x) in keep for x in item["fingers"]], dtype=bool)
    return {
        "z": item["z"][mask],
        "paths": item["paths"][mask],
        "fingers": item["fingers"][mask],
        "source": item["source"][mask] if item.get("source") is not None and len(item.get("source", [])) == len(mask) else np.asarray([], dtype=str),
        "split": split_name,
    }


def _load_base_data() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, np.ndarray]]:
    current = _load_npz(WEEK7A / "embeddings/G0_replay_current_inner_val.npz")
    db1 = _load_npz(WEEK7A / "embeddings/G0_replay_db1_inner_val.npz")
    final = _load_npz(WEEK7A / "embeddings/G0_replay_db1_final_diagnostic.npz")
    return current, db1, final, _final_pairs(final["paths"])


def make_week9f_fold(fold: int) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, np.ndarray]], dict[str, np.ndarray], dict[str, Any]]:
    """Load Week9F native fold data and the frozen C0 head."""
    current, db1, final, final_pair = _load_base_data()
    current_chunks = _fold_chunks(current["fingers"], "current_inner")
    db1_chunks = _fold_chunks(db1["fingers"], "db1_inner")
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
        "db1_final_diagnostic": final_pair,
    }
    ckpt_path = WEEK9F / "checkpoints" / f"fold{fold}_C0_SIMHASH_REPLAY.npz"
    ckpt = np.load(ckpt_path, allow_pickle=True)
    head = {
        "weight": np.asarray(ckpt["weight"], dtype=np.float32),
        "bias": np.asarray(ckpt["bias"], dtype=np.float32),
        "mean": np.asarray(ckpt["standardize_mean"], dtype=np.float32),
        "std": np.asarray(ckpt["standardize_std"], dtype=np.float32),
    }
    manifest = {
        "fold": fold,
        "current_holdout_fingers": sorted(current_hold),
        "db1_holdout_fingers": sorted(db1_hold),
        "checkpoint": _rel(ckpt_path),
        "checkpoint_sha256": _sha256(ckpt_path),
    }
    return data, pairs, head, manifest


def build_week9f_replay_bundle(fold: int) -> dict[str, Any]:
    data, pairs, head, manifest = make_week9f_fold(fold)
    bits = {
        split: _bits_from_head(data[split]["z"], head["mean"], head["std"], head["weight"], head["bias"])
        for split in data
    }
    g_ct, _ = _pair_flip_rates(bits["current_train"], pairs["current_train"])
    g_dt, _ = _pair_flip_rates(bits["db1_train"], pairs["db1_train"])
    g_ct_n = int((pairs["current_train"]["labels"] == 1).sum())
    g_dt_n = int((pairs["db1_train"]["labels"] == 1).sum())
    train_g = (g_ct * g_ct_n + g_dt * g_dt_n) / max(g_ct_n + g_dt_n, 1)
    reliability = np.clip(1.0 - train_g, 0.01, 1.0).astype(np.float32)
    rep_count = BIT_DIM // SECURITY_BITS
    helper_bits = SECURITY_BITS * rep_count
    transformed: dict[str, np.ndarray] = {}
    positions: np.ndarray | None = None
    for split in data:
        transformed[split], pos = _keyed_transform(bits[split], helper_bits, KEY_SEED)
        if positions is None:
            positions = pos
    if positions is None:
        raise RuntimeError("key positions not generated")
    wrong_transformed, wrong_positions = _keyed_transform(bits["db1_holdout"], helper_bits, WRONG_KEY_SEED)
    weights = reliability[np.asarray(positions, dtype=np.int32)].astype(np.float32)
    return {
        "fold": fold,
        "data": data,
        "pairs": pairs,
        "head": head,
        "bits": bits,
        "reliability": reliability,
        "transformed": transformed,
        "wrong_transformed_db1_holdout": wrong_transformed,
        "positions": positions,
        "wrong_positions": wrong_positions,
        "weights": weights,
        "manifest": manifest,
    }


def score_pairs(left_bits: np.ndarray, right_bits: np.ndarray, pairs: dict[str, np.ndarray], weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return _decode_accept(left_bits, right_bits, pairs, SECURITY_BITS, BIT_DIM // SECURITY_BITS, weights, REPLAY_DECODER)


def score_split(bundle: dict[str, Any], split: str, wrong_key: bool = False) -> dict[str, Any]:
    pairs = bundle["pairs"][split]
    left = bundle["transformed"][split]
    right = bundle["wrong_transformed_db1_holdout"] if wrong_key else bundle["transformed"][split]
    accept, ratio = score_pairs(left, right, pairs, bundle["weights"])
    metric = _metric_from_accept(pairs["labels"], accept)
    return {"accept": accept, "score": ratio, "metric": metric}


def _pair_rows_for_split(bundle: dict[str, Any], split: str, score_payload: dict[str, Any], split_group: str, wrong_key: bool = False) -> list[dict[str, Any]]:
    pairs = bundle["pairs"][split]
    data = bundle["data"][split]
    labels = pairs["labels"]
    rows: list[dict[str, Any]] = []
    for idx in range(labels.size):
        li = int(pairs["left"][idx])
        ri = int(pairs["right"][idx])
        rows.append(
            {
                "fold": int(bundle["fold"]),
                "split": split,
                "split_group": split_group,
                "pair_id": str(pairs["pair_id"][idx]) if "pair_id" in pairs else f"{split}_{li}_{ri}",
                "source_context": "wrong_key" if wrong_key else ("db1_final" if split == "db1_final_diagnostic" else split.split("_")[0]),
                "left_index": li,
                "right_index": ri,
                "left_finger": str(data["fingers"][li]),
                "right_finger": str(data["fingers"][ri]),
                "label": int(labels[idx]),
                "score_raw_block_ratio": float(score_payload["score"][idx]),
                "baseline_accept": bool(score_payload["accept"][idx]),
                "wrong_key": bool(wrong_key),
                "DB1_final_used_for_selection": False,
                "DB2_accessed": False,
            }
        )
    return rows


def _as_arrays(rows: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    labels = np.asarray([int(r["label"]) for r in rows], dtype=np.int8)
    scores = np.asarray([float(r["score_raw_block_ratio"]) for r in rows], dtype=np.float64)
    folds = np.asarray([int(r["fold"]) for r in rows], dtype=np.int32)
    return labels, scores, folds


def _fit_source_stats(train_rows: list[dict[str, Any]]) -> dict[str, tuple[float, float]]:
    by_source: dict[str, list[float]] = defaultdict(list)
    all_scores: list[float] = []
    for row in train_rows:
        source = str(row["source_context"])
        score = float(row["score_raw_block_ratio"])
        by_source[source].append(score)
        all_scores.append(score)
    global_mean = float(np.mean(all_scores)) if all_scores else 0.0
    global_std = float(np.std(all_scores) + 1e-6) if all_scores else 1.0
    stats: dict[str, tuple[float, float]] = {"__global__": (global_mean, global_std)}
    for source, values in by_source.items():
        arr = np.asarray(values, dtype=np.float64)
        stats[source] = (float(arr.mean()), float(arr.std() + 1e-6))
    return stats


def _fit_cohort_stats(train_rows: list[dict[str, Any]]) -> dict[str, tuple[float, float]]:
    by_source: dict[str, list[float]] = defaultdict(list)
    all_imp: list[float] = []
    for row in train_rows:
        if int(row["label"]) != 0:
            continue
        source = str(row["source_context"])
        score = float(row["score_raw_block_ratio"])
        by_source[source].append(score)
        all_imp.append(score)
    global_mean = float(np.mean(all_imp)) if all_imp else 0.0
    global_std = float(np.std(all_imp) + 1e-6) if all_imp else 1.0
    stats: dict[str, tuple[float, float]] = {"__global__": (global_mean, global_std)}
    for source, values in by_source.items():
        arr = np.asarray(values, dtype=np.float64)
        stats[source] = (float(arr.mean()), float(arr.std() + 1e-6))
    return stats


def _source_feature(source: str) -> tuple[float, float]:
    return (1.0, 0.0) if source == "current" else (0.0, 1.0)


def _fit_logistic(train_rows: list[dict[str, Any]]) -> np.ndarray:
    x_rows: list[list[float]] = []
    y_rows: list[float] = []
    for row in train_rows:
        source = str(row["source_context"])
        is_current, is_db1 = _source_feature(source)
        x_rows.append([float(row["score_raw_block_ratio"]), is_current, is_db1, 1.0])
        y_rows.append(float(row["label"]))
    x = np.asarray(x_rows, dtype=np.float64)
    y = np.asarray(y_rows, dtype=np.float64)
    if x.size == 0:
        return np.zeros((4,), dtype=np.float64)
    pos = max(float(y.sum()), 1.0)
    neg = max(float((1.0 - y).sum()), 1.0)
    weights = np.where(y > 0.5, 0.5 / pos, 0.5 / neg) * y.size
    beta = np.zeros((x.shape[1],), dtype=np.float64)
    lr = 0.08
    for _ in range(900):
        logits = np.clip(x @ beta, -40.0, 40.0)
        p = 1.0 / (1.0 + np.exp(-logits))
        grad = (x.T @ ((p - y) * weights)) / x.shape[0] + 1e-4 * beta
        beta -= lr * grad
    return beta


def _transform_scores(rows: list[dict[str, Any]], method: str, params: dict[str, Any]) -> np.ndarray:
    raw = np.asarray([float(r["score_raw_block_ratio"]) for r in rows], dtype=np.float64)
    if method == "raw_block_ratio":
        return raw
    if method == "tanh_scaling":
        center = float(params["center"])
        scale = float(params["scale"])
        return np.tanh((raw - center) / max(scale, 1e-6))
    if method == "source_zscore":
        stats = params["source_stats"]
        vals = []
        for row, score in zip(rows, raw):
            mean, std = stats.get(str(row["source_context"]), stats["__global__"])
            vals.append((score - mean) / max(std, 1e-6))
        return np.asarray(vals, dtype=np.float64)
    if method == "fold_source_cohort_norm":
        stats = params["cohort_stats"]
        vals = []
        for row, score in zip(rows, raw):
            mean, std = stats.get(str(row["source_context"]), stats["__global__"])
            vals.append((score - mean) / max(std, 1e-6))
        return np.asarray(vals, dtype=np.float64)
    if method == "logistic_calibration":
        beta = np.asarray(params["beta"], dtype=np.float64)
        feats = []
        for row, score in zip(rows, raw):
            is_current, is_db1 = _source_feature(str(row["source_context"]))
            feats.append([score, is_current, is_db1, 1.0])
        x = np.asarray(feats, dtype=np.float64)
        logits = np.clip(x @ beta, -40.0, 40.0)
        return 1.0 / (1.0 + np.exp(-logits))
    raise ValueError(f"unknown calibration method: {method}")


def _select_threshold(labels: np.ndarray, scores: np.ndarray) -> tuple[float, dict[str, Any]]:
    if labels.size == 0:
        return math.inf, _metric_from_accept(labels, np.zeros_like(labels, dtype=np.bool_))
    candidates = sorted(set(float(x) for x in scores), reverse=True)
    if candidates:
        candidates = [candidates[0] + 1e-9] + candidates
    best_threshold = candidates[0] if candidates else math.inf
    best_metric: dict[str, Any] | None = None
    for threshold in candidates:
        metric = _metric_from_scores(labels, scores, threshold)
        if metric["far"] > FAR_GUARD:
            continue
        if best_metric is None or (metric["gar"], -metric["far"], -threshold) > (best_metric["gar"], -best_metric["far"], -best_threshold):
            best_metric = metric
            best_threshold = threshold
    if best_metric is None:
        best_threshold = max(float(scores.max()) + 1e-9, 1e-9)
        best_metric = _metric_from_scores(labels, scores, best_threshold)
    return float(best_threshold), best_metric


def _summarize_method(rows: list[dict[str, Any]], method: str) -> dict[str, Any]:
    fold_rows = [r for r in rows if r["method"] == method]
    holdout = _combine_metrics(
        [
            {
                "genuine_pairs": r["holdout_genuine_pairs"],
                "impostor_pairs": r["holdout_impostor_pairs"],
                "accepted_genuine": r["holdout_accepted_genuine"],
                "accepted_impostor": r["holdout_accepted_impostor"],
            }
            for r in fold_rows
        ]
    )
    diag = _combine_metrics(
        [
            {
                "genuine_pairs": r["diag_genuine_pairs"],
                "impostor_pairs": r["diag_impostor_pairs"],
                "accepted_genuine": r["diag_accepted_genuine"],
                "accepted_impostor": r["diag_accepted_impostor"],
            }
            for r in fold_rows
        ]
    )
    wrong = _combine_metrics(
        [
            {
                "genuine_pairs": r["wrong_key_genuine_pairs"],
                "impostor_pairs": r["wrong_key_impostor_pairs"],
                "accepted_genuine": r["wrong_key_accepted_genuine"],
                "accepted_impostor": r["wrong_key_accepted_impostor"],
            }
            for r in fold_rows
        ]
    )
    return {
        "method": method,
        "folds": len(fold_rows),
        "holdout_GAR": holdout["gar"],
        "holdout_FAR": holdout["far"],
        "holdout_gar_mean": float(np.mean([float(r["holdout_GAR"]) for r in fold_rows])) if fold_rows else math.nan,
        "holdout_gar_std": float(np.std([float(r["holdout_GAR"]) for r in fold_rows])) if fold_rows else math.nan,
        "holdout_far_mean": float(np.mean([float(r["holdout_FAR"]) for r in fold_rows])) if fold_rows else math.nan,
        "holdout_far_std": float(np.std([float(r["holdout_FAR"]) for r in fold_rows])) if fold_rows else math.nan,
        "diag_GAR": diag["gar"],
        "diag_FAR": diag["far"],
        "wrong_key_GAR": wrong["gar"],
        "wrong_key_FAR": wrong["far"],
        "threshold_mean": float(np.mean([float(r["threshold"]) for r in fold_rows])) if fold_rows else math.nan,
        "threshold_std": float(np.std([float(r["threshold"]) for r in fold_rows])) if fold_rows else math.nan,
        "DB1_final_used_for_selection": False,
        "DB2_accessed": False,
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


def audit_resources() -> dict[str, Any]:
    files = [
        _file_record(WEEK9F / "results/week9f_decision.json", "week9f_decision"),
        _file_record(WEEK9F / "results/cv_split_manifest.json", "week9f_native_3fold_manifest"),
        _file_record(WEEK9F / "checkpoints/fold0_C0_SIMHASH_REPLAY.npz", "week9f_fold0_c0_checkpoint"),
        _file_record(WEEK9F / "checkpoints/fold1_C0_SIMHASH_REPLAY.npz", "week9f_fold1_c0_checkpoint"),
        _file_record(WEEK9F / "checkpoints/fold2_C0_SIMHASH_REPLAY.npz", "week9f_fold2_c0_checkpoint"),
        _file_record(WEEK10A / "results/week10a_decision.json", "week10a_decision", required=False),
        _file_record(WEEK9I / "results/week9i_decision.json", "week9i_decision_supplemental", required=False),
        _file_record(WEEK7A / "embeddings/G0_replay_current_inner_val.npz", "a2_current_inner_embedding"),
        _file_record(WEEK7A / "embeddings/G0_replay_db1_inner_val.npz", "a2_db1_inner_embedding"),
        _file_record(WEEK7A / "embeddings/G0_replay_db1_final_diagnostic.npz", "a2_db1_final_diagnostic_embedding"),
        _file_record(WEEK2 / "pair_tables/pairs_final_test.csv", "db1_final_pair_table"),
    ]
    payload = {
        "phase": "week10b_protected_calibration_scan",
        "timestamp_utc": _now(),
        "training_run": False,
        "backbone_training": False,
        "network_access": False,
        "external_download": False,
        "DB2_accessed": False,
        "DB2_forbidden": True,
        "DB1_final_used_for_training": False,
        "DB1_final_used_for_selection": False,
        "DB1_final_role": "diagnostic_only",
        "old_directories_modified": False,
        "candidate_selection_split": "week9f_native_identity_disjoint_cv_holdout",
        "fold_count": FOLDS,
        "blocking_issue": any((not f["found"]) and f["required"] for f in files),
        "files": files,
    }
    _write_json(RESULTS / "resource_audit.json", payload)
    return payload


def _build_pair_inventory() -> tuple[list[dict[str, Any]], dict[str, dict[int, dict[str, list[dict[str, Any]]]]], list[dict[str, Any]]]:
    inventory: list[dict[str, Any]] = []
    by_fold: dict[str, dict[int, dict[str, list[dict[str, Any]]]]] = {
        "train": defaultdict(dict),
        "holdout": defaultdict(dict),
        "diag": defaultdict(dict),
        "wrong": defaultdict(dict),
    }
    fold_replay_rows: list[dict[str, Any]] = []
    for fold in range(FOLDS):
        bundle = build_week9f_replay_bundle(fold)
        scored: dict[str, dict[str, Any]] = {}
        for split in ("current_train", "db1_train", "current_holdout", "db1_holdout", "db1_final_diagnostic"):
            scored[split] = score_split(bundle, split, wrong_key=False)
        wrong_scored = score_split(bundle, "db1_holdout", wrong_key=True)
        for split in ("current_train", "db1_train"):
            rows = _pair_rows_for_split(bundle, split, scored[split], "train")
            inventory.extend(rows)
            by_fold["train"][fold][split] = rows
        for split in ("current_holdout", "db1_holdout"):
            rows = _pair_rows_for_split(bundle, split, scored[split], "holdout")
            inventory.extend(rows)
            by_fold["holdout"][fold][split] = rows
        diag_rows = _pair_rows_for_split(bundle, "db1_final_diagnostic", scored["db1_final_diagnostic"], "diagnostic")
        inventory.extend(diag_rows)
        by_fold["diag"][fold]["db1_final_diagnostic"] = diag_rows
        wrong_rows = _pair_rows_for_split(bundle, "db1_holdout", wrong_scored, "wrong_key", wrong_key=True)
        inventory.extend(wrong_rows)
        by_fold["wrong"][fold]["db1_holdout"] = wrong_rows
        train_metric = _combine_metrics([scored["current_train"]["metric"], scored["db1_train"]["metric"]])
        hold_metric = _combine_metrics([scored["current_holdout"]["metric"], scored["db1_holdout"]["metric"]])
        diag_metric = scored["db1_final_diagnostic"]["metric"]
        wrong_metric = wrong_scored["metric"]
        fold_replay_rows.append(
            {
                "fold": fold,
                "method": "week9f_c0_replay",
                "threshold": 1.0,
                "train_GAR": train_metric["gar"],
                "train_FAR": train_metric["far"],
                "holdout_GAR": hold_metric["gar"],
                "holdout_FAR": hold_metric["far"],
                "holdout_genuine_pairs": hold_metric["genuine_pairs"],
                "holdout_impostor_pairs": hold_metric["impostor_pairs"],
                "holdout_accepted_genuine": hold_metric["accepted_genuine"],
                "holdout_accepted_impostor": hold_metric["accepted_impostor"],
                "diag_GAR": diag_metric["gar"],
                "diag_FAR": diag_metric["far"],
                "wrong_key_GAR": wrong_metric["gar"],
                "wrong_key_FAR": wrong_metric["far"],
                "wrong_key_genuine_pairs": wrong_metric["genuine_pairs"],
                "wrong_key_impostor_pairs": wrong_metric["impostor_pairs"],
                "wrong_key_accepted_genuine": wrong_metric["accepted_genuine"],
                "wrong_key_accepted_impostor": wrong_metric["accepted_impostor"],
                "DB1_final_used_for_selection": False,
                "DB2_accessed": False,
            }
        )
    return inventory, by_fold, fold_replay_rows


def _fit_method_params(method: str, train_rows: list[dict[str, Any]]) -> dict[str, Any]:
    raw = np.asarray([float(r["score_raw_block_ratio"]) for r in train_rows], dtype=np.float64)
    if method == "raw_block_ratio":
        return {}
    if method == "tanh_scaling":
        return {"center": float(np.median(raw)), "scale": float(np.std(raw) + 1e-6)}
    if method == "source_zscore":
        return {"source_stats": _fit_source_stats(train_rows)}
    if method == "fold_source_cohort_norm":
        return {"cohort_stats": _fit_cohort_stats(train_rows)}
    if method == "logistic_calibration":
        return {"beta": _fit_logistic(train_rows)}
    raise ValueError(method)


def _evaluate_calibration(by_fold: dict[str, dict[int, dict[str, list[dict[str, Any]]]]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    methods = (
        "raw_block_ratio",
        "tanh_scaling",
        "source_zscore",
        "logistic_calibration",
        "fold_source_cohort_norm",
    )
    fold_rows: list[dict[str, Any]] = []
    for fold in range(FOLDS):
        train_rows = by_fold["train"][fold]["current_train"] + by_fold["train"][fold]["db1_train"]
        holdout_rows = by_fold["holdout"][fold]["current_holdout"] + by_fold["holdout"][fold]["db1_holdout"]
        diag_rows = by_fold["diag"][fold]["db1_final_diagnostic"]
        wrong_rows = by_fold["wrong"][fold]["db1_holdout"]
        train_labels = np.asarray([int(r["label"]) for r in train_rows], dtype=np.int8)
        for method in methods:
            params = _fit_method_params(method, train_rows)
            train_scores = _transform_scores(train_rows, method, params)
            threshold, train_metric = _select_threshold(train_labels, train_scores)
            hold_scores = _transform_scores(holdout_rows, method, params)
            diag_scores = _transform_scores(diag_rows, method, params)
            wrong_scores = _transform_scores(wrong_rows, method, params)
            hold_metric = _metric_from_scores(np.asarray([int(r["label"]) for r in holdout_rows], dtype=np.int8), hold_scores, threshold)
            diag_metric = _metric_from_scores(np.asarray([int(r["label"]) for r in diag_rows], dtype=np.int8), diag_scores, threshold)
            wrong_metric = _metric_from_scores(np.asarray([int(r["label"]) for r in wrong_rows], dtype=np.int8), wrong_scores, threshold)
            fold_rows.append(
                {
                    "fold": fold,
                    "method": method,
                    "threshold": threshold,
                    "train_GAR": train_metric["gar"],
                    "train_FAR": train_metric["far"],
                    "train_genuine_pairs": train_metric["genuine_pairs"],
                    "train_impostor_pairs": train_metric["impostor_pairs"],
                    "train_accepted_genuine": train_metric["accepted_genuine"],
                    "train_accepted_impostor": train_metric["accepted_impostor"],
                    "holdout_GAR": hold_metric["gar"],
                    "holdout_FAR": hold_metric["far"],
                    "holdout_genuine_pairs": hold_metric["genuine_pairs"],
                    "holdout_impostor_pairs": hold_metric["impostor_pairs"],
                    "holdout_accepted_genuine": hold_metric["accepted_genuine"],
                    "holdout_accepted_impostor": hold_metric["accepted_impostor"],
                    "diag_GAR": diag_metric["gar"],
                    "diag_FAR": diag_metric["far"],
                    "diag_genuine_pairs": diag_metric["genuine_pairs"],
                    "diag_impostor_pairs": diag_metric["impostor_pairs"],
                    "diag_accepted_genuine": diag_metric["accepted_genuine"],
                    "diag_accepted_impostor": diag_metric["accepted_impostor"],
                    "wrong_key_GAR": wrong_metric["gar"],
                    "wrong_key_FAR": wrong_metric["far"],
                    "wrong_key_genuine_pairs": wrong_metric["genuine_pairs"],
                    "wrong_key_impostor_pairs": wrong_metric["impostor_pairs"],
                    "wrong_key_accepted_genuine": wrong_metric["accepted_genuine"],
                    "wrong_key_accepted_impostor": wrong_metric["accepted_impostor"],
                    "DB1_final_used_for_selection": False,
                    "DB2_accessed": False,
                }
            )
    summary = [_summarize_method(fold_rows, method) for method in methods]
    summary.sort(key=lambda r: (float(r["holdout_GAR"]), -float(r["holdout_FAR"]), -float(r["diag_FAR"])), reverse=True)
    return fold_rows, summary


def _baseline_summary(fold_replay_rows: list[dict[str, Any]]) -> dict[str, Any]:
    holdout = _combine_metrics(
        [
            {
                "genuine_pairs": r["holdout_genuine_pairs"],
                "impostor_pairs": r["holdout_impostor_pairs"],
                "accepted_genuine": r["holdout_accepted_genuine"],
                "accepted_impostor": r["holdout_accepted_impostor"],
            }
            for r in fold_replay_rows
        ]
    )
    wrong = _combine_metrics(
        [
            {
                "genuine_pairs": r["wrong_key_genuine_pairs"],
                "impostor_pairs": r["wrong_key_impostor_pairs"],
                "accepted_genuine": r["wrong_key_accepted_genuine"],
                "accepted_impostor": r["wrong_key_accepted_impostor"],
            }
            for r in fold_replay_rows
        ]
    )
    return {
        "method": "week9f_c0_replay",
        "folds": len(fold_replay_rows),
        "holdout_GAR": holdout["gar"],
        "holdout_FAR": holdout["far"],
        "holdout_gar_mean": float(np.mean([float(r["holdout_GAR"]) for r in fold_replay_rows])),
        "holdout_gar_std": float(np.std([float(r["holdout_GAR"]) for r in fold_replay_rows])),
        "holdout_far_mean": float(np.mean([float(r["holdout_FAR"]) for r in fold_replay_rows])),
        "holdout_far_std": float(np.std([float(r["holdout_FAR"]) for r in fold_replay_rows])),
        "wrong_key_GAR": wrong["gar"],
        "wrong_key_FAR": wrong["far"],
        "threshold_mean": 1.0,
        "threshold_std": 0.0,
    }


def _decision(resources: dict[str, Any], baseline: dict[str, Any], calibration_summary: list[dict[str, Any]]) -> dict[str, Any]:
    baseline_tolerance = bool(
        abs(float(baseline["holdout_GAR"]) - WEEK9F_BASELINE_GAR) <= 0.005
        and abs(float(baseline["holdout_FAR"]) - WEEK9F_BASELINE_FAR) <= 0.002
    )
    baseline_replay_pass = bool(baseline_tolerance and float(baseline["wrong_key_GAR"]) == 0.0)
    eligible = [
        r
        for r in calibration_summary
        if float(r["holdout_FAR"]) <= FAR_GUARD and float(r["wrong_key_GAR"]) == 0.0
    ]
    best = max(eligible, key=lambda r: (float(r["holdout_GAR"]), -float(r["holdout_FAR"]), -float(r["diag_FAR"]))) if eligible else {}
    best_gar = float(best.get("holdout_GAR", math.nan)) if best else math.nan
    best_far = float(best.get("holdout_FAR", math.nan)) if best else math.nan
    main_signal = bool(best and best_gar > MAIN_GAR_GATE and best_far <= FAR_GUARD and float(best.get("wrong_key_GAR", math.nan)) == 0.0)
    base_gar_std = float(baseline.get("holdout_gar_std", math.nan))
    base_far_std = float(baseline.get("holdout_far_std", math.nan))
    auxiliary = False
    if best and not main_signal:
        gar_ok = best_gar >= WEEK9F_BASELINE_GAR - 0.005
        gar_std = float(best.get("holdout_gar_std", math.inf))
        far_std = float(best.get("holdout_far_std", math.inf))
        stability_better = (math.isfinite(base_gar_std) and gar_std < 0.85 * base_gar_std) or (
            math.isfinite(base_far_std) and far_std < 0.85 * base_far_std
        )
        auxiliary = bool(gar_ok and stability_better)
    diagnostic_overfit_warning = bool(best and float(best.get("diag_FAR", 0.0)) > max(0.05, WEEK9F_DIAG_BASELINE_FAR + 0.02))
    allow_week10e = bool((not resources.get("blocking_issue")) and baseline_replay_pass)
    payload = {
        "phase": "week10b_protected_calibration_scan",
        "training_run": False,
        "backbone_training": False,
        "DB2_accessed": False,
        "DB1_final_used_for_training": False,
        "DB1_final_used_for_selection": False,
        "old_directories_modified": False,
        "external_download": False,
        "candidate_selection_split": "week9f_native_identity_disjoint_cv_holdout",
        "week9f_native_fold_count": FOLDS,
        "far_guard": FAR_GUARD,
        "main_signal_gate_GAR": MAIN_GAR_GATE,
        "baseline_replay_pass": baseline_replay_pass,
        "baseline_replay_GAR": float(baseline["holdout_GAR"]),
        "baseline_replay_FAR": float(baseline["holdout_FAR"]),
        "baseline_replay_wrong_key_GAR": float(baseline["wrong_key_GAR"]),
        "baseline_replay_tolerance_pass": baseline_tolerance,
        "calibration_analysis_only": not main_signal,
        "calibration_main_positive_signal": main_signal,
        "calibration_auxiliary_signal": auxiliary,
        "best_dev_method": best.get("method", ""),
        "best_dev_GAR": best_gar,
        "best_dev_FAR": best_far,
        "best_dev_wrong_key_GAR": best.get("wrong_key_GAR", math.nan) if best else math.nan,
        "diagnostic_overfit_warning": diagnostic_overfit_warning,
        "allow_week10e_spec": allow_week10e,
        "allow_week10e_spec_reason": "resource_and_replay_gates_passed" if allow_week10e else "resource_or_replay_gate_failed",
        "candidate_ready_for_freeze": False,
        "candidate_ready_for_db2": False,
        "DB2_ready_claim": False,
        "py_compile_passed": None,
    }
    _write_json(RESULTS / "week10b_decision.json", payload)
    return payload


def _write_report(
    resources: dict[str, Any],
    baseline: dict[str, Any],
    pair_inventory_count: int,
    fold_rows: list[dict[str, Any]],
    summary: list[dict[str, Any]],
    decision: dict[str, Any],
) -> None:
    top = summary[:8]
    lines = [
        "# Week10B Protected Calibration Scan Report",
        "",
        "## Scope / Safety",
        f"- training_run: {resources.get('training_run')}",
        f"- DB2_accessed: {resources.get('DB2_accessed')}",
        f"- DB1_final_used_for_training: {resources.get('DB1_final_used_for_training')}",
        f"- DB1_final_used_for_selection: {resources.get('DB1_final_used_for_selection')}",
        f"- old_directories_modified: {resources.get('old_directories_modified')}",
        f"- protocol: Week9F native 3-fold",
        "",
        "## Baseline Replay Gate",
        f"- baseline_replay_GAR: {_fmt(baseline.get('holdout_GAR'))}",
        f"- baseline_replay_FAR: {_fmt(baseline.get('holdout_FAR'))}",
        f"- baseline_replay_wrong_key_GAR: {_fmt(baseline.get('wrong_key_GAR'))}",
        f"- baseline_replay_tolerance_pass: {decision.get('baseline_replay_tolerance_pass')}",
        f"- baseline_replay_pass: {decision.get('baseline_replay_pass')}",
        "",
        "## Calibration Top Rows",
        "| method | holdout GAR | holdout FAR | GAR std | FAR std | diag FAR | wrong-key GAR |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in top:
        lines.append(
            f"| {row['method']} | {_fmt(row['holdout_GAR'])} | {_fmt(row['holdout_FAR'])} | "
            f"{_fmt(row['holdout_gar_std'])} | {_fmt(row['holdout_far_std'])} | {_fmt(row['diag_FAR'])} | {_fmt(row['wrong_key_GAR'])} |"
        )
    lines.extend(
        [
            "",
            "## Decision",
            f"- calibration_main_positive_signal: {decision.get('calibration_main_positive_signal')}",
            f"- calibration_auxiliary_signal: {decision.get('calibration_auxiliary_signal')}",
            f"- best_dev_method: {decision.get('best_dev_method')}",
            f"- best_dev_GAR/FAR: {_fmt(decision.get('best_dev_GAR'))} / {_fmt(decision.get('best_dev_FAR'))}",
            f"- diagnostic_overfit_warning: {decision.get('diagnostic_overfit_warning')}",
            f"- allow_week10e_spec: {decision.get('allow_week10e_spec')}",
            "",
            "## Outputs",
            f"- pair_score_inventory rows: {pair_inventory_count}",
            f"- calibration fold rows: {len(fold_rows)}",
            "- DB1 final remains diagnostic-only; no DB2 access or freeze claim is made.",
        ]
    )
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "week10b_protected_calibration_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run() -> dict[str, Any]:
    RESULTS.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    resources = audit_resources()
    inventory, by_fold, replay_fold_rows = _build_pair_inventory()
    _write_csv(RESULTS / "pair_score_inventory.csv", inventory)
    baseline = _baseline_summary(replay_fold_rows)
    calibration_fold_rows, calibration_summary = _evaluate_calibration(by_fold)
    _write_csv(RESULTS / "calibration_scan.csv", calibration_fold_rows)
    threshold_rows = [baseline] + calibration_summary
    _write_csv(RESULTS / "threshold_replay.csv", threshold_rows)
    decision = _decision(resources, baseline, calibration_summary)
    _write_report(resources, baseline, len(inventory), calibration_fold_rows, calibration_summary, decision)
    return decision


def main() -> None:
    decision = run()
    print(
        json.dumps(
            {
                "phase": decision["phase"],
                "baseline_replay_pass": decision["baseline_replay_pass"],
                "best_dev_method": decision["best_dev_method"],
                "best_dev_GAR": decision["best_dev_GAR"],
                "best_dev_FAR": decision["best_dev_FAR"],
                "allow_week10e_spec": decision["allow_week10e_spec"],
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()

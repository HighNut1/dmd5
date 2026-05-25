"""Week10A reliability-mask audit.

This phase is intentionally no-training. It replays Week9F C0 and Week9I
exported embeddings, then tests whether train-split reliability masks improve
identity-disjoint CV holdout secure-template recovery. DB1 final is reported as
diagnostic-only; DB2 is forbidden.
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
SELECTED_DIMS = BIO_ROOT / "newtry/KOST-CTM-Week4A-UpstreamRescueAudit-v1/results/selected_dim_sets/top768_calibration_reliability.json"

INPUT_DIM = 1024
BIT_DIM = 768
WEEK9F_FOLDS = 3
WEEK9I_FOLDS = 5
BIT_SEED = 20260523
SPLIT_SEED = 20260527
KEY_SEED = 20260524
WRONG_KEY_SEED = 20260525
SECURITY_BITS = (32,)
DECODERS = ("erasure_weighted",)
BIT_SOURCES = ("WALSH_BINARY768",)
WEEK9I_MODELS = ("I2_STABLEDG_SMALLCNN",)
POLICIES = ("all_768", "stable_topk", "balanced_stable_topk", "domain_stable_topk", "diverse_stable_topk")
K_VALUES = (256, 384, 512, 768)
WEEK9F_BASELINE_GAR = 0.20328776041666666
WEEK9F_BASELINE_FAR = 0.022435897435897436
FAR_GUARD = 0.023
MAIN_GAR_GATE = 0.23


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
        raise RuntimeError(f"refusing to write outside Week10A root: {path}") from exc


def _rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(BIO_ROOT.resolve()))
    except ValueError:
        return str(path)


def _resolve_dir(text: str) -> Path:
    path = Path(text)
    if path.is_absolute():
        resolved = path
    elif path.exists():
        resolved = path.resolve()
    else:
        resolved = (BIO_ROOT / text).resolve()
    _assert_no_db2(resolved)
    return resolved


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
            writer.writerow({key: _csv_cell(row.get(key, "")) for key in fieldnames})


def _read_json(path: Path) -> dict[str, Any]:
    _assert_no_db2(path)
    return json.loads(path.read_text(encoding="utf-8", errors="ignore"))


def _read_csv(path: Path) -> list[dict[str, str]]:
    _assert_no_db2(path)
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
    for i in range(len(fingers)):
        for j in range(i + 1, len(fingers)):
            left.append(i)
            right.append(j)
            labels.append(int(fingers[i] == fingers[j]))
    return {
        "left": np.asarray(left, dtype=np.int32),
        "right": np.asarray(right, dtype=np.int32),
        "labels": np.asarray(labels, dtype=np.int8),
        "split": split,
    }


def _final_pairs(paths: np.ndarray) -> dict[str, np.ndarray]:
    index = {_normalize_path(str(p)): i for i, p in enumerate(paths)}
    left: list[int] = []
    right: list[int] = []
    labels: list[int] = []
    pair_ids: list[str] = []
    for row in _read_csv(WEEK2 / "pair_tables/pairs_final_test.csv"):
        li = index.get(_normalize_path(row["left_path"]))
        ri = index.get(_normalize_path(row["right_path"]))
        if li is None or ri is None:
            continue
        pair_ids.append(row.get("pair_id", f"{li}_{ri}"))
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
    genuine = labels.astype(np.int8) == 1
    impostor = ~genuine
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


def _pair_flip_for_label(bits: np.ndarray, pairs: dict[str, np.ndarray], label: int, default: float = 0.0) -> np.ndarray:
    mask = pairs["labels"] == int(label)
    if not mask.any():
        return np.full((bits.shape[1],), float(default), dtype=np.float64)
    return np.logical_xor(bits[pairs["left"][mask]], bits[pairs["right"][mask]]).mean(axis=0).astype(np.float64)


def _standardize(z: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return (z.astype(np.float32) - mean) / std


def _bits_from_head(z: np.ndarray, mean: np.ndarray, std: np.ndarray, weight: np.ndarray, bias: np.ndarray) -> np.ndarray:
    return (_standardize(z, mean, std) @ weight + bias[None, :] >= 0.0).astype(np.bool_)


def _selected_dims() -> list[int]:
    dims = [int(x) for x in _read_json(SELECTED_DIMS).get("dims", [])]
    if len(dims) < BIT_DIM:
        raise RuntimeError(f"selected dims too short: {SELECTED_DIMS}")
    return dims[:BIT_DIM]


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
    chunks = [[] for _ in range(WEEK9F_FOLDS)]
    for idx, finger in enumerate(_finger_order(fingers, source)):
        chunks[idx % WEEK9F_FOLDS].append(finger)
    if any(not chunk for chunk in chunks):
        raise RuntimeError(f"empty Week9F fold for {source}: {chunks}")
    return chunks


def _subset(item: dict[str, Any], keep: set[str], split_name: str) -> dict[str, Any]:
    mask = np.asarray([str(x) in keep for x in item["fingers"]], dtype=bool)
    return {"z": item["z"][mask], "paths": item["paths"][mask], "fingers": item["fingers"][mask], "split": split_name}


def _make_week9f_fold(week9f_dir: Path, fold: int) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, np.ndarray]], dict[str, np.ndarray]]:
    current = _load_npz(WEEK7A / "embeddings/G0_replay_current_inner_val.npz")
    db1 = _load_npz(WEEK7A / "embeddings/G0_replay_db1_inner_val.npz")
    final = _load_npz(WEEK7A / "embeddings/G0_replay_db1_final_diagnostic.npz")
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
        "db1_final_diagnostic": _final_pairs(final["paths"]),
    }
    ckpt = np.load(week9f_dir / f"checkpoints/fold{fold}_C0_SIMHASH_REPLAY.npz", allow_pickle=True)
    head = {
        "weight": np.asarray(ckpt["weight"], dtype=np.float32),
        "bias": np.asarray(ckpt["bias"], dtype=np.float32),
        "mean": np.asarray(ckpt["standardize_mean"], dtype=np.float32),
        "std": np.asarray(ckpt["standardize_std"], dtype=np.float32),
    }
    return data, pairs, head


def _load_week9i_embeddings(week9i_dir: Path, fold: int, model_id: str) -> dict[str, dict[str, Any]]:
    data: dict[str, dict[str, Any]] = {}
    for split in ("current_train", "db1_train", "current_holdout", "db1_holdout", "db1_final_diagnostic"):
        data[split] = _load_npz(week9i_dir / "embeddings" / f"fold{fold}_{model_id}_{split}.npz")
    return data


def _pairs_for_data(data: dict[str, dict[str, Any]]) -> dict[str, dict[str, np.ndarray]]:
    return {
        "current_train": _dynamic_pairs(data["current_train"]["fingers"], "current_train"),
        "db1_train": _dynamic_pairs(data["db1_train"]["fingers"], "db1_train"),
        "current_holdout": _dynamic_pairs(data["current_holdout"]["fingers"], "current_holdout"),
        "db1_holdout": _dynamic_pairs(data["db1_holdout"]["fingers"], "db1_holdout"),
        "db1_final_diagnostic": _final_pairs(data["db1_final_diagnostic"]["paths"]),
    }


def _weighted_pair_array(a: np.ndarray, pairs_a: dict[str, np.ndarray], b: np.ndarray, pairs_b: dict[str, np.ndarray], label: int) -> np.ndarray:
    mask_a = pairs_a["labels"] == label
    mask_b = pairs_b["labels"] == label
    n_a = int(mask_a.sum())
    n_b = int(mask_b.sum())
    if n_a + n_b == 0:
        return np.zeros((a.shape[0],), dtype=np.float64)
    return (a * n_a + b * n_b) / max(n_a + n_b, 1)


def _bit_stats(bits: dict[str, np.ndarray], pairs: dict[str, dict[str, np.ndarray]]) -> dict[str, np.ndarray | float]:
    g_ct = _pair_flip_for_label(bits["current_train"], pairs["current_train"], 1)
    g_dt = _pair_flip_for_label(bits["db1_train"], pairs["db1_train"], 1)
    i_ct = np.full((BIT_DIM,), 0.5, dtype=np.float64)
    i_dt = np.full((BIT_DIM,), 0.5, dtype=np.float64)
    g_ch, i_ch = _pair_flip_rates(bits["current_holdout"], pairs["current_holdout"])
    g_dh, i_dh = _pair_flip_rates(bits["db1_holdout"], pairs["db1_holdout"])
    g_diag, i_diag = _pair_flip_rates(bits["db1_final_diagnostic"], pairs["db1_final_diagnostic"])
    train_g = _weighted_pair_array(g_ct, pairs["current_train"], g_dt, pairs["db1_train"], 1)
    train_i = _weighted_pair_array(i_ct, pairs["current_train"], i_dt, pairs["db1_train"], 0)
    hold_g = _weighted_pair_array(g_ch, pairs["current_holdout"], g_dh, pairs["db1_holdout"], 1)
    hold_i = _weighted_pair_array(i_ch, pairs["current_holdout"], i_dh, pairs["db1_holdout"], 0)
    train_bits = np.concatenate([bits["current_train"], bits["db1_train"]], axis=0)
    balance = np.abs(train_bits.mean(axis=0) - 0.5)
    domain = np.abs(bits["current_train"].mean(axis=0) - bits["db1_train"].mean(axis=0))
    corr_penalty = _corr_penalty(train_bits)
    return {
        "train_g": train_g,
        "train_i": train_i,
        "hold_g": hold_g,
        "hold_i": hold_i,
        "diag_g": g_diag,
        "diag_i": i_diag,
        "balance": balance.astype(np.float64),
        "domain": domain.astype(np.float64),
        "corr_penalty": corr_penalty,
        "train_genuine_flip": float(train_g.mean()),
        "train_impostor_flip": float(train_i.mean()),
        "holdout_genuine_flip": float(hold_g.mean()),
        "holdout_impostor_flip": float(hold_i.mean()),
        "diag_genuine_flip": float(g_diag.mean()),
        "diag_impostor_flip": float(i_diag.mean()),
        "train_balance_error": float(balance.mean()),
        "train_domain_drift": float(domain.mean()),
        "mean_corr_penalty": float(corr_penalty.mean()),
    }


def _corr_penalty(bits: np.ndarray) -> np.ndarray:
    x = bits.astype(np.float32) * 2.0 - 1.0
    rng = np.random.default_rng(20260524)
    if x.shape[0] > 512:
        x = x[rng.choice(x.shape[0], size=512, replace=False)]
    x = x - x.mean(axis=0, keepdims=True)
    denom = np.linalg.norm(x, axis=0, keepdims=True)
    normalized = x / (denom + 1e-6)
    anchors = rng.choice(normalized.shape[1], size=min(64, normalized.shape[1]), replace=False)
    corr = normalized.T @ normalized[:, anchors]
    return np.nanmean(np.abs(corr), axis=1).astype(np.float64)


def _policy_order(policy: str, stats: dict[str, np.ndarray | float]) -> np.ndarray:
    train_g = np.asarray(stats["train_g"], dtype=np.float64)
    train_i = np.asarray(stats["train_i"], dtype=np.float64)
    balance = np.asarray(stats["balance"], dtype=np.float64)
    domain = np.asarray(stats["domain"], dtype=np.float64)
    corr = np.asarray(stats["corr_penalty"], dtype=np.float64)
    if policy == "all_768":
        return np.arange(BIT_DIM, dtype=np.int32)
    if policy == "stable_topk":
        score = train_g
    elif policy == "balanced_stable_topk":
        score = train_g + 0.55 * balance
    elif policy == "domain_stable_topk":
        score = train_g + 0.45 * balance + 0.75 * domain
    elif policy == "diverse_stable_topk":
        score = train_g + 0.45 * balance + 0.35 * domain + 0.70 * corr - 0.10 * np.abs(train_i - 0.5)
    else:
        raise ValueError(f"unknown policy: {policy}")
    return np.argsort(score).astype(np.int32)


def _key_positions(helper_bits: int, key_seed: int) -> np.ndarray:
    rng = np.random.default_rng(key_seed)
    return rng.permutation(BIT_DIM)[:helper_bits].astype(np.int32)


def _mask_for_positions(length: int, key_seed: int, positions: np.ndarray) -> np.ndarray:
    material = ",".join(str(int(x)) for x in positions[: min(len(positions), 32)])
    offset = int(hashlib.sha256(f"{key_seed}|{length}|{material}".encode("utf-8")).hexdigest()[:8], 16)
    rng = np.random.default_rng(key_seed + offset)
    return rng.integers(0, 2, size=length, dtype=np.uint8).astype(np.bool_)


def _transform(bits: np.ndarray, positions: np.ndarray, key_seed: int) -> np.ndarray:
    mask = _mask_for_positions(len(positions), key_seed, positions)
    return np.logical_xor(bits[:, positions], mask[None, :])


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


def _evaluate_config(
    source_id: str,
    model_id: str,
    bit_source: str,
    fold: int,
    bits: dict[str, np.ndarray],
    pairs: dict[str, dict[str, np.ndarray]],
    stats: dict[str, np.ndarray | float],
    policy: str,
    k: int,
    security_bits: int,
    decoder: str,
) -> dict[str, Any] | None:
    helper_bits = security_bits * (int(k) // security_bits)
    if helper_bits < security_bits:
        return None
    rep_count = helper_bits // security_bits
    if policy == "all_768":
        positions = _key_positions(helper_bits, KEY_SEED)
        wrong_positions = _key_positions(helper_bits, WRONG_KEY_SEED)
    else:
        positions = _policy_order(policy, stats)[:helper_bits]
        wrong_positions = positions
    eval_splits = ("current_holdout", "db1_holdout")
    transformed = {split: _transform(bits[split], positions, KEY_SEED) for split in eval_splits}
    db1_wrong = _transform(bits["db1_holdout"], wrong_positions, WRONG_KEY_SEED)
    reliability = np.clip(1.0 - np.asarray(stats["train_g"], dtype=np.float64), 0.01, 1.0).astype(np.float32)
    weights = reliability[positions].astype(np.float32)
    split_metrics: dict[str, dict[str, Any]] = {}
    ratios: dict[str, float] = {}
    for split in eval_splits:
        accept, ratio = _decode_accept(transformed[split], transformed[split], pairs[split], security_bits, rep_count, weights, decoder)
        split_metrics[split] = _metric_from_accept(pairs[split]["labels"], accept)
        ratios[split] = float(ratio.mean()) if ratio.size else 0.0
    wrong_accept, wrong_ratio = _decode_accept(transformed["db1_holdout"], db1_wrong, pairs["db1_holdout"], security_bits, rep_count, weights, decoder)
    wrong = _metric_from_accept(pairs["db1_holdout"]["labels"], wrong_accept)
    holdout = _combine_metrics([split_metrics["current_holdout"], split_metrics["db1_holdout"]])
    pos = np.asarray(positions, dtype=np.int32)
    return {
        "source_id": source_id,
        "model_id": model_id,
        "bit_source": bit_source,
        "fold": fold,
        "policy": policy,
        "subset_k": int(k),
        "security_bits": int(security_bits),
        "rep_count": int(rep_count),
        "helper_bits": int(helper_bits),
        "decoder": decoder,
        "train_GAR": math.nan,
        "train_FAR": math.nan,
        "holdout_GAR": holdout["gar"],
        "holdout_FAR": holdout["far"],
        "holdout_balanced": holdout["balanced"],
        "holdout_genuine_pairs": holdout["genuine_pairs"],
        "holdout_impostor_pairs": holdout["impostor_pairs"],
        "holdout_accepted_genuine": holdout["accepted_genuine"],
        "holdout_accepted_impostor": holdout["accepted_impostor"],
        "diag_GAR": math.nan,
        "diag_FAR": math.nan,
        "diag_balanced": math.nan,
        "diag_genuine_pairs": 0,
        "diag_impostor_pairs": 0,
        "diag_accepted_genuine": 0,
        "diag_accepted_impostor": 0,
        "wrong_key_GAR": wrong["gar"],
        "wrong_key_FAR": wrong["far"],
        "wrong_key_genuine_pairs": wrong["genuine_pairs"],
        "wrong_key_impostor_pairs": wrong["impostor_pairs"],
        "wrong_key_accepted_genuine": wrong["accepted_genuine"],
        "wrong_key_accepted_impostor": wrong["accepted_impostor"],
        "train_genuine_flip": float(np.asarray(stats["train_g"], dtype=np.float64)[pos].mean()),
        "holdout_genuine_flip": float(np.asarray(stats["hold_g"], dtype=np.float64)[pos].mean()),
        "holdout_impostor_flip": float(np.asarray(stats["hold_i"], dtype=np.float64)[pos].mean()),
        "diag_genuine_flip": float(np.asarray(stats["diag_g"], dtype=np.float64)[pos].mean()),
        "train_balance_error": float(np.asarray(stats["balance"], dtype=np.float64)[pos].mean()),
        "train_domain_drift": float(np.asarray(stats["domain"], dtype=np.float64)[pos].mean()),
        "mean_corr_penalty": float(np.asarray(stats["corr_penalty"], dtype=np.float64)[pos].mean()),
        "mean_block_ratio_holdout": float((ratios["current_holdout"] + ratios["db1_holdout"]) / 2.0),
        "mean_block_ratio_diag": math.nan,
        "mean_block_ratio_wrong_key": float(wrong_ratio.mean()) if wrong_ratio.size else 0.0,
        "diagnostic_only": True,
        "DB1_final_used_for_selection": False,
        "DB2_accessed": False,
    }


def _summarize(fold_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    keys = ("source_id", "model_id", "bit_source", "policy", "subset_k", "security_bits", "decoder")
    for row in fold_rows:
        groups[tuple(row[k] for k in keys)].append(row)
    summary: list[dict[str, Any]] = []
    for key, rows in groups.items():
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
        diag_gar = da_g / dg if dg else math.nan
        diag_far = da_i / di if di else math.nan
        wrong_gar = wa_g / max(wg, 1)
        wrong_far = wa_i / max(wi, 1)
        row = dict(zip(keys, key, strict=True))
        row.update(
            {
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
                "diag_balanced": (diag_far + 1.0 - diag_gar) / 2.0 if math.isfinite(diag_gar) and math.isfinite(diag_far) else math.nan,
                "wrong_key_GAR": wrong_gar,
                "wrong_key_FAR": wrong_far,
                "holdout_genuine_flip": float(np.mean([float(r["holdout_genuine_flip"]) for r in rows])),
                "train_genuine_flip": float(np.mean([float(r["train_genuine_flip"]) for r in rows])),
                "diag_genuine_flip": float(np.mean([float(r["diag_genuine_flip"]) for r in rows])),
                "holdout_impostor_flip": float(np.mean([float(r["holdout_impostor_flip"]) for r in rows])),
                "train_balance_error": float(np.mean([float(r["train_balance_error"]) for r in rows])),
                "train_domain_drift": float(np.mean([float(r["train_domain_drift"]) for r in rows])),
                "mean_corr_penalty": float(np.mean([float(r["mean_corr_penalty"]) for r in rows])),
                "all_folds_wrong_key_zero": wa_g == 0,
                "DB1_final_used_for_selection": False,
                "DB2_accessed": False,
            }
        )
        summary.append(row)
    baseline_map: dict[tuple[Any, ...], dict[str, Any]] = {}
    for row in summary:
        if row["policy"] == "all_768" and int(row["subset_k"]) == 768:
            baseline_map[(row["source_id"], row["model_id"], row["bit_source"], row["security_bits"], row["decoder"])] = row
    for row in summary:
        base = baseline_map.get((row["source_id"], row["model_id"], row["bit_source"], row["security_bits"], row["decoder"]))
        if base:
            base_flip = float(base["holdout_genuine_flip"])
            row["family_baseline_holdout_genuine_flip"] = base_flip
            row["family_baseline_holdout_FAR"] = float(base["holdout_FAR"])
            row["flip_relative_reduction_vs_family_baseline"] = (base_flip - float(row["holdout_genuine_flip"])) / max(base_flip, 1e-12)
            row["far_not_increased_vs_family_baseline"] = float(row["holdout_FAR"]) <= float(base["holdout_FAR"]) + 1e-12
        else:
            row["family_baseline_holdout_genuine_flip"] = math.nan
            row["family_baseline_holdout_FAR"] = math.nan
            row["flip_relative_reduction_vs_family_baseline"] = math.nan
            row["far_not_increased_vs_family_baseline"] = False
    summary.sort(key=lambda r: (float(r["holdout_GAR"]), -float(r["holdout_FAR"])), reverse=True)
    return summary


def _resource_audit(week9f_dir: Path, week9i_dir: Path, week9h_dir: Path, no_network: bool, no_db2: bool) -> dict[str, Any]:
    files = [
        week9f_dir / "results/week9f_decision.json",
        week9f_dir / "results/cv_eval_summary.csv",
        week9f_dir / "results/fold_bit_stability_audit.csv",
        week9i_dir / "results/week9i_decision.json",
        week9i_dir / "results/cv_eval_summary.csv",
        week9i_dir / "results/embedding_export_summary.csv",
        week9h_dir / "results/week9h_decision.json",
        week9h_dir / "results/expanded_split_manifest.csv",
        WEEK7A / "embeddings/G0_replay_current_inner_val.npz",
        WEEK7A / "embeddings/G0_replay_db1_inner_val.npz",
        WEEK7A / "embeddings/G0_replay_db1_final_diagnostic.npz",
        SELECTED_DIMS,
        WEEK2 / "pair_tables/pairs_final_test.csv",
    ]
    payload = {
        "phase": "week10a_reliability_mask_audit",
        "timestamp_utc": _now(),
        "training_run": False,
        "backbone_training": False,
        "network_access": False,
        "network_forbidden": bool(no_network),
        "DB2_accessed": False,
        "DB2_forbidden": bool(no_db2),
        "DB1_final_used_for_training": False,
        "DB1_final_used_for_selection": False,
        "DB1_final_role": "diagnostic_only",
        "old_directories_modified": False,
        "external_download": False,
        "deploy_ready_claim": False,
        "fresh_validation_claim": False,
        "week9f_baseline_GAR": WEEK9F_BASELINE_GAR,
        "week9f_baseline_FAR": WEEK9F_BASELINE_FAR,
        "far_guard": FAR_GUARD,
        "main_signal_gate": f"holdout_GAR > {MAIN_GAR_GATE} at FAR <= {FAR_GUARD}",
        "evaluation_scope": "primary secure-template operating point only: 32-bit erasure_weighted; Week9F C0 replay plus Week9I I2/WALSH best failed representation; K in 256,384,512,768; DB1 final secure-template replay is deferred because Week10A cannot select on diagnostic",
        "files": [{"path": _rel(p), "found": p.exists(), "sha256": _sha256(p), "read_only": True} for p in files],
    }
    payload["blocking_issue"] = any(not f["found"] for f in payload["files"])
    _write_json(RESULTS / "resource_audit.json", payload)
    return payload


def _run_week9f(week9f_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    fold_rows: list[dict[str, Any]] = []
    audit_rows: list[dict[str, Any]] = []
    for fold in range(WEEK9F_FOLDS):
        data, pairs, head = _make_week9f_fold(week9f_dir, fold)
        bits = {split: _bits_from_head(item["z"], head["mean"], head["std"], head["weight"], head["bias"]) for split, item in data.items()}
        stats = _bit_stats(bits, pairs)
        for policy in POLICIES:
            k_values = (768,) if policy == "all_768" else K_VALUES
            for k in k_values:
                order = _key_positions(BIT_DIM, KEY_SEED) if policy == "all_768" else _policy_order(policy, stats)
                pos = order[:k]
                audit_rows.append(
                    {
                        "source_id": "Week9F",
                        "model_id": "C0_SIMHASH_REPLAY",
                        "bit_source": "SIMHASH_RP768",
                        "fold": fold,
                        "policy": policy,
                        "subset_k": k,
                        "train_genuine_flip": float(np.asarray(stats["train_g"], dtype=np.float64)[pos].mean()),
                        "holdout_genuine_flip": float(np.asarray(stats["hold_g"], dtype=np.float64)[pos].mean()),
                        "holdout_impostor_flip": float(np.asarray(stats["hold_i"], dtype=np.float64)[pos].mean()),
                        "train_balance_error": float(np.asarray(stats["balance"], dtype=np.float64)[pos].mean()),
                        "train_domain_drift": float(np.asarray(stats["domain"], dtype=np.float64)[pos].mean()),
                        "mean_corr_penalty": float(np.asarray(stats["corr_penalty"], dtype=np.float64)[pos].mean()),
                    }
                )
                for security_bits in SECURITY_BITS:
                    for decoder in DECODERS:
                        row = _evaluate_config("Week9F", "C0_SIMHASH_REPLAY", "SIMHASH_RP768", fold, bits, pairs, stats, policy, k, security_bits, decoder)
                        if row is not None:
                            fold_rows.append(row)
    return fold_rows, audit_rows


def _run_week9i(week9i_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    fold_rows: list[dict[str, Any]] = []
    audit_rows: list[dict[str, Any]] = []
    dims = _selected_dims()
    model_ids = WEEK9I_MODELS
    for fold in range(WEEK9I_FOLDS):
        for model_id in model_ids:
            data = _load_week9i_embeddings(week9i_dir, fold, model_id)
            pairs = _pairs_for_data(data)
            z_fit = np.concatenate([data["current_train"]["z"], data["db1_train"]["z"]], axis=0)
            mean = z_fit.mean(axis=0, keepdims=True).astype(np.float32)
            std = (z_fit.std(axis=0, keepdims=True) + 1e-6).astype(np.float32)
            for bit_source in BIT_SOURCES:
                bits = {split: _bits_from_source(item["z"], mean, std, bit_source, dims) for split, item in data.items()}
                stats = _bit_stats(bits, pairs)
                for policy in POLICIES:
                    k_values = (768,) if policy == "all_768" else K_VALUES
                    for k in k_values:
                        order = _key_positions(BIT_DIM, KEY_SEED) if policy == "all_768" else _policy_order(policy, stats)
                        pos = order[:k]
                        audit_rows.append(
                            {
                                "source_id": "Week9I",
                                "model_id": model_id,
                                "bit_source": bit_source,
                                "fold": fold,
                                "policy": policy,
                                "subset_k": k,
                                "train_genuine_flip": float(np.asarray(stats["train_g"], dtype=np.float64)[pos].mean()),
                                "holdout_genuine_flip": float(np.asarray(stats["hold_g"], dtype=np.float64)[pos].mean()),
                                "holdout_impostor_flip": float(np.asarray(stats["hold_i"], dtype=np.float64)[pos].mean()),
                                "train_balance_error": float(np.asarray(stats["balance"], dtype=np.float64)[pos].mean()),
                                "train_domain_drift": float(np.asarray(stats["domain"], dtype=np.float64)[pos].mean()),
                                "mean_corr_penalty": float(np.asarray(stats["corr_penalty"], dtype=np.float64)[pos].mean()),
                            }
                        )
                        for security_bits in SECURITY_BITS:
                            for decoder in DECODERS:
                                row = _evaluate_config("Week9I", model_id, bit_source, fold, bits, pairs, stats, policy, k, security_bits, decoder)
                                if row is not None:
                                    fold_rows.append(row)
    return fold_rows, audit_rows


def _decision(summary: list[dict[str, Any]], py_compile_passed: bool | None = None) -> dict[str, Any]:
    eligible = [r for r in summary if int(r["security_bits"]) >= 32 and float(r["wrong_key_GAR"]) == 0.0]
    constrained = [r for r in eligible if float(r["holdout_FAR"]) <= FAR_GUARD]
    best_guard = max(constrained, key=lambda r: (float(r["holdout_GAR"]), -float(r["holdout_FAR"]), float(r["flip_relative_reduction_vs_family_baseline"]))) if constrained else {}
    best_overall = max(eligible, key=lambda r: (float(r["holdout_GAR"]), -float(r["holdout_FAR"]))) if eligible else {}
    main_signal = bool(best_guard and float(best_guard["holdout_GAR"]) > MAIN_GAR_GATE)
    aux_candidates = [
        r
        for r in summary
        if bool(r.get("far_not_increased_vs_family_baseline"))
        and math.isfinite(_finite_float(r.get("flip_relative_reduction_vs_family_baseline")))
        and float(r["flip_relative_reduction_vs_family_baseline"]) >= 0.10
        and float(r["holdout_GAR"]) <= MAIN_GAR_GATE
    ]
    best_aux = max(aux_candidates, key=lambda r: (float(r["flip_relative_reduction_vs_family_baseline"]), float(r["holdout_GAR"]))) if aux_candidates else {}
    payload = {
        "phase": "week10a_reliability_mask_audit",
        "training_run": False,
        "backbone_training": False,
        "DB2_accessed": False,
        "DB1_final_used_for_training": False,
        "DB1_final_used_for_selection": False,
        "candidate_selection_split": "identity_disjoint_cv_holdout",
        "candidate_selection_uses_dev_only": True,
        "old_directories_modified": False,
        "external_download": False,
        "deploy_ready_claim": False,
        "fresh_validation_claim": False,
        "evaluation_scope": "32-bit erasure_weighted only; Week9I model scope limited to I2_STABLEDG_SMALLCNN and WALSH_BINARY768 because Week9I decision selected that as the best FAR-guarded failed representation; DB1 final secure-template replay is not used for Week10A selection",
        "week9f_baseline_GAR": WEEK9F_BASELINE_GAR,
        "week9f_baseline_FAR": WEEK9F_BASELINE_FAR,
        "far_guard": FAR_GUARD,
        "main_signal_gate_GAR": MAIN_GAR_GATE,
        "best_guard_source": best_guard.get("source_id", ""),
        "best_guard_model": best_guard.get("model_id", ""),
        "best_guard_bit_source": best_guard.get("bit_source", ""),
        "best_guard_policy": best_guard.get("policy", ""),
        "best_guard_subset_k": best_guard.get("subset_k", ""),
        "best_guard_decoder": best_guard.get("decoder", ""),
        "best_guard_security_bits": best_guard.get("security_bits", ""),
        "best_guard_holdout_GAR": best_guard.get("holdout_GAR", math.nan),
        "best_guard_holdout_FAR": best_guard.get("holdout_FAR", math.nan),
        "best_guard_holdout_genuine_flip": best_guard.get("holdout_genuine_flip", math.nan),
        "best_guard_flip_reduction_vs_family_baseline": best_guard.get("flip_relative_reduction_vs_family_baseline", math.nan),
        "best_guard_diag_GAR_diagnostic_only": best_guard.get("diag_GAR", math.nan),
        "best_guard_diag_FAR_diagnostic_only": best_guard.get("diag_FAR", math.nan),
        "best_guard_wrong_key_GAR": best_guard.get("wrong_key_GAR", math.nan),
        "best_overall_source": best_overall.get("source_id", ""),
        "best_overall_model": best_overall.get("model_id", ""),
        "best_overall_policy": best_overall.get("policy", ""),
        "best_overall_holdout_GAR": best_overall.get("holdout_GAR", math.nan),
        "best_overall_holdout_FAR": best_overall.get("holdout_FAR", math.nan),
        "reliability_mask_main_positive_signal": main_signal,
        "reliability_mask_auxiliary_signal": bool(best_aux),
        "best_aux_source": best_aux.get("source_id", ""),
        "best_aux_model": best_aux.get("model_id", ""),
        "best_aux_policy": best_aux.get("policy", ""),
        "best_aux_subset_k": best_aux.get("subset_k", ""),
        "best_aux_decoder": best_aux.get("decoder", ""),
        "best_aux_security_bits": best_aux.get("security_bits", ""),
        "best_aux_holdout_GAR": best_aux.get("holdout_GAR", math.nan),
        "best_aux_holdout_FAR": best_aux.get("holdout_FAR", math.nan),
        "best_aux_flip_reduction_vs_family_baseline": best_aux.get("flip_relative_reduction_vs_family_baseline", math.nan),
        "can_independently_trigger_week11": main_signal,
        "auxiliary_signal_requires_week10c_or_week10d": bool(best_aux) and not main_signal,
        "candidate_ready_for_freeze": False,
        "candidate_ready_for_db2": False,
        "recommended_next_step": "feed_main_mask_signal_to_week10_decision_gate" if main_signal else ("treat_reliability_mask_as_auxiliary_only" if best_aux else "do_not_use_reliability_mask_as_main_lever"),
        "py_compile_passed": py_compile_passed,
    }
    _write_json(RESULTS / "week10a_decision.json", payload)
    return payload


def _write_report(resources: dict[str, Any], summary: list[dict[str, Any]], decision: dict[str, Any]) -> None:
    top_guard = [r for r in summary if float(r["holdout_FAR"]) <= FAR_GUARD and float(r["wrong_key_GAR"]) == 0.0][:14]
    top_overall = summary[:10]
    lines = [
        "# Week10A Reliability Mask Audit Report",
        "",
        "## Scope / Safety",
        f"- training_run: {resources.get('training_run')}",
        f"- DB2_accessed: {resources.get('DB2_accessed')}",
        f"- DB1_final_used_for_training: {resources.get('DB1_final_used_for_training')}",
        f"- DB1_final_used_for_selection: {resources.get('DB1_final_used_for_selection')}",
        f"- old_directories_modified: {resources.get('old_directories_modified')}",
        f"- external_download: {resources.get('external_download')}",
        f"- deploy_ready_claim: {resources.get('deploy_ready_claim')}",
        f"- fresh_validation_claim: {resources.get('fresh_validation_claim')}",
        "",
        "## Baseline And Gates",
        f"- Week9F baseline GAR/FAR: {_fmt(WEEK9F_BASELINE_GAR)} / {_fmt(WEEK9F_BASELINE_FAR)}",
        f"- main positive signal: CV holdout GAR > {MAIN_GAR_GATE:.2f} at FAR <= {FAR_GUARD:.3f}",
        "- auxiliary signal: holdout genuine flip reduction >= 10% without increasing family FAR; not sufficient alone for Week11",
        "",
        "## Best FAR-Guarded Rows",
        "| source | model | bit_source | policy | k | sec | decoder | holdout_GAR | holdout_FAR | flip_red | diag_GAR | diag_FAR | wrong_key |",
        "| --- | --- | --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in top_guard:
        lines.append(
            "| {source_id} | {model_id} | {bit_source} | {policy} | {subset_k} | {security_bits} | {decoder} | {gar} | {far} | {flip} | {dgar} | {dfar} | {wrong} |".format(
                **row,
                gar=_fmt(row["holdout_GAR"]),
                far=_fmt(row["holdout_FAR"]),
                flip=_fmt(row["flip_relative_reduction_vs_family_baseline"]),
                dgar=_fmt(row["diag_GAR"]),
                dfar=_fmt(row["diag_FAR"]),
                wrong=_fmt(row["wrong_key_GAR"]),
            )
        )
    lines.extend(
        [
            "",
            "## Highest GAR Rows",
            "| source | model | bit_source | policy | k | sec | decoder | holdout_GAR | holdout_FAR | diagnostic_only |",
            "| --- | --- | --- | --- | ---: | ---: | --- | ---: | ---: | --- |",
        ]
    )
    for row in top_overall:
        diagnostic = "yes" if float(row["holdout_FAR"]) > FAR_GUARD else "no"
        lines.append(
            f"| {row['source_id']} | {row['model_id']} | {row['bit_source']} | {row['policy']} | {row['subset_k']} | {row['security_bits']} | {row['decoder']} | {_fmt(row['holdout_GAR'])} | {_fmt(row['holdout_FAR'])} | {diagnostic} |"
        )
    lines.extend(
        [
            "",
            "## Decision",
            f"- reliability_mask_main_positive_signal: {decision.get('reliability_mask_main_positive_signal')}",
            f"- reliability_mask_auxiliary_signal: {decision.get('reliability_mask_auxiliary_signal')}",
            f"- can_independently_trigger_week11: {decision.get('can_independently_trigger_week11')}",
            f"- auxiliary_signal_requires_week10c_or_week10d: {decision.get('auxiliary_signal_requires_week10c_or_week10d')}",
            f"- best_guard: {decision.get('best_guard_source')} / {decision.get('best_guard_model')} / {decision.get('best_guard_policy')} / k={decision.get('best_guard_subset_k')} / {decision.get('best_guard_decoder')} / sec={decision.get('best_guard_security_bits')}",
            f"- best_guard_GAR/FAR: {_fmt(decision.get('best_guard_holdout_GAR'))} / {_fmt(decision.get('best_guard_holdout_FAR'))}",
            f"- recommended_next_step: {decision.get('recommended_next_step')}",
            "",
            "## Verification",
            f"- py_compile_passed: {decision.get('py_compile_passed')}",
        ]
    )
    REPORTS.mkdir(parents=True, exist_ok=True)
    report_path = REPORTS / "week10a_reliability_mask_audit_report.md"
    _assert_write_scope(report_path)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(week9f_dir: str, week9i_dir: str, week9h_dir: str, no_network: bool, no_db2: bool) -> dict[str, Any]:
    week9f = _resolve_dir(week9f_dir)
    week9i = _resolve_dir(week9i_dir)
    week9h = _resolve_dir(week9h_dir)
    if no_db2:
        for path in (week9f, week9i, week9h):
            _assert_no_db2(path)
    resources = _resource_audit(week9f, week9i, week9h, no_network, no_db2)
    if resources.get("blocking_issue"):
        decision = _decision([], py_compile_passed=None)
        _write_report(resources, [], decision)
        return decision
    week9f_rows, week9f_audit = _run_week9f(week9f)
    week9i_rows, week9i_audit = _run_week9i(week9i)
    fold_rows = week9f_rows + week9i_rows
    audit_rows = week9f_audit + week9i_audit
    summary = _summarize(fold_rows)
    _write_csv(RESULTS / "bit_reliability_audit.csv", audit_rows)
    _write_csv(RESULTS / "fold_eval_summary.csv", fold_rows)
    _write_csv(RESULTS / "mask_tradeoff.csv", summary)
    decision = _decision(summary, py_compile_passed=None)
    _write_report(resources, summary, decision)
    return decision

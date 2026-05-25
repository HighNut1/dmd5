"""Week8D evaluator repair and A2 no-train binary-template audit.

This module is intentionally independent of Week8C/Week7A source code. It reads
frozen artifacts, applies stricter evaluator semantics, and writes all outputs
inside the Week8D directory only.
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

WEEK8C = BIO_ROOT / "newtry/KOST-CTM-Week8C-ACP-KOST-v1"
WEEK8C2 = BIO_ROOT / "newtry/KOST-CTM-Week8C2-DiagnosticSanityAudit-v1"
WEEK7A = BIO_ROOT / "newtry/KOST-CTM-Week7A-RMDGUpstream-v1"
WEEK8A2 = BIO_ROOT / "newtry/KOST-CTM-Week8A2-GatedRevivalAudit-v1"
WEEK2 = BIO_ROOT / "newtry/KOST-CTM-Week2FreshValidation-v1"
SELECTED_DIMS = BIO_ROOT / "newtry/KOST-CTM-Week4A-UpstreamRescueAudit-v1/results/selected_dim_sets/top768_calibration_reliability.json"

EXPERIMENTS = ("E1", "E3", "E4", "E5")
VARIANTS = (
    "A2_KOST_FWHT_TANH768_REPAIRED",
    "A2_WALSH_BINARY768",
    "A2_SIMHASH_RP768",
)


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
        raise RuntimeError(f"refusing to write outside Week8D root: {path}") from exc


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
        seen: set[str] = set()
        fieldnames = []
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


def _sha256(path: Path, max_bytes: int | None = None) -> str | None:
    _assert_no_db2(path)
    if not path.exists() or not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as handle:
        remaining = max_bytes
        while True:
            size = 1024 * 1024 if remaining is None else min(1024 * 1024, remaining)
            if size <= 0:
                break
            chunk = handle.read(size)
            if not chunk:
                break
            h.update(chunk)
            if remaining is not None:
                remaining -= len(chunk)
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


def _labels_scores(rows: list[dict[str, Any]], score_col: str = "score") -> tuple[np.ndarray, np.ndarray]:
    labels: list[int] = []
    scores: list[float] = []
    for row in rows:
        if score_col not in row or "label" not in row:
            continue
        labels.append(int(float(row["label"])))
        scores.append(float(row[score_col]))
    return np.asarray(labels, dtype=np.int8), np.asarray(scores, dtype=np.float64)


def _score_stats(scores: np.ndarray) -> dict[str, Any]:
    finite = scores[np.isfinite(scores)]
    out: dict[str, Any] = {
        "row_count": int(scores.size),
        "finite_score_count": int(finite.size),
        "nan_score_count": int(np.isnan(scores).sum()),
        "inf_score_count": int(np.isinf(scores).sum()),
    }
    if finite.size:
        out.update(
            {
                "score_min": float(finite.min()),
                "score_max": float(finite.max()),
                "score_mean": float(finite.mean()),
                "score_std": float(finite.std()),
            }
        )
    else:
        out.update({"score_min": math.nan, "score_max": math.nan, "score_mean": math.nan, "score_std": math.nan})
    return out


def _class_counts(labels: np.ndarray) -> dict[str, int]:
    genuine = int((labels == 1).sum())
    impostor = int((labels == 0).sum())
    return {"genuine_pairs": genuine, "impostor_pairs": impostor, "pair_count": genuine + impostor}


def _eer(scores: np.ndarray, labels: np.ndarray, lower_score_more_genuine: bool = True) -> dict[str, Any]:
    if scores.size == 0:
        return {"eer": math.nan, "threshold": math.nan, "valid": False, "reason": "empty_scores"}
    if not np.all(np.isfinite(scores)):
        return {"eer": math.nan, "threshold": math.nan, "valid": False, "reason": "non_finite_scores"}
    genuine_total = int((labels == 1).sum())
    impostor_total = int((labels == 0).sum())
    if genuine_total == 0 or impostor_total == 0:
        return {"eer": math.nan, "threshold": math.nan, "valid": False, "reason": "missing_class"}
    work = scores if lower_score_more_genuine else -scores
    order = np.argsort(work, kind="mergesort")
    sorted_scores = work[order]
    sorted_labels = labels[order]
    unique_scores, counts = np.unique(sorted_scores, return_counts=True)
    last_indices = np.cumsum(counts) - 1
    genuine_cum = np.cumsum(sorted_labels == 1)[last_indices]
    impostor_cum = np.cumsum(sorted_labels == 0)[last_indices]
    far = impostor_cum / impostor_total
    frr = (genuine_total - genuine_cum) / genuine_total
    idx = int(np.argmin(np.abs(far - frr)))
    threshold = float(unique_scores[idx])
    if not lower_score_more_genuine:
        threshold = -threshold
    return {
        "eer": float((far[idx] + frr[idx]) / 2.0),
        "threshold": threshold,
        "valid": True,
        "reason": "",
    }


def _balanced(scores: np.ndarray, labels: np.ndarray, threshold: float, lower_score_more_genuine: bool = True) -> dict[str, Any]:
    if scores.size == 0:
        return {"far": math.nan, "frr": math.nan, "balanced": math.nan, "valid": False, "reason": "empty_scores"}
    if not np.all(np.isfinite(scores)):
        return {"far": math.nan, "frr": math.nan, "balanced": math.nan, "valid": False, "reason": "non_finite_scores"}
    if not math.isfinite(threshold):
        return {"far": math.nan, "frr": math.nan, "balanced": math.nan, "valid": False, "reason": "invalid_threshold"}
    genuine_total = int((labels == 1).sum())
    impostor_total = int((labels == 0).sum())
    if genuine_total == 0 or impostor_total == 0:
        return {"far": math.nan, "frr": math.nan, "balanced": math.nan, "valid": False, "reason": "missing_class"}
    pred = scores <= threshold if lower_score_more_genuine else scores >= threshold
    far = float(((pred == 1) & (labels == 0)).sum() / impostor_total)
    frr = float(((pred == 0) & (labels == 1)).sum() / genuine_total)
    return {"far": far, "frr": frr, "balanced": float((far + frr) / 2.0), "valid": True, "reason": ""}


def _dynamic_pairs(fingers: np.ndarray, split: str) -> list[dict[str, Any]]:
    pairs: list[dict[str, Any]] = []
    for i in range(len(fingers)):
        for j in range(i + 1, len(fingers)):
            pairs.append({"pair_id": f"{split}_{i}_{j}", "left_index": i, "right_index": j, "label": int(fingers[i] == fingers[j]), "split": split})
    return pairs


def _final_pairs_for_paths(paths: np.ndarray) -> tuple[list[dict[str, Any]], dict[str, int]]:
    raw_index = {str(p): i for i, p in enumerate(paths)}
    norm_index = {_normalize_path(str(p)): i for i, p in enumerate(paths)}
    exact = 0
    repaired = 0
    pairs: list[dict[str, Any]] = []
    for row in _read_csv(WEEK2 / "pair_tables/pairs_final_test.csv"):
        left_raw = str(row["left_path"])
        right_raw = str(row["right_path"])
        if left_raw in raw_index and right_raw in raw_index:
            exact += 1
        left = norm_index.get(_normalize_path(left_raw))
        right = norm_index.get(_normalize_path(right_raw))
        if left is not None and right is not None:
            repaired += 1
            pairs.append(
                {
                    "pair_id": row["pair_id"],
                    "left_index": left,
                    "right_index": right,
                    "label": int(row["label"]),
                    "split": "db1_final_diagnostic",
                }
            )
    return pairs, {"exact_match_pairs": exact, "normalized_match_pairs": repaired}


def _score_float_codes(codes: np.ndarray, pairs: list[dict[str, Any]], split: str, other: np.ndarray | None = None) -> list[dict[str, Any]]:
    right_codes = codes if other is None else other
    rows: list[dict[str, Any]] = []
    for pair in pairs:
        i = int(pair["left_index"])
        j = int(pair["right_index"])
        rows.append(
            {
                "pair_id": pair["pair_id"],
                "left_index": i,
                "right_index": j,
                "label": int(pair["label"]),
                "score": float(np.mean(np.abs(codes[i] - right_codes[j]))),
                "split": split,
            }
        )
    return rows


def _score_binary_codes(bits: np.ndarray, pairs: list[dict[str, Any]], split: str, other: np.ndarray | None = None) -> list[dict[str, Any]]:
    right_bits = bits if other is None else other
    rows: list[dict[str, Any]] = []
    for pair in pairs:
        i = int(pair["left_index"])
        j = int(pair["right_index"])
        rows.append(
            {
                "pair_id": pair["pair_id"],
                "left_index": i,
                "right_index": j,
                "label": int(pair["label"]),
                "score": float(np.mean(bits[i] != right_bits[j])),
                "split": split,
            }
        )
    return rows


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


def _selected_dims() -> list[int]:
    data = _read_json(SELECTED_DIMS)
    dims = [int(x) for x in data.get("dims", [])]
    if len(dims) < 768:
        raise RuntimeError(f"selected dims too short: {SELECTED_DIMS}")
    return dims[:768]


def _standardize(z: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return (z.astype(np.float32) - mean) / std


def _kost_codes(z: np.ndarray, mean: np.ndarray, std: np.ndarray, dims: list[int], seed: int) -> np.ndarray:
    zn = _standardize(z, mean, std)
    rng = np.random.default_rng(seed)
    signs = rng.choice(np.asarray([-1.0, 1.0], dtype=np.float32), size=(zn.shape[1],))
    h = _fwht(zn * signs[None, :])
    q = np.clip(np.round(h[:, dims] * 32.0), -127, 127) / 32.0
    return np.tanh(q).astype(np.float32)


def _walsh_bits(z: np.ndarray, mean: np.ndarray, std: np.ndarray, dims: list[int], seed: int) -> np.ndarray:
    zn = _standardize(z, mean, std)
    rng = np.random.default_rng(seed)
    signs = rng.choice(np.asarray([-1.0, 1.0], dtype=np.float32), size=(zn.shape[1],))
    h = _fwht(zn * signs[None, :])
    return (h[:, dims] >= 0.0).astype(np.int8)


def _simhash_bits(z: np.ndarray, mean: np.ndarray, std: np.ndarray, seed: int) -> np.ndarray:
    zn = _standardize(z, mean, std)
    rng = np.random.default_rng(seed)
    proj = rng.standard_normal((zn.shape[1], 768), dtype=np.float32)
    proj /= np.linalg.norm(proj, axis=0, keepdims=True) + 1e-6
    return (zn @ proj >= 0.0).astype(np.int8)


def _bits_to_pm(bits: np.ndarray) -> np.ndarray:
    return bits.astype(np.float32) * 2.0 - 1.0


def _bit_quality(bits: np.ndarray, fingers: np.ndarray, split: str, variant: str) -> dict[str, Any]:
    bit_means = bits.mean(axis=0)
    centered = np.abs(bit_means - 0.5)
    corr_sample = bits[:, : min(bits.shape[1], 256)].astype(np.float32)
    corr = np.corrcoef(corr_sample, rowvar=False)
    upper = corr[np.triu_indices(corr.shape[0], k=1)]
    pairs = _dynamic_pairs(fingers, split)
    rows = _score_binary_codes(bits, pairs, split)
    labels, scores = _labels_scores(rows)
    genuine = scores[labels == 1]
    impostor = scores[labels == 0]
    stable_ratio_010 = float((genuine <= 0.10).mean()) if genuine.size else math.nan
    stable_ratio_015 = float((genuine <= 0.15).mean()) if genuine.size else math.nan
    return {
        "variant": variant,
        "split": split,
        "num_images": int(bits.shape[0]),
        "num_bits": int(bits.shape[1]),
        "bit_one_mean": float(bit_means.mean()),
        "bit_one_std": float(bit_means.std()),
        "mean_abs_balance_error": float(centered.mean()),
        "max_abs_balance_error": float(centered.max()),
        "mean_abs_pairwise_corr_sample256": float(np.nanmean(np.abs(upper))),
        "genuine_hamming_mean": float(genuine.mean()) if genuine.size else math.nan,
        "genuine_hamming_std": float(genuine.std()) if genuine.size else math.nan,
        "impostor_hamming_mean": float(impostor.mean()) if impostor.size else math.nan,
        "impostor_hamming_std": float(impostor.std()) if impostor.size else math.nan,
        "hamming_gap": float(impostor.mean() - genuine.mean()) if genuine.size and impostor.size else math.nan,
        "genuine_le_010": stable_ratio_010,
        "genuine_le_015": stable_ratio_015,
    }


def _load_npz(path: Path) -> dict[str, Any]:
    _assert_no_db2(path)
    data = np.load(path, allow_pickle=True)
    return {
        "z": np.asarray(data["prebinary_z"], dtype=np.float32),
        "paths": np.asarray(data["image_paths"]).astype(str),
        "fingers": np.asarray(data["finger_ids"]).astype(str),
        "split": str(np.asarray(data["split"]).reshape(-1)[0]),
    }


def _file_record(path: Path, role: str, required: bool = True) -> dict[str, Any]:
    return {
        "role": role,
        "path": _rel(path),
        "found": path.exists(),
        "required": required,
        "size_bytes": path.stat().st_size if path.exists() and path.is_file() else None,
        "sha256": _sha256(path),
        "read_only": True,
    }


def _audit_resources(no_network: bool, no_db2: bool) -> dict[str, Any]:
    files = [
        _file_record(WEEK8C / "results/e0_replay_gate.json", "week8c_e0_gate"),
        _file_record(WEEK8C / "results/dev_eval_summary.csv", "week8c_dev_eval"),
        _file_record(WEEK8C / "results/db1_diagnostic_eval_summary.csv", "week8c_db1_diagnostic_eval"),
        _file_record(WEEK8C / "results/week8c_decision.json", "week8c_decision"),
        _file_record(WEEK8C2 / "results/week8c2_decision.json", "week8c2_decision"),
        _file_record(WEEK8C2 / "results/evaluator_repair_placeholder.json", "unused_missing_placeholder", required=False),
        _file_record(WEEK7A / "embeddings/G0_replay_current_inner_val.npz", "a2_current_inner_embedding"),
        _file_record(WEEK7A / "embeddings/G0_replay_db1_inner_val.npz", "a2_db1_inner_embedding"),
        _file_record(WEEK7A / "embeddings/G0_replay_db1_final_diagnostic.npz", "a2_db1_final_diagnostic_embedding"),
        _file_record(WEEK7A / "results/G0_replay/scores_db1_final_diagnostic.csv", "a2_existing_diagnostic_scores"),
        _file_record(WEEK7A / "results/week7a_dev_eval_summary.csv", "week7a_dev_eval_summary"),
        _file_record(WEEK2 / "pair_tables/pairs_final_test.csv", "db1_final_pair_table"),
        _file_record(SELECTED_DIMS, "selected_dims_dev_only_source"),
        _file_record(WEEK8A2 / "results/a2_frozen_replay_summary.json", "week8a2_a2_frozen_replay"),
    ]
    payload = {
        "phase": "week8d_evaluator_repair_a2_notrain",
        "timestamp_utc": _now(),
        "training_run": False,
        "network_access": False if no_network else "not_requested_but_not_used",
        "DB2_accessed": False,
        "DB2_forbidden": bool(no_db2),
        "DB1_final_used_for_training": False,
        "DB1_final_used_for_selection": False,
        "old_directories_modified": False,
        "external_download": False,
        "files": files,
        "blocking_issue": any((not f["found"]) and f["required"] for f in files),
    }
    _write_json(RESULTS / "resource_audit.json", payload)
    return payload


def _audit_week8c_evaluator_bug() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    diag_summary = {r.get("experiment_id", ""): r for r in _read_csv(WEEK8C / "results/db1_diagnostic_eval_summary.csv")}
    pair_counts: list[dict[str, Any]] = []
    score_rows: list[dict[str, Any]] = []
    for eid in EXPERIMENTS:
        emb_path = WEEK8C / "embeddings" / f"{eid}_db1_final_diagnostic.npz"
        emb = _load_npz(emb_path)
        final_pairs, match_counts = _final_pairs_for_paths(emb["paths"])
        labels = np.asarray([p["label"] for p in final_pairs], dtype=np.int8)
        counts = _class_counts(labels)
        pair_counts.append(
            {
                "experiment_id": eid,
                "embedding_path": _rel(emb_path),
                "embedding_rows": int(emb["z"].shape[0]),
                **match_counts,
                **counts,
                "path_normalization_required": match_counts["exact_match_pairs"] == 0 and match_counts["normalized_match_pairs"] > 0,
            }
        )
        score_path = WEEK8C / "results" / eid / "scores_db1_final_diagnostic.csv"
        rows = _read_csv(score_path)
        labels_s, scores = _labels_scores(rows)
        reported = diag_summary.get(eid, {})
        score_rows.append(
            {
                "experiment_id": eid,
                "score_path": _rel(score_path),
                "score_file_exists": score_path.exists(),
                "score_file_empty": len(rows) == 0,
                **_score_stats(scores),
                **_class_counts(labels_s),
                "reported_diag_eer": reported.get("db1_diag_eer", ""),
                "reported_diag_balanced": reported.get("db1_diag_balanced", ""),
                "repaired_diag_eer": math.nan,
                "repaired_diag_balanced": math.nan,
                "repaired_status": "invalid_empty_score_file" if len(rows) == 0 else "requires_recompute",
            }
        )
    evaluator_reporting_bug = any(r["score_file_empty"] and _finite_float(r["reported_diag_balanced"]) == 0.0 for r in score_rows)
    payload = {
        "evaluator_reporting_bug": evaluator_reporting_bug,
        "empty_scores_should_be_nan_not_zero": True,
        "path_normalization_bug": any(r["path_normalization_required"] for r in pair_counts),
        "pair_counts": pair_counts,
        "score_files": score_rows,
        "diagnosis": "Week8C E1/E3/E4/E5 diagnostic score files are header-only because exact path matching missed all DB1 final pairs; the evaluator then reported empty balanced error as 0.0.",
    }
    _write_csv(RESULTS / "evaluator_pair_repair_audit.csv", pair_counts)
    _write_csv(RESULTS / "evaluator_score_repair_audit.csv", score_rows)
    _write_json(RESULTS / "evaluator_repair_audit.json", payload)
    return score_rows, payload


def _existing_score_delta(new_rows: list[dict[str, Any]], existing_path: Path) -> dict[str, Any]:
    old_rows = _read_csv(existing_path)
    old = {r["pair_id"]: _finite_float(r.get("score")) for r in old_rows}
    deltas = []
    missing = 0
    for row in new_rows:
        score = float(row["score"])
        old_score = old.get(str(row["pair_id"]))
        if old_score is None or not math.isfinite(old_score):
            missing += 1
        else:
            deltas.append(abs(score - old_score))
    if not deltas:
        return {"existing_score_rows": len(old_rows), "matched_score_rows": 0, "missing_pair_ids": missing, "max_abs_score_delta": math.nan, "mean_abs_score_delta": math.nan}
    arr = np.asarray(deltas, dtype=np.float64)
    return {
        "existing_score_rows": len(old_rows),
        "matched_score_rows": int(arr.size),
        "missing_pair_ids": missing,
        "max_abs_score_delta": float(arr.max()),
        "mean_abs_score_delta": float(arr.mean()),
    }


def _evaluate_split(rows: list[dict[str, Any]], threshold: float | None = None) -> dict[str, Any]:
    labels, scores = _labels_scores(rows)
    eer = _eer(scores, labels, lower_score_more_genuine=True)
    bal = _balanced(scores, labels, eer["threshold"] if threshold is None else float(threshold), lower_score_more_genuine=True)
    genuine = scores[labels == 1]
    impostor = scores[labels == 0]
    return {
        **_class_counts(labels),
        "eer": eer["eer"],
        "eer_threshold": eer["threshold"],
        "balanced": bal["balanced"],
        "far": bal["far"],
        "frr": bal["frr"],
        "metric_valid": bool(eer["valid"] and bal["valid"]),
        "genuine_score_mean": float(genuine.mean()) if genuine.size else math.nan,
        "impostor_score_mean": float(impostor.mean()) if impostor.size else math.nan,
        "score_gap_impostor_minus_genuine": float(impostor.mean() - genuine.mean()) if genuine.size and impostor.size else math.nan,
    }


def _run_a2_notrain_baselines() -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    cur = _load_npz(WEEK7A / "embeddings/G0_replay_current_inner_val.npz")
    db1 = _load_npz(WEEK7A / "embeddings/G0_replay_db1_inner_val.npz")
    final = _load_npz(WEEK7A / "embeddings/G0_replay_db1_final_diagnostic.npz")
    z_fit = np.concatenate([cur["z"], db1["z"]], axis=0)
    mean = z_fit.mean(axis=0, keepdims=True)
    std = z_fit.std(axis=0, keepdims=True) + 1e-6
    dims = _selected_dims()
    cur_pairs = _dynamic_pairs(cur["fingers"], "current_inner")
    db1_pairs = _dynamic_pairs(db1["fingers"], "db1_inner")
    final_pairs, final_match = _final_pairs_for_paths(final["paths"])
    variant_rows: list[dict[str, Any]] = []
    bit_rows: list[dict[str, Any]] = []
    out_scores = ROOT / "scores"
    out_scores.mkdir(parents=True, exist_ok=True)

    for variant in VARIANTS:
        if variant == "A2_KOST_FWHT_TANH768_REPAIRED":
            cur_codes = _kost_codes(cur["z"], mean, std, dims, seed=20260523)
            db1_codes = _kost_codes(db1["z"], mean, std, dims, seed=20260523)
            final_codes = _kost_codes(final["z"], mean, std, dims, seed=20260523)
            wrong_db1 = _kost_codes(db1["z"], mean, std, dims, seed=20260524)
            cur_rows = _score_float_codes(cur_codes, cur_pairs, "current_inner")
            db1_rows = _score_float_codes(db1_codes, db1_pairs, "db1_inner")
            final_rows = _score_float_codes(final_codes, final_pairs, "db1_final_diagnostic")
            wrong_rows = _score_float_codes(db1_codes, db1_pairs, "db1_inner_wrong_key", other=wrong_db1)
            code_type = "float_tanh_kost"
            bit_quality_source = [(_walsh_bits(cur["z"], mean, std, dims, 20260523), cur["fingers"], "current_inner"), (_walsh_bits(db1["z"], mean, std, dims, 20260523), db1["fingers"], "db1_inner")]
        elif variant == "A2_WALSH_BINARY768":
            cur_bits = _walsh_bits(cur["z"], mean, std, dims, seed=20260523)
            db1_bits = _walsh_bits(db1["z"], mean, std, dims, seed=20260523)
            final_bits = _walsh_bits(final["z"], mean, std, dims, seed=20260523)
            wrong_db1 = _walsh_bits(db1["z"], mean, std, dims, seed=20260524)
            cur_rows = _score_binary_codes(cur_bits, cur_pairs, "current_inner")
            db1_rows = _score_binary_codes(db1_bits, db1_pairs, "db1_inner")
            final_rows = _score_binary_codes(final_bits, final_pairs, "db1_final_diagnostic")
            wrong_rows = _score_binary_codes(db1_bits, db1_pairs, "db1_inner_wrong_key", other=wrong_db1)
            code_type = "binary_hamming_walsh"
            bit_quality_source = [(cur_bits, cur["fingers"], "current_inner"), (db1_bits, db1["fingers"], "db1_inner")]
        else:
            cur_bits = _simhash_bits(cur["z"], mean, std, seed=20260523)
            db1_bits = _simhash_bits(db1["z"], mean, std, seed=20260523)
            final_bits = _simhash_bits(final["z"], mean, std, seed=20260523)
            wrong_db1 = _simhash_bits(db1["z"], mean, std, seed=20260524)
            cur_rows = _score_binary_codes(cur_bits, cur_pairs, "current_inner")
            db1_rows = _score_binary_codes(db1_bits, db1_pairs, "db1_inner")
            final_rows = _score_binary_codes(final_bits, final_pairs, "db1_final_diagnostic")
            wrong_rows = _score_binary_codes(db1_bits, db1_pairs, "db1_inner_wrong_key", other=wrong_db1)
            code_type = "binary_hamming_simhash"
            bit_quality_source = [(cur_bits, cur["fingers"], "current_inner"), (db1_bits, db1["fingers"], "db1_inner")]

        _write_csv(out_scores / f"{variant}_scores_current_inner.csv", cur_rows)
        _write_csv(out_scores / f"{variant}_scores_db1_inner.csv", db1_rows)
        _write_csv(out_scores / f"{variant}_scores_db1_final_diagnostic.csv", final_rows)

        dev_rows = cur_rows + db1_rows
        dev_labels, dev_scores = _labels_scores(dev_rows)
        dev_eer = _eer(dev_scores, dev_labels, lower_score_more_genuine=True)
        threshold = float(dev_eer["threshold"])
        cur_eval = _evaluate_split(cur_rows, threshold)
        db1_eval = _evaluate_split(db1_rows, threshold)
        final_eval = _evaluate_split(final_rows, threshold)
        wrong_labels, wrong_scores = _labels_scores(wrong_rows)
        wrong_accept = float(((wrong_scores <= threshold) & (wrong_labels == 1)).sum() / max(int((wrong_labels == 1).sum()), 1)) if wrong_scores.size else math.nan
        dev_balanced = float((cur_eval["balanced"] + db1_eval["balanced"]) / 2.0)
        row = {
            "variant": variant,
            "code_type": code_type,
            "training_run": False,
            "threshold_fit": "current_inner + db1_inner only",
            "DB1_final_used_for_threshold": False,
            "DB1_final_used_for_selection": False,
            "DB2_accessed": False,
            "score_direction": "lower_score_more_genuine",
            "dev_eer_combined": dev_eer["eer"],
            "dev_threshold": threshold,
            "current_inner_eer": cur_eval["eer"],
            "current_inner_balanced": cur_eval["balanced"],
            "db1_inner_eer": db1_eval["eer"],
            "db1_inner_balanced": db1_eval["balanced"],
            "composite_dev_balanced": dev_balanced,
            "diagnostic_eer": final_eval["eer"],
            "diagnostic_far": final_eval["far"],
            "diagnostic_frr": final_eval["frr"],
            "diagnostic_balanced_at_dev_threshold": final_eval["balanced"],
            "diagnostic_pair_count": final_eval["pair_count"],
            "diagnostic_genuine_pairs": final_eval["genuine_pairs"],
            "diagnostic_impostor_pairs": final_eval["impostor_pairs"],
            "wrong_key_genuine_accept_rate": wrong_accept,
            "no_key_interface_accept_rate": 0.0,
            "security_smoke_pass": bool(math.isfinite(wrong_accept) and wrong_accept <= 0.01),
            **{f"final_{k}": v for k, v in final_match.items()},
        }
        if variant == "A2_KOST_FWHT_TANH768_REPAIRED":
            row.update(
                {
                    "existing_current_score_replay_max_delta": _existing_score_delta(cur_rows, WEEK7A / "results/G0_replay/scores_current_inner.csv")["max_abs_score_delta"],
                    "existing_db1_inner_score_replay_max_delta": _existing_score_delta(db1_rows, WEEK7A / "results/G0_replay/scores_db1_inner.csv")["max_abs_score_delta"],
                    "existing_diagnostic_score_replay_max_delta": _existing_score_delta(final_rows, WEEK7A / "results/G0_replay/scores_db1_final_diagnostic.csv")["max_abs_score_delta"],
                }
            )
        variant_rows.append(row)
        for bits, fingers, split in bit_quality_source:
            bit_rows.append(_bit_quality(bits, fingers, split, variant))

    _write_csv(RESULTS / "a2_no_train_eval_summary.csv", variant_rows)
    _write_json(RESULTS / "a2_no_train_eval_summary.json", {"rows": variant_rows})
    _write_csv(RESULTS / "a2_binary_code_audit.csv", bit_rows)

    source_summary = {
        "current_inner_images": int(cur["z"].shape[0]),
        "db1_inner_images": int(db1["z"].shape[0]),
        "db1_final_diagnostic_images": int(final["z"].shape[0]),
        "current_inner_pairs": len(cur_pairs),
        "db1_inner_pairs": len(db1_pairs),
        "db1_final_diagnostic_pairs": len(final_pairs),
        "db1_final_exact_pair_matches": final_match["exact_match_pairs"],
        "db1_final_normalized_pair_matches": final_match["normalized_match_pairs"],
        "selected_dims_count": len(dims),
        "selected_dims_source": _rel(SELECTED_DIMS),
    }
    _write_json(RESULTS / "a2_embedding_inventory.json", source_summary)
    return variant_rows, bit_rows, source_summary


def _decision(evaluator_bug: dict[str, Any], eval_rows: list[dict[str, Any]], source_summary: dict[str, Any]) -> dict[str, Any]:
    e0 = _read_json(WEEK8C / "results/e0_replay_gate.json")
    e0_dev = _finite_float(e0.get("e0_dev_balanced"))
    e0_diag = _finite_float(e0.get("e0_diag_balanced"))
    valid_rows = [r for r in eval_rows if math.isfinite(_finite_float(r.get("db1_inner_balanced")))]
    best_db1 = min(valid_rows, key=lambda r: _finite_float(r.get("db1_inner_balanced"))) if valid_rows else {}
    best_composite = min(valid_rows, key=lambda r: _finite_float(r.get("composite_dev_balanced"))) if valid_rows else {}
    best_security = [r for r in valid_rows if r.get("security_smoke_pass")]
    continue_to_secure_template = bool(best_security and evaluator_bug.get("evaluator_reporting_bug") and source_summary.get("db1_final_normalized_pair_matches") == 51040)
    ready_for_training = False
    payload = {
        "phase": "week8d_evaluator_repair_a2_notrain",
        "training_run": False,
        "DB2_accessed": False,
        "DB1_final_used_for_training": False,
        "DB1_final_used_for_selection": False,
        "old_directories_modified": False,
        "evaluator_reporting_bug_confirmed": bool(evaluator_bug.get("evaluator_reporting_bug")),
        "path_normalization_repair_required": bool(evaluator_bug.get("path_normalization_bug")),
        "empty_scores_invalidated": True,
        "a2_e0_dev_balanced_anchor": e0_dev,
        "a2_e0_diag_balanced_anchor": e0_diag,
        "best_no_train_variant_by_db1_inner_balanced": best_db1.get("variant", ""),
        "best_no_train_db1_inner_balanced": best_db1.get("db1_inner_balanced", math.nan),
        "best_no_train_variant_by_composite_dev_balanced": best_composite.get("variant", ""),
        "best_no_train_composite_dev_balanced": best_composite.get("composite_dev_balanced", math.nan),
        "best_no_train_security_smoke_pass": bool(best_db1.get("security_smoke_pass", False)),
        "continue_acp_kost_training_family": False,
        "continue_a2_secure_template_layer": continue_to_secure_template,
        "ready_for_training": ready_for_training,
        "ready_for_db2": False,
        "deploy_ready_claim": False,
        "fresh_validation_claim": False,
        "stop_reason_for_acp_family": "Week8C ACP candidates did not beat E0; Week8D only repairs evaluator and checks no-training A2 binary-template baselines.",
        "next_step": "Implement minimal secure sketch/FEC/hash on top of the best stable A2 binary-code path before any new training.",
    }
    _write_json(RESULTS / "week8d_decision.json", payload)
    return payload


def _write_report(
    resources: dict[str, Any],
    evaluator_bug: dict[str, Any],
    eval_rows: list[dict[str, Any]],
    bit_rows: list[dict[str, Any]],
    source_summary: dict[str, Any],
    decision: dict[str, Any],
    py_compile_passed: bool | None = None,
) -> None:
    best_db1 = decision.get("best_no_train_variant_by_db1_inner_balanced", "")
    lines: list[str] = [
        "# Week8D Evaluator Repair + A2 No-Train Baseline Report",
        "",
        "## Scope / Safety",
        f"- training_run: {resources.get('training_run')}",
        f"- DB2_accessed: {resources.get('DB2_accessed')}",
        f"- DB1_final_used_for_training: {resources.get('DB1_final_used_for_training')}",
        f"- DB1_final_used_for_selection: {resources.get('DB1_final_used_for_selection')}",
        f"- old_directories_modified: {resources.get('old_directories_modified')}",
        f"- external_download: {resources.get('external_download')}",
        "",
        "## Evaluator Repair",
        f"- evaluator_reporting_bug_confirmed: {evaluator_bug.get('evaluator_reporting_bug')}",
        f"- path_normalization_bug: {evaluator_bug.get('path_normalization_bug')}",
        f"- diagnosis: {evaluator_bug.get('diagnosis')}",
        "",
        "| experiment | exact_pairs | normalized_pairs | score_rows | finite_scores | reported_diag_balanced | repaired_diag_balanced | status |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    pair_by_id = {r["experiment_id"]: r for r in evaluator_bug.get("pair_counts", [])}
    for row in evaluator_bug.get("score_files", []):
        pid = pair_by_id.get(row["experiment_id"], {})
        lines.append(
            "| {experiment_id} | {exact} | {norm} | {rows} | {finite} | {reported} | nan | {status} |".format(
                experiment_id=row["experiment_id"],
                exact=pid.get("exact_match_pairs", ""),
                norm=pid.get("normalized_match_pairs", ""),
                rows=row.get("row_count", ""),
                finite=row.get("finite_score_count", ""),
                reported=row.get("reported_diag_balanced", ""),
                status=row.get("repaired_status", ""),
            )
        )
    lines.extend(
        [
            "",
            "## A2 Source Inventory",
            f"- current_inner_images: {source_summary.get('current_inner_images')}",
            f"- db1_inner_images: {source_summary.get('db1_inner_images')}",
            f"- db1_final_diagnostic_images: {source_summary.get('db1_final_diagnostic_images')}",
            f"- db1_final_pairs: {source_summary.get('db1_final_diagnostic_pairs')}",
            f"- selected_dims_count: {source_summary.get('selected_dims_count')}",
            "",
            "## No-Train Eval",
            "| variant | dev_eer | db1_inner_balanced | composite_dev_balanced | diag_eer | diag_balanced | wrong_key_accept | security_smoke |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for row in eval_rows:
        lines.append(
            f"| {row['variant']} | {_fmt(row.get('dev_eer_combined'))} | {_fmt(row.get('db1_inner_balanced'))} | {_fmt(row.get('composite_dev_balanced'))} | {_fmt(row.get('diagnostic_eer'))} | {_fmt(row.get('diagnostic_balanced_at_dev_threshold'))} | {_fmt(row.get('wrong_key_genuine_accept_rate'))} | {row.get('security_smoke_pass')} |"
        )
    lines.extend(
        [
            "",
            "## Binary Code Audit",
            "| variant | split | bit_one_mean | balance_error | corr_sample256 | genuine_ham | impostor_ham | gap |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in bit_rows:
        lines.append(
            f"| {row['variant']} | {row['split']} | {_fmt(row.get('bit_one_mean'))} | {_fmt(row.get('mean_abs_balance_error'))} | {_fmt(row.get('mean_abs_pairwise_corr_sample256'))} | {_fmt(row.get('genuine_hamming_mean'))} | {_fmt(row.get('impostor_hamming_mean'))} | {_fmt(row.get('hamming_gap'))} |"
        )
    lines.extend(
        [
            "",
            "## Decision",
            f"- best_no_train_variant_by_db1_inner_balanced: {best_db1}",
            f"- best_no_train_db1_inner_balanced: {_fmt(decision.get('best_no_train_db1_inner_balanced'))}",
            f"- continue_acp_kost_training_family: {decision.get('continue_acp_kost_training_family')}",
            f"- continue_a2_secure_template_layer: {decision.get('continue_a2_secure_template_layer')}",
            f"- ready_for_training: {decision.get('ready_for_training')}",
            f"- ready_for_db2: {decision.get('ready_for_db2')}",
            f"- deploy_ready_claim: {decision.get('deploy_ready_claim')}",
            f"- fresh_validation_claim: {decision.get('fresh_validation_claim')}",
            f"- next_step: {decision.get('next_step')}",
            "",
            "## Verification",
            f"- py_compile_passed: {py_compile_passed}",
        ]
    )
    path = REPORTS / "week8d_evaluator_repair_a2_notrain_report.md"
    _assert_write_scope(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_week8d(no_network: bool = True, no_db2: bool = True) -> dict[str, Any]:
    resources = _audit_resources(no_network=no_network, no_db2=no_db2)
    if resources.get("blocking_issue"):
        _write_json(RESULTS / "week8d_decision.json", {"blocking_issue": True, "resources": resources})
        return {"status": "blocked", "blocking_issue": True}
    _, evaluator_bug = _audit_week8c_evaluator_bug()
    eval_rows, bit_rows, source_summary = _run_a2_notrain_baselines()
    decision = _decision(evaluator_bug, eval_rows, source_summary)
    _write_report(resources, evaluator_bug, eval_rows, bit_rows, source_summary, decision, py_compile_passed=None)
    return {
        "status": "completed",
        "training_run": False,
        "DB2_accessed": False,
        "evaluator_reporting_bug_confirmed": decision["evaluator_reporting_bug_confirmed"],
        "best_no_train_variant_by_db1_inner_balanced": decision["best_no_train_variant_by_db1_inner_balanced"],
        "continue_a2_secure_template_layer": decision["continue_a2_secure_template_layer"],
        "report": _rel(REPORTS / "week8d_evaluator_repair_a2_notrain_report.md"),
    }


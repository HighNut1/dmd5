"""Week10C hard-negative and domain-drift audit.

This phase is no-training. It reuses the Week10B Week9F replay reconstruction
to diagnose whether false accepts and high genuine rejection concentrate by
source, hard-negative pairs, identity tails, or fold variance. DB1 final remains
diagnostic-only and DB2 is forbidden.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import math
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
BIO_ROOT = ROOT.parents[1]
RESULTS = ROOT / "results"
REPORTS = ROOT / "reports"

WEEK10B = BIO_ROOT / "newtry/KOST-CTM-Week10B-ProtectedCalibrationScan-v1"
WEEK9F = BIO_ROOT / "newtry/KOST-CTM-Week9F-IdentityDisjointCV-v1"
WEEK9I = BIO_ROOT / "newtry/KOST-CTM-Week9I-FingerprintSpecificRepresentation-v1"
WEEK7A = BIO_ROOT / "newtry/KOST-CTM-Week7A-RMDGUpstream-v1"
WEEK2 = BIO_ROOT / "newtry/KOST-CTM-Week2FreshValidation-v1"

FOLDS = 3
FAR_STD_WARNING = 0.005
GAR_STD_WARNING = 0.03
SOURCE_AUC_GATE = 0.80
CROSS_SOURCE_ENRICHMENT_GATE = 1.5
TOP5_ACCEPTED_ENDPOINT_SHARE_GATE = 0.50
TOP10P_REJECTED_ENDPOINT_SHARE_GATE = 0.50


def _load_week10b_module() -> Any:
    path = WEEK10B / "src/week10b.py"
    spec = importlib.util.spec_from_file_location("week10b_replay_shared", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load Week10B replay module: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


W10B = _load_week10b_module()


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
        raise RuntimeError(f"refusing to write outside Week10C root: {path}") from exc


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


def _sha256(path: Path) -> str | None:
    _assert_no_db2(path)
    if not path.exists() or not path.is_file():
        return None
    import hashlib

    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _fmt(value: Any, digits: int = 6) -> str:
    try:
        x = float(value)
    except (TypeError, ValueError):
        return "nan"
    return "nan" if not math.isfinite(x) else f"{x:.{digits}f}"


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
        _file_record(WEEK10B / "src/week10b.py", "week10b_shared_replay_module"),
        _file_record(WEEK9F / "results/week9f_decision.json", "week9f_decision"),
        _file_record(WEEK9F / "results/cv_split_manifest.json", "week9f_native_3fold_manifest"),
        _file_record(WEEK7A / "embeddings/G0_replay_current_inner_val.npz", "a2_current_inner_embedding"),
        _file_record(WEEK7A / "embeddings/G0_replay_db1_inner_val.npz", "a2_db1_inner_embedding"),
        _file_record(WEEK7A / "embeddings/G0_replay_db1_final_diagnostic.npz", "a2_db1_final_diagnostic_embedding"),
        _file_record(WEEK2 / "pair_tables/pairs_final_test.csv", "db1_final_pair_table"),
        _file_record(WEEK9I / "results/week9i_decision.json", "week9i_expanded_5fold_decision_supplemental", required=False),
    ]
    payload = {
        "phase": "week10c_hard_negative_domain_drift_audit",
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
        "week9i_expanded_5fold_role": "supplemental_diagnostic_only",
        "fold_count": FOLDS,
        "blocking_issue": any((not f["found"]) and f["required"] for f in files),
        "files": files,
    }
    _write_json(RESULTS / "resource_audit.json", payload)
    return payload


def _rank_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int8)
    pos = labels == 1
    neg = labels == 0
    n_pos = int(pos.sum())
    n_neg = int(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return math.nan
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, scores.size + 1, dtype=np.float64)
    unique_scores, inv, counts = np.unique(scores, return_inverse=True, return_counts=True)
    del unique_scores
    if np.any(counts > 1):
        sums = np.bincount(inv, weights=ranks)
        means = sums / counts
        ranks = means[inv]
    rank_sum_pos = float(ranks[pos].sum())
    return (rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def _source_direction(train_current: np.ndarray, train_db1: np.ndarray) -> np.ndarray:
    cur = train_current.astype(np.float64)
    db1 = train_db1.astype(np.float64)
    direction = db1.mean(axis=0) - cur.mean(axis=0)
    norm = np.linalg.norm(direction)
    return direction / max(norm, 1e-9)


def _source_auc(train_current: np.ndarray, train_db1: np.ndarray, hold_current: np.ndarray, hold_db1: np.ndarray) -> float:
    direction = _source_direction(train_current, train_db1)
    x = np.concatenate([hold_current, hold_db1], axis=0).astype(np.float64)
    labels = np.concatenate([np.zeros(hold_current.shape[0], dtype=np.int8), np.ones(hold_db1.shape[0], dtype=np.int8)])
    auc = _rank_auc(x @ direction, labels)
    return max(float(auc), 1.0 - float(auc)) if math.isfinite(auc) else math.nan


def _week9i_supplemental_auc() -> dict[str, Any]:
    values: list[float] = []
    model_id = "I2_STABLEDG_SMALLCNN"
    for fold in range(5):
        paths = {
            split: WEEK9I / "embeddings" / f"fold{fold}_{model_id}_{split}.npz"
            for split in ("current_train", "db1_train", "current_holdout", "db1_holdout")
        }
        if not all(p.exists() for p in paths.values()):
            continue
        data = {split: W10B._load_npz(path) for split, path in paths.items()}
        values.append(
            _source_auc(
                data["current_train"]["z"],
                data["db1_train"]["z"],
                data["current_holdout"]["z"],
                data["db1_holdout"]["z"],
            )
        )
    return {
        "model": model_id,
        "folds": len(values),
        "embedding_source_auc_mean": float(np.nanmean(values)) if values else math.nan,
        "diagnostic_only": True,
    }


def _source_classifier_audit(bundles: list[dict[str, Any]]) -> dict[str, Any]:
    embedding_aucs: list[float] = []
    binary_aucs: list[float] = []
    fold_rows: list[dict[str, Any]] = []
    for bundle in bundles:
        data = bundle["data"]
        bits = bundle["bits"]
        fold = int(bundle["fold"])
        emb_auc = _source_auc(
            data["current_train"]["z"],
            data["db1_train"]["z"],
            data["current_holdout"]["z"],
            data["db1_holdout"]["z"],
        )
        bin_auc = _source_auc(
            bits["current_train"].astype(np.float32),
            bits["db1_train"].astype(np.float32),
            bits["current_holdout"].astype(np.float32),
            bits["db1_holdout"].astype(np.float32),
        )
        embedding_aucs.append(emb_auc)
        binary_aucs.append(bin_auc)
        fold_rows.append({"fold": fold, "embedding_source_auc": emb_auc, "binary_source_auc": bin_auc})
    payload = {
        "week9f_native_3fold": {
            "embedding_source_auc": float(np.nanmean(embedding_aucs)),
            "binary_source_auc": float(np.nanmean(binary_aucs)),
            "fold_rows": fold_rows,
        },
        "week9i_expanded_5fold_supplemental": _week9i_supplemental_auc(),
        "DB1_final_used_for_selection": False,
        "DB2_accessed": False,
    }
    _write_json(RESULTS / "source_classifier_audit.json", payload)
    return payload


def _cross_source_pairs(bundle: dict[str, Any]) -> dict[str, np.ndarray]:
    left_n = bundle["data"]["current_holdout"]["z"].shape[0]
    right_n = bundle["data"]["db1_holdout"]["z"].shape[0]
    left: list[int] = []
    right: list[int] = []
    pair_id: list[str] = []
    for i in range(left_n):
        for j in range(right_n):
            left.append(i)
            right.append(j)
            pair_id.append(f"cross_current_db1_{i}_{j}")
    return {
        "pair_id": np.asarray(pair_id, dtype=object),
        "left": np.asarray(left, dtype=np.int32),
        "right": np.asarray(right, dtype=np.int32),
        "labels": np.zeros((len(left),), dtype=np.int8),
        "split": "cross_current_db1_holdout",
    }


def _hard_negative_rows_for_split(bundle: dict[str, Any], split: str, score_payload: dict[str, Any], pair_scope: str) -> tuple[list[dict[str, Any]], Counter[str]]:
    pairs = bundle["pairs"][split]
    data = bundle["data"][split]
    labels = pairs["labels"]
    scores = np.asarray(score_payload["score"], dtype=np.float64)
    accepts = np.asarray(score_payload["accept"], dtype=np.bool_)
    endpoint_counter: Counter[str] = Counter()
    impostor_idx = np.where(labels == 0)[0]
    accepted_idx = impostor_idx[accepts[impostor_idx]]
    for idx in accepted_idx:
        endpoint_counter[f"{pair_scope}::{data['fingers'][pairs['left'][idx]]}"] += 1
        endpoint_counter[f"{pair_scope}::{data['fingers'][pairs['right'][idx]]}"] += 1
    top_idx = sorted(impostor_idx.tolist(), key=lambda i: (bool(accepts[i]), float(scores[i])), reverse=True)[:300]
    rows: list[dict[str, Any]] = []
    for idx in top_idx:
        li = int(pairs["left"][idx])
        ri = int(pairs["right"][idx])
        rows.append(
            {
                "fold": int(bundle["fold"]),
                "pair_scope": pair_scope,
                "pair_id": str(pairs["pair_id"][idx]) if "pair_id" in pairs else f"{split}_{li}_{ri}",
                "left_finger": str(data["fingers"][li]),
                "right_finger": str(data["fingers"][ri]),
                "left_source": pair_scope,
                "right_source": pair_scope,
                "label": 0,
                "score_raw_block_ratio": float(scores[idx]),
                "accepted": bool(accepts[idx]),
                "endpoint_contribution": 2 if bool(accepts[idx]) else 0,
            }
        )
    return rows, endpoint_counter


def _cross_hard_negative_rows(bundle: dict[str, Any]) -> tuple[list[dict[str, Any]], Counter[str], dict[str, Any]]:
    pairs = _cross_source_pairs(bundle)
    accept, score = W10B.score_pairs(
        bundle["transformed"]["current_holdout"],
        bundle["transformed"]["db1_holdout"],
        pairs,
        bundle["weights"],
    )
    current = bundle["data"]["current_holdout"]
    db1 = bundle["data"]["db1_holdout"]
    endpoint_counter: Counter[str] = Counter()
    accepted_idx = np.where(accept)[0]
    for idx in accepted_idx:
        endpoint_counter[f"current::{current['fingers'][pairs['left'][idx]]}"] += 1
        endpoint_counter[f"db1::{db1['fingers'][pairs['right'][idx]]}"] += 1
    top_idx = sorted(range(len(score)), key=lambda i: (bool(accept[i]), float(score[i])), reverse=True)[:300]
    rows: list[dict[str, Any]] = []
    for idx in top_idx:
        li = int(pairs["left"][idx])
        ri = int(pairs["right"][idx])
        rows.append(
            {
                "fold": int(bundle["fold"]),
                "pair_scope": "cross_current_db1",
                "pair_id": str(pairs["pair_id"][idx]),
                "left_finger": str(current["fingers"][li]),
                "right_finger": str(db1["fingers"][ri]),
                "left_source": "current",
                "right_source": "db1",
                "label": 0,
                "score_raw_block_ratio": float(score[idx]),
                "accepted": bool(accept[idx]),
                "endpoint_contribution": 2 if bool(accept[idx]) else 0,
            }
        )
    metric = W10B._metric_from_accept(pairs["labels"], accept)
    return rows, endpoint_counter, metric


def _rejected_genuine_endpoint_counts(bundle: dict[str, Any], split: str, score_payload: dict[str, Any], source_prefix: str) -> Counter[str]:
    pairs = bundle["pairs"][split]
    data = bundle["data"][split]
    labels = pairs["labels"]
    accepts = np.asarray(score_payload["accept"], dtype=np.bool_)
    rejected_idx = np.where((labels == 1) & (~accepts))[0]
    counter: Counter[str] = Counter()
    for idx in rejected_idx:
        counter[f"{source_prefix}::{data['fingers'][pairs['left'][idx]]}"] += 1
        counter[f"{source_prefix}::{data['fingers'][pairs['right'][idx]]}"] += 1
    return counter


def _combine_counter(counters: list[Counter[str]]) -> Counter[str]:
    out: Counter[str] = Counter()
    for counter in counters:
        out.update(counter)
    return out


def _endpoint_share(counter: Counter[str], top_n: int) -> float:
    total = sum(counter.values())
    if total <= 0:
        return 0.0
    return float(sum(v for _, v in counter.most_common(top_n)) / total)


def _build_error_audits(bundles: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    hard_rows: list[dict[str, Any]] = []
    domain_rows: list[dict[str, Any]] = []
    accepted_endpoint_counters: list[Counter[str]] = []
    rejected_endpoint_counters: list[Counter[str]] = []
    fold_gars: list[float] = []
    fold_fars: list[float] = []
    cross_fars: list[float] = []
    within_fars: list[float] = []
    for bundle in bundles:
        fold = int(bundle["fold"])
        current_score = W10B.score_split(bundle, "current_holdout")
        db1_score = W10B.score_split(bundle, "db1_holdout")
        current_rows, current_counter = _hard_negative_rows_for_split(bundle, "current_holdout", current_score, "current")
        db1_rows, db1_counter = _hard_negative_rows_for_split(bundle, "db1_holdout", db1_score, "db1")
        cross_rows, cross_counter, cross_metric = _cross_hard_negative_rows(bundle)
        hard_rows.extend(current_rows)
        hard_rows.extend(db1_rows)
        hard_rows.extend(cross_rows)
        accepted_endpoint_counters.extend([current_counter, db1_counter, cross_counter])
        rejected_endpoint_counters.append(_rejected_genuine_endpoint_counts(bundle, "current_holdout", current_score, "current"))
        rejected_endpoint_counters.append(_rejected_genuine_endpoint_counts(bundle, "db1_holdout", db1_score, "db1"))
        holdout_metric = W10B._combine_metrics([current_score["metric"], db1_score["metric"]])
        within_metric = W10B._combine_metrics([current_score["metric"], db1_score["metric"]])
        fold_gars.append(float(holdout_metric["gar"]))
        fold_fars.append(float(holdout_metric["far"]))
        cross_fars.append(float(cross_metric["far"]))
        within_fars.append(float(within_metric["far"]))
        enrichment = float(cross_metric["far"] / within_metric["far"]) if float(within_metric["far"]) > 0 else math.inf
        domain_rows.append(
            {
                "fold": fold,
                "holdout_GAR": holdout_metric["gar"],
                "holdout_FAR": holdout_metric["far"],
                "within_source_FAR": within_metric["far"],
                "cross_source_FAR": cross_metric["far"],
                "cross_source_accepted_impostor": cross_metric["accepted_impostor"],
                "cross_source_impostor_pairs": cross_metric["impostor_pairs"],
                "cross_source_hard_negative_enrichment": enrichment,
            }
        )
    accepted_counter = _combine_counter(accepted_endpoint_counters)
    rejected_counter = _combine_counter(rejected_endpoint_counters)
    identity_keys = sorted(set(accepted_counter) | set(rejected_counter))
    identity_rows: list[dict[str, Any]] = []
    accepted_total = sum(accepted_counter.values())
    rejected_total = sum(rejected_counter.values())
    for key in identity_keys:
        source, _, identity = key.partition("::")
        acc = int(accepted_counter.get(key, 0))
        rej = int(rejected_counter.get(key, 0))
        identity_rows.append(
            {
                "identity_key": key,
                "source": source,
                "identity": identity,
                "accepted_impostor_endpoint_count": acc,
                "rejected_genuine_endpoint_count": rej,
                "accepted_impostor_share": acc / max(accepted_total, 1),
                "rejected_genuine_share": rej / max(rejected_total, 1),
            }
        )
    identity_rows.sort(
        key=lambda r: (int(r["accepted_impostor_endpoint_count"]), int(r["rejected_genuine_endpoint_count"])),
        reverse=True,
    )
    top5_accepted_share = _endpoint_share(accepted_counter, 5)
    top10p_n = max(1, int(math.ceil(0.10 * max(len(identity_rows), 1))))
    top10p_rejected_share = _endpoint_share(rejected_counter, top10p_n)
    cross_mean = float(np.mean(cross_fars)) if cross_fars else math.nan
    within_mean = float(np.mean(within_fars)) if within_fars else math.nan
    summary = {
        "fold_gar_mean": float(np.mean(fold_gars)) if fold_gars else math.nan,
        "fold_gar_std": float(np.std(fold_gars)) if fold_gars else math.nan,
        "fold_far_mean": float(np.mean(fold_fars)) if fold_fars else math.nan,
        "fold_far_std": float(np.std(fold_fars)) if fold_fars else math.nan,
        "within_source_FAR_mean": within_mean,
        "cross_source_FAR_mean": cross_mean,
        "cross_source_hard_negative_enrichment": float(cross_mean / within_mean) if within_mean and within_mean > 0 else math.inf,
        "top5_accepted_impostor_endpoint_share": top5_accepted_share,
        "top10pct_rejected_genuine_endpoint_share": top10p_rejected_share,
        "accepted_impostor_endpoint_total": int(accepted_total),
        "rejected_genuine_endpoint_total": int(rejected_total),
    }
    return hard_rows, identity_rows, domain_rows, summary


def _decision(resources: dict[str, Any], source_audit: dict[str, Any], domain_summary: dict[str, Any]) -> dict[str, Any]:
    embedding_auc = float(source_audit["week9f_native_3fold"]["embedding_source_auc"])
    binary_auc = float(source_audit["week9f_native_3fold"]["binary_source_auc"])
    enrichment = float(domain_summary.get("cross_source_hard_negative_enrichment", math.nan))
    max_auc = max(embedding_auc, binary_auc)
    domain_drift_actionable = bool(max_auc > SOURCE_AUC_GATE or (math.isfinite(enrichment) and enrichment >= CROSS_SOURCE_ENRICHMENT_GATE))
    hard_negative_cluster = bool(float(domain_summary.get("top5_accepted_impostor_endpoint_share", 0.0)) >= TOP5_ACCEPTED_ENDPOINT_SHARE_GATE)
    identity_tail_cluster = bool(float(domain_summary.get("top10pct_rejected_genuine_endpoint_share", 0.0)) >= TOP10P_REJECTED_ENDPOINT_SHARE_GATE)
    fold_variance_warning = bool(
        float(domain_summary.get("fold_gar_std", 0.0)) > GAR_STD_WARNING
        or float(domain_summary.get("fold_far_std", 0.0)) > FAR_STD_WARNING
    )
    recommended = {
        "hard_negative_mining": bool(hard_negative_cluster or (math.isfinite(enrichment) and enrichment >= CROSS_SOURCE_ENRICHMENT_GATE)),
        "source_balanced_sampler": domain_drift_actionable,
        "source_consistency_loss": bool(domain_drift_actionable and max_auc > SOURCE_AUC_GATE),
        "quality_filtering": identity_tail_cluster,
        "tail_identity_weighting": bool(identity_tail_cluster and fold_variance_warning),
    }
    allow_week10e = bool(not resources.get("blocking_issue"))
    payload = {
        "phase": "week10c_hard_negative_domain_drift_audit",
        "training_run": False,
        "backbone_training": False,
        "DB2_accessed": False,
        "DB1_final_used_for_training": False,
        "DB1_final_used_for_selection": False,
        "old_directories_modified": False,
        "external_download": False,
        "candidate_selection_split": "week9f_native_identity_disjoint_cv_holdout",
        "week9i_expanded_5fold_role": "supplemental_diagnostic_only",
        "embedding_source_auc": embedding_auc,
        "binary_source_auc": binary_auc,
        "cross_source_hard_negative_enrichment": enrichment,
        "domain_drift_actionable": domain_drift_actionable,
        "hard_negative_cluster": hard_negative_cluster,
        "identity_tail_cluster": identity_tail_cluster,
        "fold_variance_warning": fold_variance_warning,
        "recommended_week11_modules": recommended,
        "allow_week10e_spec": allow_week10e,
        "allow_week10e_spec_reason": "resource_and_reconstruction_gates_passed" if allow_week10e else "resource_or_reconstruction_gate_failed",
        "candidate_ready_for_freeze": False,
        "candidate_ready_for_db2": False,
        "DB2_ready_claim": False,
        "py_compile_passed": None,
    }
    _write_json(RESULTS / "week10c_decision.json", payload)
    return payload


def _write_report(resources: dict[str, Any], source_audit: dict[str, Any], domain_summary: dict[str, Any], hard_rows: list[dict[str, Any]], identity_rows: list[dict[str, Any]], decision: dict[str, Any]) -> None:
    top_hard = sorted(hard_rows, key=lambda r: (bool(r["accepted"]), float(r["score_raw_block_ratio"])), reverse=True)[:10]
    top_identity = identity_rows[:10]
    lines = [
        "# Week10C Hard-Negative / Domain Drift Audit Report",
        "",
        "## Scope / Safety",
        f"- training_run: {resources.get('training_run')}",
        f"- DB2_accessed: {resources.get('DB2_accessed')}",
        f"- DB1_final_used_for_training: {resources.get('DB1_final_used_for_training')}",
        f"- DB1_final_used_for_selection: {resources.get('DB1_final_used_for_selection')}",
        f"- old_directories_modified: {resources.get('old_directories_modified')}",
        f"- protocol: Week9F native 3-fold; Week9I expanded 5-fold supplemental only",
        "",
        "## Source Classifier",
        f"- embedding_source_auc: {_fmt(decision.get('embedding_source_auc'))}",
        f"- binary_source_auc: {_fmt(decision.get('binary_source_auc'))}",
        f"- Week9I supplemental embedding_source_auc_mean: {_fmt(source_audit.get('week9i_expanded_5fold_supplemental', {}).get('embedding_source_auc_mean'))}",
        "",
        "## Domain / Error Summary",
        f"- cross_source_hard_negative_enrichment: {_fmt(domain_summary.get('cross_source_hard_negative_enrichment'))}",
        f"- fold GAR std: {_fmt(domain_summary.get('fold_gar_std'))}",
        f"- fold FAR std: {_fmt(domain_summary.get('fold_far_std'))}",
        f"- top5 accepted-impostor endpoint share: {_fmt(domain_summary.get('top5_accepted_impostor_endpoint_share'))}",
        f"- top10pct rejected-genuine endpoint share: {_fmt(domain_summary.get('top10pct_rejected_genuine_endpoint_share'))}",
        "",
        "## Top Hard-Negative Rows",
        "| fold | scope | accepted | score | left | right |",
        "| ---: | --- | --- | ---: | --- | --- |",
    ]
    for row in top_hard:
        lines.append(
            f"| {row['fold']} | {row['pair_scope']} | {row['accepted']} | {_fmt(row['score_raw_block_ratio'])} | {row['left_finger']} | {row['right_finger']} |"
        )
    lines.extend(["", "## Top Identity Error Rows", "| identity | accepted endpoints | rejected endpoints |", "| --- | ---: | ---: |"])
    for row in top_identity:
        lines.append(
            f"| {row['identity_key']} | {row['accepted_impostor_endpoint_count']} | {row['rejected_genuine_endpoint_count']} |"
        )
    lines.extend(
        [
            "",
            "## Decision",
            f"- domain_drift_actionable: {decision.get('domain_drift_actionable')}",
            f"- hard_negative_cluster: {decision.get('hard_negative_cluster')}",
            f"- identity_tail_cluster: {decision.get('identity_tail_cluster')}",
            f"- fold_variance_warning: {decision.get('fold_variance_warning')}",
            f"- recommended_week11_modules: `{json.dumps(decision.get('recommended_week11_modules'), sort_keys=True)}`",
            f"- allow_week10e_spec: {decision.get('allow_week10e_spec')}",
            "",
            "- DB1 final is not used for selection; no DB2 access, training, freeze, or DB2-ready claim is made.",
        ]
    )
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "week10c_hard_negative_domain_drift_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run() -> dict[str, Any]:
    RESULTS.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    resources = audit_resources()
    bundles = [W10B.build_week9f_replay_bundle(fold) for fold in range(FOLDS)]
    source_audit = _source_classifier_audit(bundles)
    hard_rows, identity_rows, domain_rows, domain_summary = _build_error_audits(bundles)
    _write_csv(RESULTS / "hard_negative_pairs.csv", hard_rows)
    _write_csv(RESULTS / "per_identity_error_map.csv", identity_rows)
    _write_csv(RESULTS / "domain_drift_summary.csv", domain_rows + [{"fold": "summary", **domain_summary}])
    decision = _decision(resources, source_audit, domain_summary)
    _write_report(resources, source_audit, domain_summary, hard_rows, identity_rows, decision)
    return decision


def main() -> None:
    decision = run()
    print(
        json.dumps(
            {
                "phase": decision["phase"],
                "embedding_source_auc": decision["embedding_source_auc"],
                "binary_source_auc": decision["binary_source_auc"],
                "domain_drift_actionable": decision["domain_drift_actionable"],
                "hard_negative_cluster": decision["hard_negative_cluster"],
                "identity_tail_cluster": decision["identity_tail_cluster"],
                "allow_week10e_spec": decision["allow_week10e_spec"],
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()


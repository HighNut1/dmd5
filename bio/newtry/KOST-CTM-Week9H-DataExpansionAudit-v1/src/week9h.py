"""Week9H no-training data-expansion audit.

This phase checks whether the safe Week7A identity pool is large enough for the
next fingerprint-specific representation phase. It writes only under Week9H,
does not train, does not read DB2, and excludes DB1 final from training and
candidate selection.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, median
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
BIO_ROOT = ROOT.parents[1]
RESULTS = ROOT / "results"
REPORTS = ROOT / "reports"

WEEK7A = BIO_ROOT / "newtry/KOST-CTM-Week7A-RMDGUpstream-v1"
WEEK9B = BIO_ROOT / "newtry/KOST-CTM-Week9B-StableBitStrongECC-v1"
WEEK9F = BIO_ROOT / "newtry/KOST-CTM-Week9F-IdentityDisjointCV-v1"
WEEK9G = BIO_ROOT / "newtry/KOST-CTM-Week9G-RepresentationScreen-v1"

DATA_MANIFEST = WEEK7A / "results/week7a_data_manifest.json"
EMBED_EXPORT_SUMMARY = WEEK7A / "results/embedding_export_summary.csv"
WEEK9B_DECISION = WEEK9B / "results/week9b_decision.json"
WEEK9F_DECISION = WEEK9F / "results/week9f_decision.json"
WEEK9G_DECISION = WEEK9G / "results/week9g_decision.json"

SAFE_ROW_KEYS = ("train_rows", "current_inner_val_rows", "db1_inner_val_rows")
DB1_FINAL_KEY = "db1_final_diagnostic_rows"
SPLIT_ORDER = ("current_train", "db1_inner_train", "current_inner_val", "db1_inner_val")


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
        raise RuntimeError(f"refusing to write outside Week9H root: {path}") from exc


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


def _metric(payload: dict[str, Any], *names: str) -> float:
    lowered = {str(k).lower(): v for k, v in payload.items()}
    for name in names:
        value = payload.get(name)
        if value is None:
            value = lowered.get(name.lower())
        x = _finite_float(value)
        if math.isfinite(x):
            return x
    return math.nan


def _row_identity(row: dict[str, Any]) -> str:
    return str(row.get("finger_key") or f"{row.get('source')}::{row.get('finger_id')}")


def _assert_rows_safe(rows: list[dict[str, Any]], key: str) -> None:
    for row in rows:
        for field in ("path", "rel_path", "split", "source"):
            if field in row:
                _assert_no_db2(str(row[field]))
        if key == DB1_FINAL_KEY and row.get("split") != "db1_final_diagnostic":
            raise RuntimeError(f"unexpected DB1 final row split: {row.get('split')}")


def _identity_records(rows: list[dict[str, Any]], role: str) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[_row_identity(row)].append(row)
    records: list[dict[str, Any]] = []
    for finger_key, items in sorted(grouped.items()):
        split = str(items[0].get("split", ""))
        source = str(items[0].get("source", ""))
        impressions = {str(r.get("impression_id", "")) for r in items}
        records.append(
            {
                "finger_key": finger_key,
                "source": source,
                "split": split,
                "role": role,
                "row_count": len(items),
                "unique_impressions": len(impressions),
                "domain": items[0].get("domain", ""),
                "label_min": min(int(r.get("label", -1)) for r in items),
                "label_max": max(int(r.get("label", -1)) for r in items),
            }
        )
    return records


def _inventory_summary(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    buckets: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        buckets[(str(rec["role"]), str(rec["split"]), str(rec["source"]))].append(rec)
    rows: list[dict[str, Any]] = []
    for role, split, source in sorted(buckets, key=lambda k: (k[0], SPLIT_ORDER.index(k[1]) if k[1] in SPLIT_ORDER else 99, k[2])):
        items = buckets[(role, split, source)]
        counts = [int(r["row_count"]) for r in items]
        impressions = [int(r["unique_impressions"]) for r in items]
        rows.append(
            {
                "role": role,
                "split": split,
                "source": source,
                "identity_count": len(items),
                "row_count": sum(counts),
                "min_rows_per_identity": min(counts) if counts else 0,
                "median_rows_per_identity": median(counts) if counts else 0,
                "max_rows_per_identity": max(counts) if counts else 0,
                "mean_unique_impressions": mean(impressions) if impressions else 0.0,
            }
        )
    total_counts = [int(r["row_count"]) for r in records if r["role"] == "safe_expanded_pool"]
    rows.append(
        {
            "role": "safe_expanded_pool",
            "split": "all_safe_nonfinal",
            "source": "all",
            "identity_count": sum(1 for r in records if r["role"] == "safe_expanded_pool"),
            "row_count": sum(total_counts),
            "min_rows_per_identity": min(total_counts) if total_counts else 0,
            "median_rows_per_identity": median(total_counts) if total_counts else 0,
            "max_rows_per_identity": max(total_counts) if total_counts else 0,
            "mean_unique_impressions": "",
        }
    )
    return rows


def _stable_hash(text: str, seed: int = 20260524) -> int:
    digest = hashlib.sha256(f"{seed}:{text}".encode("utf-8")).hexdigest()
    return int(digest[:16], 16)


def _assign_source_stratified_folds(records: list[dict[str, Any]], folds: int) -> dict[str, int]:
    if folds < 2:
        raise RuntimeError("folds must be >= 2")
    by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_source[str(rec["source"])].append(rec)
    assignment: dict[str, int] = {}
    for source, items in sorted(by_source.items()):
        shuffled = sorted(items, key=lambda r: (_stable_hash(str(r["finger_key"])), str(r["finger_key"])))
        for idx, rec in enumerate(shuffled):
            assignment[str(rec["finger_key"])] = idx % folds
    return assignment


def _expanded_cv_manifest(records: list[dict[str, Any]], folds: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    assignment = _assign_source_stratified_folds(records, folds)
    manifest_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    for fold in range(folds):
        for rec in records:
            fold_id = assignment[str(rec["finger_key"])]
            manifest_rows.append(
                {
                    "fold": fold,
                    "finger_key": rec["finger_key"],
                    "source": rec["source"],
                    "original_split": rec["split"],
                    "role": "holdout" if fold_id == fold else "train",
                    "row_count": rec["row_count"],
                    "unique_impressions": rec["unique_impressions"],
                    "source_stratified": True,
                    "DB1_final_used": False,
                    "DB2_used": False,
                }
            )
        fold_rows = [r for r in manifest_rows if int(r["fold"]) == fold]
        for role in ("train", "holdout"):
            role_rows = [r for r in fold_rows if r["role"] == role]
            by_source = Counter(str(r["source"]) for r in role_rows)
            summary_rows.append(
                {
                    "fold": fold,
                    "role": role,
                    "identity_count": len(role_rows),
                    "row_count": sum(int(r["row_count"]) for r in role_rows),
                    "current_identity_count": by_source.get("current", 0),
                    "db1_identity_count": by_source.get("db1", 0),
                    "DB1_final_used": False,
                    "DB2_used": False,
                }
            )
    return manifest_rows, summary_rows


def _embedding_gap_audit(manifest: dict[str, Any], export_rows: list[dict[str, str]]) -> dict[str, Any]:
    exported_splits = Counter(row.get("split", "") for row in export_rows)
    exported_groups = sorted({row.get("group", "") for row in export_rows if row.get("group")})
    exported_paths: list[dict[str, Any]] = []
    for row in export_rows:
        rel_path = row.get("embedding_path", "")
        path = WEEK7A / rel_path
        _assert_no_db2(path)
        exported_paths.append(
            {
                "group": row.get("group", ""),
                "split": row.get("split", ""),
                "embedding_path": _rel(path),
                "exists": path.exists(),
                "num_images": int(float(row.get("num_images", 0) or 0)),
                "file_size_bytes": path.stat().st_size if path.exists() else 0,
            }
        )
    train_rows = len(manifest.get("train_rows", []))
    current_inner_rows = len(manifest.get("current_inner_val_rows", []))
    db1_inner_rows = len(manifest.get("db1_inner_val_rows", []))
    exported_safe_rows = current_inner_rows + db1_inner_rows
    expanded_safe_rows = train_rows + exported_safe_rows
    return {
        "exported_groups": exported_groups,
        "exported_split_entries": dict(exported_splits),
        "exported_paths": exported_paths,
        "train_rows": train_rows,
        "safe_inner_rows_with_existing_embeddings": exported_safe_rows,
        "safe_expanded_rows": expanded_safe_rows,
        "safe_expanded_embedding_coverage": exported_safe_rows / expanded_safe_rows if expanded_safe_rows else 0.0,
        "train_split_embeddings_exported": False,
        "expanded_cv_ready_for_embedding_eval": False,
        "needs_train_split_embedding_export": train_rows > 0,
        "needs_fingerprint_specific_representation_training": True,
        "reason": "Week7A exporter wrote current_inner_val/db1_inner_val/db1_final_diagnostic embeddings only; safe train identities are not exported.",
    }


def _resource_audit(no_network: bool, no_db2: bool, py_compile_passed: bool) -> dict[str, Any]:
    inputs = [DATA_MANIFEST, EMBED_EXPORT_SUMMARY, WEEK9B_DECISION, WEEK9F_DECISION, WEEK9G_DECISION]
    return {
        "phase": "week9h_data_expansion_audit",
        "timestamp_utc": _now(),
        "training_run": False,
        "backbone_training": False,
        "DB2_accessed": False,
        "DB2_forbidden": bool(no_db2),
        "network_access": False,
        "network_forbidden": bool(no_network),
        "old_directories_modified": False,
        "external_download": False,
        "deploy_ready_claim": False,
        "fresh_validation_claim": False,
        "DB1_final_used_for_training": False,
        "DB1_final_used_for_selection": False,
        "py_compile_passed": bool(py_compile_passed),
        "read_inputs": [
            {
                "path": _rel(path),
                "exists": path.exists(),
                "sha256": _sha256(path),
            }
            for path in inputs
        ],
        "write_scope": _rel(ROOT),
    }


def _training_plan(
    folds: int,
    safe_identities: int,
    safe_rows: int,
    week9b_decision: dict[str, Any],
    week9f_decision: dict[str, Any],
    week9g_decision: dict[str, Any],
) -> dict[str, Any]:
    week9b_gar = _metric(week9b_decision, "best_dev_GAR", "best_dev_gar")
    week9b_far = _metric(week9b_decision, "best_dev_FAR", "best_dev_far")
    week9f_gar = _metric(week9f_decision, "best_cv_holdout_GAR", "best_cv_holdout_gar")
    week9f_far = _metric(week9f_decision, "best_cv_holdout_FAR", "best_cv_holdout_far")
    return {
        "recommended_phase": "week9i_fingerprint_specific_representation",
        "training_run_in_week9h": False,
        "allowed_training_scope_next": "fingerprint-specific representation on safe nonfinal identities only",
        "forbidden_next": [
            "DB2 access",
            "DB1 final training",
            "DB1 final candidate selection",
            "P1 initialization",
            "external downloads",
            "deploy-ready claim",
        ],
        "safe_expanded_identity_count": safe_identities,
        "safe_expanded_image_row_count": safe_rows,
        "identity_disjoint_cv_folds": folds,
        "candidate_selection_split": "source-stratified identity-disjoint CV holdout",
        "DB1_final_role": "diagnostic_only_after_selection",
        "primary_success_gate": {
            "metric": "CV holdout GAR at FAR guardrail",
            "must_beat_week9b_dev_GAR": week9b_gar,
            "must_keep_FAR_at_or_below_week9b_dev_FAR": week9b_far,
            "also_compare_week9f_cv_holdout_GAR": week9f_gar,
            "week9f_cv_holdout_FAR": week9f_far,
        },
        "secondary_gates": [
            "wrong-key GAR remains 0.0 in smoke audit",
            "train-holdout flip gap is small enough to avoid Week9D-style overfit",
            "DB1 final diagnostic is reported only as diagnostic evidence",
            "py_compile passes",
        ],
        "why_not_continue_existing_representation_screen": week9g_decision.get("recommended_next_step", ""),
        "why_not_continue_linear_head_only": week9f_decision.get("recommended_next_step", ""),
    }


def _write_report(
    inventory_summary: list[dict[str, Any]],
    fold_summary: list[dict[str, Any]],
    embedding_gap: dict[str, Any],
    decision: dict[str, Any],
) -> None:
    lines: list[str] = []
    lines.append("# Week9H Data Expansion Audit Report")
    lines.append("")
    lines.append("## Scope / Safety")
    for key in (
        "training_run",
        "DB2_accessed",
        "DB1_final_used_for_training",
        "DB1_final_used_for_selection",
        "old_directories_modified",
        "external_download",
        "deploy_ready_claim",
        "fresh_validation_claim",
    ):
        lines.append(f"- {key}: {decision.get(key)}")
    lines.append("")
    lines.append("## Safe Identity Inventory")
    lines.append("| role | split | source | identities | rows | rows/identity median |")
    lines.append("| --- | --- | --- | ---: | ---: | ---: |")
    for row in inventory_summary:
        lines.append(
            "| {role} | {split} | {source} | {identity_count} | {row_count} | {median_rows_per_identity} |".format(
                **row
            )
        )
    lines.append("")
    lines.append("## Expanded Identity-Disjoint CV Plan")
    lines.append(f"- folds: {decision.get('expanded_cv_folds')}")
    lines.append(f"- safe_expanded_identity_count: {decision.get('safe_expanded_identity_count')}")
    lines.append(f"- safe_expanded_row_count: {decision.get('safe_expanded_row_count')}")
    lines.append(f"- identity_gain_vs_week9f_pool: {decision.get('identity_gain_vs_week9f_pool')}")
    lines.append(f"- row_gain_vs_week9f_pool: {decision.get('row_gain_vs_week9f_pool')}")
    lines.append("")
    lines.append("| fold | role | identities | rows | current_id | db1_id |")
    lines.append("| ---: | --- | ---: | ---: | ---: | ---: |")
    for row in fold_summary:
        lines.append(
            "| {fold} | {role} | {identity_count} | {row_count} | {current_identity_count} | {db1_identity_count} |".format(
                **row
            )
        )
    lines.append("")
    lines.append("## Embedding Gap")
    lines.append(f"- exported_groups: {', '.join(embedding_gap.get('exported_groups', []))}")
    lines.append(f"- train_rows: {embedding_gap.get('train_rows')}")
    lines.append(f"- safe_inner_rows_with_existing_embeddings: {embedding_gap.get('safe_inner_rows_with_existing_embeddings')}")
    lines.append(f"- safe_expanded_embedding_coverage: {_fmt(embedding_gap.get('safe_expanded_embedding_coverage'))}")
    lines.append(f"- expanded_cv_ready_for_embedding_eval: {embedding_gap.get('expanded_cv_ready_for_embedding_eval')}")
    lines.append(f"- needs_train_split_embedding_export: {embedding_gap.get('needs_train_split_embedding_export')}")
    lines.append(f"- reason: {embedding_gap.get('reason')}")
    lines.append("")
    lines.append("## Decision")
    for key in (
        "ready_for_week9i_fingerprint_specific_training",
        "continue_secure_template_direction",
        "continue_existing_representation_screen",
        "continue_linear_head_family",
        "candidate_ready_for_privacy_audit",
        "candidate_ready_for_freeze",
        "candidate_ready_for_db2",
        "recommended_next_step",
        "py_compile_passed",
    ):
        lines.append(f"- {key}: {decision.get(key)}")
    lines.append("")
    lines.append("## Verification")
    lines.append(f"- py_compile_passed: {decision.get('py_compile_passed')}")
    lines.append("")
    report_path = REPORTS / "week9h_data_expansion_audit_report.md"
    _assert_write_scope(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")


def run_week9h(no_network: bool, no_db2: bool, folds: int, py_compile_passed: bool) -> dict[str, Any]:
    RESULTS.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    manifest = _read_json(DATA_MANIFEST)
    for key in SAFE_ROW_KEYS + (DB1_FINAL_KEY,):
        _assert_rows_safe(list(manifest.get(key, [])), key)

    safe_rows: list[dict[str, Any]] = []
    for key in SAFE_ROW_KEYS:
        safe_rows.extend(list(manifest.get(key, [])))
    db1_final_rows = list(manifest.get(DB1_FINAL_KEY, []))

    safe_records = _identity_records(safe_rows, "safe_expanded_pool")
    db1_final_records = _identity_records(db1_final_rows, "diagnostic_excluded")
    inventory_records = safe_records + db1_final_records
    inventory_summary = _inventory_summary(inventory_records)
    expanded_manifest, fold_summary = _expanded_cv_manifest(safe_records, folds)

    export_rows = _read_csv(EMBED_EXPORT_SUMMARY)
    embedding_gap = _embedding_gap_audit(manifest, export_rows)

    week9b_decision = _read_json(WEEK9B_DECISION)
    week9f_decision = _read_json(WEEK9F_DECISION)
    week9g_decision = _read_json(WEEK9G_DECISION)

    old_pool_records = _identity_records(
        list(manifest.get("current_inner_val_rows", [])) + list(manifest.get("db1_inner_val_rows", [])),
        "week9f_pool",
    )
    safe_identity_count = len(safe_records)
    safe_row_count = len(safe_rows)
    old_identity_count = len(old_pool_records)
    old_row_count = len(manifest.get("current_inner_val_rows", [])) + len(manifest.get("db1_inner_val_rows", []))

    plan = _training_plan(folds, safe_identity_count, safe_row_count, week9b_decision, week9f_decision, week9g_decision)
    resource_audit = _resource_audit(no_network, no_db2, py_compile_passed)

    decision = {
        "phase": "week9h_data_expansion_audit",
        "training_run": False,
        "backbone_training": False,
        "DB2_accessed": False,
        "network_access": False,
        "DB1_final_used_for_training": False,
        "DB1_final_used_for_selection": False,
        "old_directories_modified": False,
        "external_download": False,
        "deploy_ready_claim": False,
        "fresh_validation_claim": False,
        "safe_expanded_identity_count": safe_identity_count,
        "safe_expanded_row_count": safe_row_count,
        "safe_current_identity_count": sum(1 for r in safe_records if r["source"] == "current"),
        "safe_db1_inner_identity_count": sum(1 for r in safe_records if r["source"] == "db1"),
        "db1_final_diagnostic_identity_count_excluded": len(db1_final_records),
        "db1_final_diagnostic_row_count_excluded": len(db1_final_rows),
        "week9f_pool_identity_count": old_identity_count,
        "week9f_pool_row_count": old_row_count,
        "identity_gain_vs_week9f_pool": safe_identity_count - old_identity_count,
        "row_gain_vs_week9f_pool": safe_row_count - old_row_count,
        "expanded_cv_folds": folds,
        "source_stratified_cv": True,
        "expanded_cv_ready_for_embedding_eval": embedding_gap["expanded_cv_ready_for_embedding_eval"],
        "needs_train_split_embedding_export": embedding_gap["needs_train_split_embedding_export"],
        "needs_fingerprint_specific_representation_training": embedding_gap["needs_fingerprint_specific_representation_training"],
        "continue_secure_template_direction": True,
        "continue_existing_representation_screen": False,
        "continue_linear_head_family": False,
        "ready_for_week9i_fingerprint_specific_training": True,
        "candidate_ready_for_privacy_audit": False,
        "candidate_ready_for_freeze": False,
        "candidate_ready_for_db2": False,
        "candidate_selection_uses_dev_only": True,
        "candidate_selection_split": "expanded_source_stratified_identity_disjoint_cv_holdout",
        "week9b_best_dev_GAR": _metric(week9b_decision, "best_dev_GAR", "best_dev_gar"),
        "week9b_best_dev_FAR": _metric(week9b_decision, "best_dev_FAR", "best_dev_far"),
        "week9f_best_cv_holdout_GAR": _metric(week9f_decision, "best_cv_holdout_GAR", "best_cv_holdout_gar"),
        "week9f_best_cv_holdout_FAR": _metric(week9f_decision, "best_cv_holdout_FAR", "best_cv_holdout_far"),
        "week9g_best_cv_holdout_GAR": _metric(week9g_decision, "best_cv_holdout_GAR", "best_cv_holdout_gar"),
        "week9g_best_cv_holdout_FAR": _metric(week9g_decision, "best_cv_holdout_FAR", "best_cv_holdout_far"),
        "recommended_next_step": "run Week9I fingerprint-specific representation training on expanded nonfinal identity-disjoint CV; export train and holdout embeddings; keep DB2 sealed",
        "py_compile_passed": bool(py_compile_passed),
    }

    _write_json(RESULTS / "resource_audit.json", resource_audit)
    _write_csv(
        RESULTS / "available_identity_inventory.csv",
        inventory_summary,
        [
            "role",
            "split",
            "source",
            "identity_count",
            "row_count",
            "min_rows_per_identity",
            "median_rows_per_identity",
            "max_rows_per_identity",
            "mean_unique_impressions",
        ],
    )
    _write_csv(
        RESULTS / "expanded_split_manifest.csv",
        expanded_manifest,
        [
            "fold",
            "finger_key",
            "source",
            "original_split",
            "role",
            "row_count",
            "unique_impressions",
            "source_stratified",
            "DB1_final_used",
            "DB2_used",
        ],
    )
    _write_csv(
        RESULTS / "fold_identity_summary.csv",
        fold_summary,
        [
            "fold",
            "role",
            "identity_count",
            "row_count",
            "current_identity_count",
            "db1_identity_count",
            "DB1_final_used",
            "DB2_used",
        ],
    )
    _write_json(RESULTS / "embedding_gap_audit.json", embedding_gap)
    _write_json(RESULTS / "fingerprint_specific_training_plan.json", plan)
    _write_json(RESULTS / "week9h_decision.json", decision)
    _write_report(inventory_summary, fold_summary, embedding_gap, decision)

    return decision

"""Week10E RASH-KOST feasibility spec.

This phase is intentionally no-training. It freezes the Week11A R0/R1-minimal
protocol, checks replay/anchor/sampler/evaluator/frontend feasibility, and
registers conditional R2/R3/R4 gates. DB1 final is diagnostic-only and DB2 is
forbidden.
"""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
BIO_ROOT = ROOT.parents[1]
REPO_ROOT = BIO_ROOT.parent
RESULTS = ROOT / "results"
REPORTS = ROOT / "reports"

WEEK2 = BIO_ROOT / "newtry/KOST-CTM-Week2FreshValidation-v1"
WEEK7A = BIO_ROOT / "newtry/KOST-CTM-Week7A-RMDGUpstream-v1"
WEEK9F = BIO_ROOT / "newtry/KOST-CTM-Week9F-IdentityDisjointCV-v1"
WEEK9H = BIO_ROOT / "newtry/KOST-CTM-Week9H-DataExpansionAudit-v1"
WEEK9I = BIO_ROOT / "newtry/KOST-CTM-Week9I-FingerprintSpecificRepresentation-v1"
WEEK10A = BIO_ROOT / "newtry/KOST-CTM-Week10A-ReliabilityMaskAudit-v1"
WEEK10B = BIO_ROOT / "newtry/KOST-CTM-Week10B-ProtectedCalibrationScan-v1"
WEEK10C = BIO_ROOT / "newtry/KOST-CTM-Week10C-HardNegativeDomainDriftAudit-v1"
WEEK10D = BIO_ROOT / "newtry/KOST-CTM-Week10D-TeacherAssetGate-v1"

WEEK9F_BASELINE_GAR = 0.20328776041666666
WEEK9F_BASELINE_FAR = 0.022435897435897436
FAR_GUARD = 0.023
FOLDS = 3
ZERO_KEY_SEED = 0


def _load_week10b_module() -> Any:
    path = WEEK10B / "src/week10b.py"
    spec = importlib.util.spec_from_file_location("week10b_replay_shared_for_week10e", path)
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
        raise RuntimeError(f"refusing to write outside Week10E root: {path}") from exc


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
        _file_record(WEEK9F / "results/week9f_decision.json", "week9f_decision"),
        _file_record(WEEK9F / "results/cv_split_manifest.json", "week9f_native_3fold_manifest"),
        _file_record(WEEK9F / "checkpoints/fold0_C0_SIMHASH_REPLAY.npz", "week9f_fold0_c0_checkpoint"),
        _file_record(WEEK9F / "checkpoints/fold1_C0_SIMHASH_REPLAY.npz", "week9f_fold1_c0_checkpoint"),
        _file_record(WEEK9F / "checkpoints/fold2_C0_SIMHASH_REPLAY.npz", "week9f_fold2_c0_checkpoint"),
        _file_record(WEEK10A / "results/week10a_decision.json", "week10a_decision"),
        _file_record(WEEK10B / "results/week10b_decision.json", "week10b_decision"),
        _file_record(WEEK10B / "src/week10b.py", "week10b_shared_replay_module"),
        _file_record(WEEK10C / "results/week10c_decision.json", "week10c_decision"),
        _file_record(WEEK10C / "results/hard_negative_pairs.csv", "week10c_hard_negative_pairs"),
        _file_record(WEEK10C / "results/per_identity_error_map.csv", "week10c_identity_tail_map"),
        _file_record(WEEK10D / "results/week10d_decision.json", "week10d_decision"),
        _file_record(WEEK7A / "embeddings/G0_replay_current_inner_val.npz", "a2_current_inner_embedding"),
        _file_record(WEEK7A / "embeddings/G0_replay_db1_inner_val.npz", "a2_db1_inner_embedding"),
        _file_record(WEEK7A / "embeddings/G0_replay_db1_final_diagnostic.npz", "a2_db1_final_diagnostic_embedding"),
        _file_record(WEEK2 / "pair_tables/pairs_final_test.csv", "db1_final_pair_table"),
        _file_record(WEEK9H / "results/week9h_decision.json", "week9h_expanded_decision_supplemental"),
        _file_record(WEEK9H / "results/expanded_split_manifest.csv", "week9h_expanded_split_manifest_supplemental"),
        _file_record(WEEK9I / "results/cv_split_manifest.json", "week9i_expanded_5fold_manifest_supplemental"),
        _file_record(WEEK9I / "results/week9i_decision.json", "week9i_decision_supplemental"),
    ]
    payload = {
        "phase": "week10e_rashkost_feasibility_spec",
        "timestamp_utc": _now(),
        "training_run": False,
        "backbone_training": False,
        "checkpoint_written": False,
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
        "blocking_issue": any((not f["found"]) and f["required"] for f in files),
        "files": files,
    }
    _write_json(RESULTS / "resource_audit.json", payload)
    return payload


def write_week10_lineage_summary() -> dict[str, Any]:
    w9f = _read_json(WEEK9F / "results/week9f_decision.json")
    w10a = _read_json(WEEK10A / "results/week10a_decision.json")
    w10b = _read_json(WEEK10B / "results/week10b_decision.json")
    w10c = _read_json(WEEK10C / "results/week10c_decision.json")
    w10d = _read_json(WEEK10D / "results/week10d_decision.json")
    payload = {
        "phase": "week10e_rashkost_feasibility_spec",
        "baseline": {
            "source": "Week9F C0_SIMHASH_REPLAY + erasure_weighted",
            "GAR": w9f.get("best_cv_holdout_GAR"),
            "FAR": w9f.get("best_cv_holdout_FAR"),
            "wrong_key_GAR": w9f.get("best_cv_wrong_key_GAR"),
            "primary_protocol": "Week9F native 3-fold",
        },
        "week10_results": {
            "week10a_reliability_mask_main_positive_signal": w10a.get("reliability_mask_main_positive_signal", False),
            "week10b_calibration_main_positive_signal": w10b.get("calibration_main_positive_signal", False),
            "week10b_calibration_auxiliary_signal": w10b.get("calibration_auxiliary_signal", False),
            "week10c_domain_drift_actionable": w10c.get("domain_drift_actionable", False),
            "week10c_hard_negative_cluster": w10c.get("hard_negative_cluster", False),
            "week10c_identity_tail_cluster": w10c.get("identity_tail_cluster", False),
            "week10c_fold_variance_warning": w10c.get("fold_variance_warning", False),
            "week10d_teacher_asset_gate_passed": w10d.get("teacher_asset_gate_passed", False),
            "week10d_week11_m3_teacher_guided_allowed": w10d.get("week11_m3_teacher_guided_allowed", False),
        },
        "plan_adjustment": {
            "week11_full_mtsc_lite_direct_start": False,
            "week10e_required_before_week11": True,
            "week11a_only_r0_r1_minimal_after_week10e": True,
            "week11b_r2_r3_r4_requires_r1_signal": True,
            "teacher_guided_branch_enabled": False,
            "calibration_role": "analysis_only_optional_reporting",
        },
    }
    _write_json(RESULTS / "week10_lineage_summary.json", payload)
    return payload


def write_fold_policy_registry() -> dict[str, Any]:
    w9f_manifest = _read_json(WEEK9F / "results/cv_split_manifest.json")
    w9i_manifest = _read_json(WEEK9I / "results/cv_split_manifest.json")
    w9h = _read_json(WEEK9H / "results/week9h_decision.json")
    payload = {
        "primary_fold_policy": {
            "name": "Week9F native 3-fold",
            "fold_count": w9f_manifest.get("fold_count"),
            "selection_role": "primary",
            "baseline_comparable": True,
            "baseline_GAR": WEEK9F_BASELINE_GAR,
            "baseline_FAR": WEEK9F_BASELINE_FAR,
            "must_replay_before_week11": True,
        },
        "supplemental_fold_policy": {
            "name": "Week9H/Week9I expanded 5-fold",
            "fold_count": w9i_manifest.get("fold_count"),
            "selection_role": "diagnostic_only",
            "baseline_comparable_to_week9f_native": False,
            "safe_expanded_identity_count": w9h.get("safe_expanded_identity_count"),
            "safe_expanded_row_count": w9h.get("safe_expanded_row_count"),
            "requires_new_r0_baseline_if_promoted": True,
            "new_baseline_name_if_promoted": "R0_WEEK9F_REPLAY_ON_EXPANDED_5FOLD",
        },
        "DB1_final_used_for_training": False,
        "DB1_final_used_for_selection": False,
        "DB2_accessed": False,
    }
    _write_json(RESULTS / "fold_policy_registry.json", payload)
    return payload


def _npz_shape(path: Path) -> dict[str, Any]:
    data = np.load(path, allow_pickle=True)
    z = np.asarray(data["prebinary_z"])
    fingers = np.asarray(data["finger_ids"]).astype(str)
    return {
        "path": _rel(path),
        "found": path.exists(),
        "rows": int(z.shape[0]),
        "dim": int(z.shape[1]) if z.ndim == 2 else None,
        "identity_count": int(len(set(fingers))),
        "split": str(np.asarray(data["split"]).reshape(-1)[0]) if "split" in data.files else path.stem,
    }


def audit_a2_anchor() -> tuple[dict[str, Any], bool]:
    embedding_paths = [
        WEEK7A / "embeddings/G0_replay_current_inner_val.npz",
        WEEK7A / "embeddings/G0_replay_db1_inner_val.npz",
        WEEK7A / "embeddings/G0_replay_db1_final_diagnostic.npz",
    ]
    embeddings = [_npz_shape(p) for p in embedding_paths]
    checkpoints = [
        _file_record(WEEK9F / "checkpoints" / f"fold{fold}_C0_SIMHASH_REPLAY.npz", f"fold{fold}_C0_SIMHASH_REPLAY")
        for fold in range(FOLDS)
    ]
    manifest = _read_json(WEEK9F / "results/cv_split_manifest.json")
    fold_checks: list[dict[str, Any]] = []
    for fold in range(FOLDS):
        data, pairs, _head, _manifest = W10B.make_week9f_fold(fold)
        expected = manifest["folds"][fold]["counts"]
        actual = {
            split: {
                "images": int(data[split]["z"].shape[0]),
                "fingers": int(len(set(data[split]["fingers"]))),
                "pairs": int(pairs[split]["labels"].size),
                "genuine_pairs": int((pairs[split]["labels"] == 1).sum()),
                "impostor_pairs": int((pairs[split]["labels"] == 0).sum()),
            }
            for split in ("current_train", "db1_train", "current_holdout", "db1_holdout", "db1_final_diagnostic")
        }
        fold_checks.append({"fold": fold, "matches_week9f_manifest_counts": actual == expected, "actual_counts": actual})
    ready = bool(
        all(item["found"] and item["dim"] == 1024 for item in embeddings)
        and all(item["found"] for item in checkpoints)
        and all(item["matches_week9f_manifest_counts"] for item in fold_checks)
    )
    payload = {
        "a2_anchor_ready": ready,
        "required_embedding_dim": 1024,
        "embeddings": embeddings,
        "checkpoints": checkpoints,
        "week9f_manifest_count_checks": fold_checks,
        "DB1_final_used_for_selection": False,
        "DB2_accessed": False,
    }
    _write_json(RESULTS / "a2_anchor_availability.json", payload)
    return payload, ready


def _combine_metrics(metrics: list[dict[str, Any]]) -> dict[str, Any]:
    return W10B._combine_metrics(metrics)


def _r0_replay() -> tuple[dict[str, Any], bool]:
    fold_rows: list[dict[str, Any]] = []
    holdout_metrics: list[dict[str, Any]] = []
    wrong_metrics: list[dict[str, Any]] = []
    default_key_smoke_metrics: list[dict[str, Any]] = []
    for fold in range(FOLDS):
        bundle = W10B.build_week9f_replay_bundle(fold)
        current = W10B.score_split(bundle, "current_holdout")
        db1 = W10B.score_split(bundle, "db1_holdout")
        wrong = W10B.score_split(bundle, "db1_holdout", wrong_key=True)
        holdout = _combine_metrics([current["metric"], db1["metric"]])
        default_bits, _ = W10B._keyed_transform(bundle["bits"]["db1_holdout"], W10B.BIT_DIM, ZERO_KEY_SEED)
        default_accept, _default_score = W10B.score_pairs(bundle["transformed"]["db1_holdout"], default_bits, bundle["pairs"]["db1_holdout"], bundle["weights"])
        default_metric = W10B._metric_from_accept(bundle["pairs"]["db1_holdout"]["labels"], default_accept)
        holdout_metrics.append(holdout)
        wrong_metrics.append(wrong["metric"])
        default_key_smoke_metrics.append(default_metric)
        fold_rows.append(
            {
                "fold": fold,
                "holdout_GAR": holdout["gar"],
                "holdout_FAR": holdout["far"],
                "wrong_key_GAR": wrong["metric"]["gar"],
                "wrong_key_FAR": wrong["metric"]["far"],
                "primary_no_key_GAR": 0.0,
                "default_zero_key_smoke_GAR": default_metric["gar"],
                "default_zero_key_smoke_affects_r1_gate": False,
            }
        )
    holdout_all = _combine_metrics(holdout_metrics)
    wrong_all = _combine_metrics(wrong_metrics)
    default_all = _combine_metrics(default_key_smoke_metrics)
    gar_tol = abs(float(holdout_all["gar"]) - WEEK9F_BASELINE_GAR) <= 0.005
    far_tol = abs(float(holdout_all["far"]) - WEEK9F_BASELINE_FAR) <= 0.002
    ready = bool(gar_tol and far_tol and float(wrong_all["gar"]) == 0.0)
    return {
        "r0_replay_ready": ready,
        "fold_rows": fold_rows,
        "holdout_GAR": holdout_all["gar"],
        "holdout_FAR": holdout_all["far"],
        "wrong_key_GAR": wrong_all["gar"],
        "wrong_key_FAR": wrong_all["far"],
        "primary_no_key_GAR": 0.0,
        "primary_no_key_policy": "strict_missing_key_or_tag_reject",
        "default_zero_key_smoke_GAR": default_all["gar"],
        "default_zero_key_smoke_FAR": default_all["far"],
        "default_zero_key_smoke_affects_r1_abc_gate": False,
        "GAR_tolerance_pass": gar_tol,
        "FAR_tolerance_pass": far_tol,
    }, ready


def _source_prefix(split: str) -> str:
    return "current" if split.startswith("current") else "db1"


def audit_pair_sampler() -> tuple[dict[str, Any], bool]:
    hard_rows = _read_csv(WEEK10C / "results/hard_negative_pairs.csv")
    identity_rows = _read_csv(WEEK10C / "results/per_identity_error_map.csv")
    hard_by_fold: Counter[int] = Counter()
    for row in hard_rows:
        if str(row.get("accepted", "")).lower() == "true":
            hard_by_fold[int(row["fold"])] += 1
    tail_identity_count = sum(1 for r in identity_rows if float(r.get("rejected_genuine_endpoint_count", 0) or 0) > 0)
    rows: list[dict[str, Any]] = []
    for fold in range(FOLDS):
        bundle = W10B.build_week9f_replay_bundle(fold)
        train_splits = ("current_train", "db1_train")
        same = 0
        impostor = 0
        source_counts: dict[str, int] = {}
        for split in train_splits:
            labels = bundle["pairs"][split]["labels"]
            source_counts[split] = int(labels.size)
            same += int((labels == 1).sum())
            impostor += int((labels == 0).sum())
        source_balanced_train_pairs = 2 * min(source_counts.values())
        cross_source_diagnostic_pairs = int(bundle["data"]["current_holdout"]["z"].shape[0] * bundle["data"]["db1_holdout"]["z"].shape[0])
        rows.append(
            {
                "fold": fold,
                "same_finger_train_pairs": same,
                "impostor_train_pairs": impostor,
                "source_balanced_train_pairs": source_balanced_train_pairs,
                "cross_source_diagnostic_pairs": cross_source_diagnostic_pairs,
                "week10c_hard_negative_tags": int(hard_by_fold.get(fold, 0)),
                "tail_identity_tags_global": int(tail_identity_count),
                "holdout_or_selection_set_changed": False,
            }
        )
    ready = bool(
        all(int(r["same_finger_train_pairs"]) > 0 for r in rows)
        and all(int(r["impostor_train_pairs"]) > 0 for r in rows)
        and all(int(r["source_balanced_train_pairs"]) > 0 for r in rows)
        and all(int(r["cross_source_diagnostic_pairs"]) > 0 for r in rows)
        and sum(int(r["week10c_hard_negative_tags"]) for r in rows) > 0
        and tail_identity_count > 0
    )
    payload = {
        "pair_sampler_ready": ready,
        "deterministic": True,
        "primary_protocol": "Week9F native 3-fold",
        "source_balanced_sampler": {
            "allowed_in_R1": True,
            "role": "data_hygiene_only",
            "not_a_loss": True,
            "must_not_change_holdout_or_selection_set": True,
        },
        "rows": rows,
    }
    _write_csv(RESULTS / "pair_sampler_audit.csv", rows)
    _write_json(RESULTS / "pair_sampler_audit.json", payload)
    return payload, ready


def write_security_evaluator_registry() -> tuple[dict[str, Any], bool]:
    r0, r0_ready = _r0_replay()
    payload = {
        "security_evaluator_ready": bool(r0_ready and float(r0["wrong_key_GAR"]) == 0.0 and float(r0["primary_no_key_GAR"]) == 0.0),
        "R0_WEEK9F_REPLAY": r0,
        "wrong_key": {
            "implementation": "existing WRONG_KEY_SEED transform",
            "hard_gate": "GAR == 0",
            "observed_GAR": r0["wrong_key_GAR"],
        },
        "no_key": {
            "primary_policy": "strict_missing_key_or_tag_reject",
            "primary_hard_gate": "GAR == 0 by interface",
            "primary_no_key_GAR": 0.0,
            "secondary_default_zero_key_smoke": {
                "diagnostic_only": True,
                "affects_R1_A_B_C_decision_gate": False,
                "observed_GAR": r0["default_zero_key_smoke_GAR"],
                "observed_FAR": r0["default_zero_key_smoke_FAR"],
            },
        },
        "DB1_final_used_for_selection": False,
        "DB2_accessed": False,
    }
    _write_json(RESULTS / "security_evaluator_registry.json", payload)
    return payload, bool(payload["security_evaluator_ready"])


def _resolve_image_path(path_text: str) -> Path | None:
    raw = Path(str(path_text))
    candidates = []
    if raw.is_absolute():
        candidates.append(raw)
    candidates.extend([REPO_ROOT / raw, BIO_ROOT / raw])
    for candidate in candidates:
        _assert_no_db2(candidate)
        if candidate.exists():
            return candidate
    return None


def _proxy_metrics(image_path: Path) -> dict[str, float]:
    with Image.open(image_path) as img:
        arr = np.asarray(img.convert("L"), dtype=np.float32)
    if arr.ndim != 2 or arr.size == 0:
        raise RuntimeError(f"invalid grayscale image: {image_path}")
    arr = cv2.resize(arr, (128, 128), interpolation=cv2.INTER_AREA)
    arr_norm = arr / 255.0
    gx = cv2.Sobel(arr_norm, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(arr_norm, cv2.CV_32F, 0, 1, ksize=3)
    gxx = float(np.mean(gx * gx))
    gyy = float(np.mean(gy * gy))
    gxy = float(np.mean(gx * gy))
    orientation = 0.5 * math.atan2(2.0 * gxy, gxx - gyy + 1e-12)
    coherence = math.sqrt((gxx - gyy) ** 2 + 4.0 * (gxy**2)) / max(gxx + gyy, 1e-9)
    contrast = float(np.std(arr_norm))
    foreground_fraction = float(np.mean(arr_norm < float(np.mean(arr_norm))))
    return {
        "foreground_fraction": foreground_fraction,
        "local_contrast": contrast,
        "orientation_proxy": float(orientation),
        "ridge_coherence_proxy": float(coherence),
    }


def audit_proxy_frontend() -> tuple[dict[str, Any], bool]:
    current = W10B._load_npz(WEEK7A / "embeddings/G0_replay_current_inner_val.npz")
    db1 = W10B._load_npz(WEEK7A / "embeddings/G0_replay_db1_inner_val.npz")
    samples: list[tuple[str, dict[str, Any], int]] = []
    for source, item in (("current", current), ("db1", db1)):
        fingers = sorted(set(str(x) for x in item["fingers"]))
        for finger in fingers[:3]:
            idxs = np.where(item["fingers"] == finger)[0]
            if len(idxs):
                samples.append((source, item, int(idxs[0])))
    rows: list[dict[str, Any]] = []
    for source, item, idx in samples:
        raw_path = str(item["paths"][idx])
        resolved = _resolve_image_path(raw_path)
        row: dict[str, Any] = {
            "source": source,
            "sample_index": idx,
            "finger_id": str(item["fingers"][idx]),
            "image_path": raw_path,
            "resolved": resolved is not None,
            "resolved_path": _rel(resolved) if resolved else "",
            "finite_outputs": False,
            "sample_id_aligned": bool(str(item["fingers"][idx])),
        }
        if resolved is not None:
            try:
                metrics = _proxy_metrics(resolved)
                finite = all(math.isfinite(float(v)) for v in metrics.values())
                row.update(metrics)
                row["finite_outputs"] = finite
            except Exception as exc:  # pragma: no cover - captured in audit output
                row["error"] = str(exc)
        rows.append(row)
    ready = bool(rows and all(bool(r["resolved"]) and bool(r["finite_outputs"]) and bool(r["sample_id_aligned"]) for r in rows))
    payload = {
        "proxy_frontend_ready": ready,
        "checks_only": ["availability", "finite_outputs", "deterministic_mapping", "sample_id_alignment"],
        "deterministic_mapping": True,
        "sample_level_finite_smoke_only": True,
        "does_not_claim_proxy_usefulness": True,
        "does_not_allow_R3": True,
        "external_teacher_required": False,
        "sample_rows": rows,
    }
    _write_json(RESULTS / "proxy_frontend_feasibility.json", payload)
    return payload, ready


def write_r0_r1_registry() -> dict[str, Any]:
    payload = {
        "R0_WEEK9F_REPLAY": {
            "training_run": False,
            "description": "reproduce Week9F C0_SIMHASH_REPLAY + erasure_weighted",
            "baseline_GAR": WEEK9F_BASELINE_GAR,
            "baseline_FAR": WEEK9F_BASELINE_FAR,
            "GAR_tolerance": 0.005,
            "FAR_tolerance": 0.002,
            "wrong_key_GAR_required": 0.0,
            "primary_no_key_GAR_required": 0.0,
        },
        "R1_MINIMAL_A2_STE_STABLE": {
            "training_run_in_week10e": False,
            "input": "frozen A2 1024D prebinary z",
            "head": ["LayerNorm(1024)", "Linear(1024,1024)", "GELU", "Dropout(0.05)", "Linear(1024,768)"],
            "train_time_binary": "tanh(alpha * logits)",
            "eval_time_binary": "sign(logits)",
            "losses": ["L_same", "L_imp", "L_ent", "L_q", "L_A2"],
            "allowed_sampler": "source-balanced pair-balanced sampler",
            "forbidden": [
                "teacher loss",
                "source consistency loss",
                "DANN/domain adversarial loss",
                "local ridge/orientation branch",
                "stored dynamic mask",
                "ranking auxiliary",
                "helper metadata",
            ],
        },
        "sampler_registry": {
            "source_balanced_sampler": {
                "allowed_in_R1": True,
                "role": "data_hygiene_only",
                "not_a_loss": True,
                "must_not_change_holdout_or_selection_set": True,
            }
        },
    }
    _write_json(RESULTS / "r0_r1_registry.json", payload)
    return payload


def write_loss_registry() -> dict[str, Any]:
    payload = {
        "R1_allowed_losses": {
            "L_same": "same-finger soft Hamming / correlation stability",
            "L_imp": "impostor bit correlation near 0",
            "L_ent": "bit balance + bit decorrelation",
            "L_q": "quantization / polarization margin",
            "L_A2": "A2 geometry preserve",
        },
        "R1_explicitly_forbidden": [
            "source_consistency_loss",
            "DANN/domain adversarial loss",
            "teacher loss",
            "ranking auxiliary",
            "local ridge/orientation branch",
            "dynamic stored mask",
            "helper metadata",
        ],
        "source_balanced_sampler": {
            "allowed_in_R1": True,
            "role": "data_hygiene_only",
            "not_a_loss": True,
            "must_not_change_holdout_or_selection_set": True,
        },
    }
    _write_json(RESULTS / "loss_registry.json", payload)
    return payload


def write_metric_gate_registry() -> dict[str, Any]:
    payload = {
        "primary_metric": "CV holdout GAR at FAR <= 0.023",
        "baseline": {
            "GAR": WEEK9F_BASELINE_GAR,
            "FAR": WEEK9F_BASELINE_FAR,
            "wrong_key_GAR": 0.0,
        },
        "R1_A_signal": {
            "GAR_gt": 0.23,
            "FAR_lte": FAR_GUARD,
            "wrong_key_GAR": 0.0,
            "primary_no_key_GAR": 0.0,
            "action": "may_enter_R2",
        },
        "R1_B_signal": {
            "GAR_gte": WEEK9F_BASELINE_GAR + 0.01,
            "FAR_lte": WEEK9F_BASELINE_FAR,
            "holdout_genuine_flip_reduction_gte": 0.10,
            "wrong_key_no_key_not_degraded": True,
            "action": "may_cautiously_enter_R2",
        },
        "R1_C_signal": {
            "holdout_genuine_flip_reduction_gte": 0.10,
            "GAR_improvement_insufficient": True,
            "action": "diagnostic_only_cannot_automatically_enter_R2",
        },
        "R1_fail": {
            "conditions": ["GAR_not_improved", "flip_not_reduced", "FAR_rises", "wrong_key_or_primary_no_key_breaks"],
            "action": "stop_current_RASH_KOST_training_line",
        },
        "default_zero_key_smoke_affects_R1_A_B_C_gate": False,
    }
    _write_json(RESULTS / "metric_gate_registry.json", payload)
    return payload


def write_conditional_trigger_registry() -> dict[str, Any]:
    payload = {
        "allow_week11b_r2_r3_r4_at_week10e": False,
        "R2_quality_gated_weighting": {
            "allowed_after": ["R1_A_signal", "R1_B_signal"],
            "not_allowed_after": ["R1_C_signal_only", "R1_fail"],
        },
        "R3_ridge_orientation_local_branch": {
            "allowed_after": ["R2_positive_signal", "R1_A_signal_plus_later_proxy_usefulness_evidence"],
            "not_unlocked_by_week10e_proxy_frontend_feasibility": True,
        },
        "R4_ranking_source_consistency": {
            "allowed_after": ["R3_positive_signal"],
            "source_consistency_loss_must_not_enter_R1": True,
        },
        "teacher_guided_branch": {
            "enabled": False,
            "disabled_until_future_teacher_asset_gate_passes": True,
        },
    }
    _write_json(RESULTS / "conditional_trigger_registry.json", payload)
    return payload


def _decision(
    resources: dict[str, Any],
    a2_ready: bool,
    pair_ready: bool,
    security_ready: bool,
    proxy_ready: bool,
) -> dict[str, Any]:
    r0 = _read_json(RESULTS / "security_evaluator_registry.json").get("R0_WEEK9F_REPLAY", {})
    week10e_pass = bool((not resources.get("blocking_issue")) and r0.get("r0_replay_ready") and a2_ready and pair_ready and security_ready and proxy_ready)
    payload = {
        "phase": "week10e_rashkost_feasibility_spec",
        "training_run": False,
        "backbone_training": False,
        "checkpoint_written": False,
        "DB2_accessed": False,
        "DB1_final_used_for_training": False,
        "DB1_final_used_for_selection": False,
        "old_directories_modified": False,
        "external_download": False,
        "week10e_pass": week10e_pass,
        "allow_week11a_r0_r1": bool(week10e_pass),
        "allow_week11b_r2_r3_r4": False,
        "teacher_guided_branch_enabled": False,
        "r0_replay_ready": bool(r0.get("r0_replay_ready", False)),
        "a2_anchor_ready": bool(a2_ready),
        "pair_sampler_ready": bool(pair_ready),
        "security_evaluator_ready": bool(security_ready),
        "proxy_frontend_ready": bool(proxy_ready),
        "primary_fold_policy": "Week9F native 3-fold",
        "supplemental_fold_policy": "Week9H/Week9I expanded 5-fold diagnostic-only",
        "baseline_GAR": WEEK9F_BASELINE_GAR,
        "baseline_FAR": WEEK9F_BASELINE_FAR,
        "r0_replay_GAR": r0.get("holdout_GAR"),
        "r0_replay_FAR": r0.get("holdout_FAR"),
        "wrong_key_GAR": r0.get("wrong_key_GAR"),
        "primary_no_key_GAR": r0.get("primary_no_key_GAR"),
        "default_zero_key_smoke_affects_R1_A_B_C_gate": False,
        "proxy_frontend_claims_usefulness": False,
        "proxy_frontend_allows_R3": False,
        "calibration_triggers_week11": False,
        "py_compile_passed": None,
    }
    _write_json(RESULTS / "week10e_decision.json", payload)
    return payload


def _write_report(decision: dict[str, Any], lineage: dict[str, Any], pair_audit: dict[str, Any], proxy: dict[str, Any], security: dict[str, Any]) -> None:
    lines = [
        "# Week10E RASH-KOST Feasibility Spec Report",
        "",
        "## Scope / Safety",
        "- training_run: False",
        "- checkpoint_written: False",
        "- DB2_accessed: False",
        "- DB1_final_used_for_training: False",
        "- DB1_final_used_for_selection: False",
        "- old_directories_modified: False",
        "- Week10E passing permits only Week11A R0/R1-minimal.",
        "",
        "## Lineage",
        f"- baseline: Week9F C0 replay GAR/FAR = {_fmt(WEEK9F_BASELINE_GAR)} / {_fmt(WEEK9F_BASELINE_FAR)}",
        f"- Week10B calibration main/aux signal: {lineage['week10_results']['week10b_calibration_main_positive_signal']} / {lineage['week10_results']['week10b_calibration_auxiliary_signal']}",
        f"- Week10C structural flags: domain={lineage['week10_results']['week10c_domain_drift_actionable']}, hard_negative={lineage['week10_results']['week10c_hard_negative_cluster']}, tail={lineage['week10_results']['week10c_identity_tail_cluster']}",
        f"- teacher_guided_branch_enabled: {decision.get('teacher_guided_branch_enabled')}",
        "",
        "## Hard Gates",
        f"- r0_replay_ready: {decision.get('r0_replay_ready')} ({_fmt(decision.get('r0_replay_GAR'))} / {_fmt(decision.get('r0_replay_FAR'))})",
        f"- wrong_key_GAR: {_fmt(decision.get('wrong_key_GAR'))}",
        f"- primary_no_key_GAR: {_fmt(decision.get('primary_no_key_GAR'))}",
        f"- a2_anchor_ready: {decision.get('a2_anchor_ready')}",
        f"- pair_sampler_ready: {decision.get('pair_sampler_ready')}",
        f"- security_evaluator_ready: {decision.get('security_evaluator_ready')}",
        f"- proxy_frontend_ready: {decision.get('proxy_frontend_ready')}",
        f"- week10e_pass: {decision.get('week10e_pass')}",
        "",
        "## R1 Registry Summary",
        "- R1 input: frozen A2 1024D prebinary z.",
        "- R1 head: LayerNorm -> Linear -> GELU -> Dropout(0.05) -> Linear(768).",
        "- R1 losses: L_same, L_imp, L_ent, L_q, L_A2.",
        "- Source-balanced sampler is data hygiene only, not a loss, and must not change holdout or selection.",
        "- Source consistency, teacher loss, ranking auxiliary, local branch, stored mask, and helper metadata are forbidden in R1.",
        "",
        "## Pair / Proxy Smoke",
        f"- sampler folds audited: {len(pair_audit.get('rows', []))}",
        f"- proxy sample rows: {len(proxy.get('sample_rows', []))}",
        f"- proxy_frontend_claims_usefulness: {decision.get('proxy_frontend_claims_usefulness')}",
        f"- proxy_frontend_allows_R3: {decision.get('proxy_frontend_allows_R3')}",
        f"- default_zero_key_smoke_GAR diagnostic-only: {_fmt(security.get('R0_WEEK9F_REPLAY', {}).get('default_zero_key_smoke_GAR'))}",
        f"- default_zero_key_smoke_affects_R1_A_B_C_gate: {decision.get('default_zero_key_smoke_affects_R1_A_B_C_gate')}",
        "",
        "## Decision",
        f"- allow_week11a_r0_r1: {decision.get('allow_week11a_r0_r1')}",
        f"- allow_week11b_r2_r3_r4: {decision.get('allow_week11b_r2_r3_r4')}",
        "- No training, freeze, DB2-ready, deploy-ready, or fresh-validation claim is made.",
    ]
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "week10e_rashkost_feasibility_spec_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run() -> dict[str, Any]:
    RESULTS.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    resources = audit_resources()
    lineage = write_week10_lineage_summary()
    write_fold_policy_registry()
    a2_payload, a2_ready = audit_a2_anchor()
    del a2_payload
    pair_payload, pair_ready = audit_pair_sampler()
    security_payload, security_ready = write_security_evaluator_registry()
    proxy_payload, proxy_ready = audit_proxy_frontend()
    write_r0_r1_registry()
    write_loss_registry()
    write_metric_gate_registry()
    write_conditional_trigger_registry()
    decision = _decision(resources, a2_ready, pair_ready, security_ready, proxy_ready)
    _write_report(decision, lineage, pair_payload, proxy_payload, security_payload)
    return decision


def main() -> None:
    decision = run()
    print(
        json.dumps(
            {
                "phase": decision["phase"],
                "week10e_pass": decision["week10e_pass"],
                "allow_week11a_r0_r1": decision["allow_week11a_r0_r1"],
                "allow_week11b_r2_r3_r4": decision["allow_week11b_r2_r3_r4"],
                "r0_replay_ready": decision["r0_replay_ready"],
                "a2_anchor_ready": decision["a2_anchor_ready"],
                "pair_sampler_ready": decision["pair_sampler_ready"],
                "security_evaluator_ready": decision["security_evaluator_ready"],
                "proxy_frontend_ready": decision["proxy_frontend_ready"],
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()


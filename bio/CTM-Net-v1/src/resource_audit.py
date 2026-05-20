"""Phase 1 input resource audit for CTM-Net-v1."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from .model_loader import (
    discover_checkpoint_resources,
    discover_model_definitions,
    expand_scan_paths,
    resolve_path,
    safe_stat,
)
from .rab_hardpair_loader import discover_and_load_hardpair_bank
from .reporting import utc_now_iso, write_json_report


IMAGE_EXTENSIONS = {".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}


def run_resource_audit(config: Dict[str, Any]) -> Path:
    project_root = Path(config["project_root"]).resolve()
    write_root = Path(config["write_root"]).resolve()
    results_dir = write_root / "results"
    output_path = results_dir / "input_resource_audit.json"

    fallback_log: List[str] = []
    unavailable_metrics = _phase1_unavailable_metrics()

    scan_paths = expand_scan_paths(config.get("audit", {}).get("readonly_scan_paths", []), project_root)
    readonly_scanned_paths = [str(path) for path in scan_paths]
    if not scan_paths:
        fallback_log.append("No readonly scan paths expanded successfully.")

    model_keywords = config.get("model", {}).get("model_definition_keywords", [])
    model_definition_candidates = discover_model_definitions(project_root, scan_paths, model_keywords)
    checkpoint_info = discover_checkpoint_resources(config, scan_paths, fallback_log)

    dataset_info = audit_dataset_resources(config, fallback_log)
    final_d4_info = audit_final_d4_resources(config, fallback_log)
    keyword_candidates = scan_keyword_candidates(config, scan_paths, project_root, fallback_log)
    hardpair_bank, hardpair_fallback = discover_and_load_hardpair_bank(config)
    fallback_log.extend(hardpair_fallback)

    model_found = bool(model_definition_candidates)
    checkpoint_used = checkpoint_info.get("checkpoint_used")
    final_d4_baseline_found = final_d4_info["baseline"].get("found", False)
    final_d4_threshold_found = final_d4_info["thresholds"].get("matching_threshold_found", False)
    rab_pair_scores_found = bool(hardpair_bank.get("available"))
    hardpair_bank_available = bool(hardpair_bank.get("available"))

    payload: Dict[str, Any] = {
        "source": "CTM-Net-v1 Phase 1 resource_audit.py",
        "checkpoint": checkpoint_used,
        "created_utc": utc_now_iso(),
        "config": {
            "source": config.get("source"),
            "config_path": config.get("_config_path"),
            "experiment_name": config.get("experiment_name"),
            "profile": config.get("profile"),
            "phase": config.get("phase"),
        },
        "write_root": str(write_root),
        "readonly_scanned_paths": readonly_scanned_paths,
        "model_found": model_found,
        "model_definition_candidates": model_definition_candidates,
        "checkpoint_used": checkpoint_used,
        "checkpoint_candidates": checkpoint_info.get("checkpoint_candidates", []),
        "num_checkpoint_candidates": checkpoint_info.get("num_checkpoint_candidates", 0),
        "dataset_found": dataset_info["dataset_found"],
        "dataset_candidates": dataset_info["dataset_candidates"],
        "train_test_split_found": dataset_info["train_test_split_found"],
        "final_d4_mask_found": final_d4_info["mask"].get("found", False),
        "final_d4_mask_rebuilt": final_d4_info["mask"].get("rebuilt", False),
        "final_d4_baseline_found": final_d4_baseline_found,
        "final_d4_threshold_found": final_d4_threshold_found,
        "rab_pair_scores_found": rab_pair_scores_found,
        "hardpair_bank_available": hardpair_bank_available,
        "evaluation_valid": False,
        "audit_valid": True,
        "unavailable_metrics": unavailable_metrics,
        "fallback_log": fallback_log,
        "details": {
            "keyword_file_candidates": keyword_candidates,
            "dataset": dataset_info,
            "final_d4": final_d4_info,
            "rab_hardpair_bank": hardpair_bank,
            "phase1_status": {
                "implemented": [
                    "run_ctm_net_v1_all.py audit entrypoint",
                    "default and quick configs",
                    "resource audit",
                    "read-only model definition discovery",
                    "read-only checkpoint discovery",
                    "optional RAB hard-pair metadata parsing",
                    "audit JSON writing"
                ],
                "actually_trained": False,
                "actually_evaluated": False,
                "unavailable_or_fallback": [
                    "CTM-Net-v1 metrics are null because Phase 1 intentionally does not train or evaluate.",
                    "evaluation_valid=false for this report because no new EER/security evaluation was run."
                ]
            },
        },
    }

    return write_json_report(payload, output_path, write_root)


def _phase1_unavailable_metrics() -> List[Dict[str, Any]]:
    reason = "Phase 1 performs input resource audit only; no CTM-Net-v1 training or evaluation is run."
    return [
        {"metric": "ctm_net_v1_checkpoint", "value": None, "reason": reason},
        {"metric": "ctm_net_v1_full1024_eer", "value": None, "reason": reason},
        {"metric": "ctm_net_v1_final_d4_eer", "value": None, "reason": reason},
        {"metric": "ctm_net_v1_unknown_key_eer", "value": None, "reason": reason},
        {"metric": "ctm_net_v1_revocation_unlinkability", "value": None, "reason": reason},
        {"metric": "ctm_net_v1_deploy_candidate", "value": None, "reason": reason},
    ]


def scan_keyword_candidates(
    config: Dict[str, Any],
    scan_paths: Iterable[Path],
    project_root: Path,
    fallback_log: List[str],
) -> List[Dict[str, Any]]:
    audit_cfg = config.get("audit", {})
    keywords = [str(kw).lower() for kw in audit_cfg.get("filename_keywords", [])]
    max_candidates = int(audit_cfg.get("max_keyword_candidates", 400))
    candidates: List[Dict[str, Any]] = []
    seen = set()
    for root in scan_paths:
        try:
            iterator = [root] if root.is_file() else root.rglob("*")
            for path in iterator:
                if len(candidates) >= max_candidates:
                    return candidates
                if not path.is_file() or "__pycache__" in path.parts:
                    continue
                resolved = path.resolve()
                if resolved in seen:
                    continue
                seen.add(resolved)
                lower_name = path.name.lower()
                hits = [kw for kw in keywords if kw in lower_name]
                if not hits:
                    continue
                candidates.append(
                    {
                        "source": str(resolved),
                        "path": str(resolved),
                        "relative_path": _safe_relative(resolved, project_root),
                        "matched_keywords": sorted(set(hits)),
                        "suffix": path.suffix,
                        "stat": safe_stat(resolved),
                    }
                )
        except OSError as exc:
            fallback_log.append(f"Could not scan {root}: {exc}")
    return candidates


def audit_dataset_resources(config: Dict[str, Any], fallback_log: List[str]) -> Dict[str, Any]:
    project_root = Path(config["project_root"]).resolve()
    dataset_cfg = config.get("dataset", {})
    include_full_paths = bool(config.get("audit", {}).get("include_full_image_paths", False))

    dir_entries: List[Tuple[str, Path]] = []
    for key, value in dataset_cfg.items():
        if key.endswith("_dir"):
            path = resolve_path(value, project_root)
            if path is not None:
                dir_entries.append((key, path))

    dataset_candidates = []
    by_key = {}
    for key, path in dir_entries:
        info = describe_image_dir(key, path, project_root, include_full_paths)
        dataset_candidates.append(info)
        by_key[key] = info
        if not info["exists"]:
            fallback_log.append(f"Dataset directory missing: {key} -> {path}")

    snapshot_lists = {}
    for key, value in dataset_cfg.get("snapshot_lists", {}).items():
        path = resolve_path(value, project_root)
        snapshot_lists[key] = describe_list_file(key, path, project_root)
        if not snapshot_lists[key]["exists"]:
            fallback_log.append(f"Dataset split list missing: {key} -> {path}")

    train_info = by_key.get("current_train_dir")
    test_info = by_key.get("current_test_dir")
    dataset_found = bool(
        train_info
        and test_info
        and train_info.get("exists")
        and test_info.get("exists")
        and train_info.get("num_images", 0) > 0
        and test_info.get("num_images", 0) > 0
    )

    train_ids = set((train_info or {}).get("finger_ids", []))
    test_ids = set((test_info or {}).get("finger_ids", []))
    overlap = sorted(train_ids & test_ids)
    train_test_split_found = dataset_found and len(train_ids) > 0 and len(test_ids) > 0 and len(overlap) == 0
    if dataset_found and overlap:
        fallback_log.append(f"Current train/test finger_id overlap detected: {overlap[:20]}")
    if not train_test_split_found:
        fallback_log.append("Train/test split could not be fully validated from current_train_dir/current_test_dir.")

    return {
        "source": "CTM-Net-v1 resource_audit.audit_dataset_resources",
        "dataset_found": dataset_found,
        "train_test_split_found": train_test_split_found,
        "dataset_candidates": dataset_candidates,
        "snapshot_split_lists": snapshot_lists,
        "current_split": {
            "source": "configured current_train_dir/current_test_dir",
            "train_dir": str(resolve_path(dataset_cfg.get("current_train_dir"), project_root)),
            "test_dir": str(resolve_path(dataset_cfg.get("current_test_dir"), project_root)),
            "train_fingers": len(train_ids),
            "test_fingers": len(test_ids),
            "finger_id_overlap_count": len(overlap),
            "finger_id_overlap": overlap,
        },
    }


def describe_list_file(label: str, path: Optional[Path], project_root: Path) -> Dict[str, Any]:
    if path is None:
        return {"source": None, "label": label, "exists": False}
    if not path.exists():
        return {"source": str(path), "label": label, "exists": False}
    try:
        lines = [line.strip() for line in path.read_text(encoding="utf-8", errors="ignore").splitlines() if line.strip()]
    except OSError as exc:
        return {"source": str(path), "label": label, "exists": True, "read_error": str(exc)}
    return {
        "source": str(path),
        "label": label,
        "exists": True,
        "num_entries": len(lines),
        "sample_entries": lines[:10],
        "sha256": sha256_file(path),
        "relative_path": _safe_relative(path, project_root),
    }


def describe_image_dir(label: str, path: Path, project_root: Path, include_full_paths: bool) -> Dict[str, Any]:
    if not path.exists():
        return {"source": str(path), "label": label, "exists": False, "num_images": 0}
    image_paths = sorted([p for p in path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS])
    per_finger_images: Counter[str] = Counter()
    per_finger_impressions: Dict[str, set] = defaultdict(set)
    for image_path in image_paths:
        finger_id, impression_id = parse_finger_and_impression(image_path.name)
        per_finger_images[finger_id] += 1
        if impression_id is not None:
            per_finger_impressions[finger_id].add(impression_id)

    finger_ids = sorted(per_finger_images)
    counts = {
        finger_id: {
            "num_images": per_finger_images[finger_id],
            "unique_impressions": len(per_finger_impressions.get(finger_id, set())),
        }
        for finger_id in finger_ids
    }
    path_list_key = "image_paths" if include_full_paths else "sample_image_paths"
    path_list = [str(p) for p in image_paths] if include_full_paths else [str(p) for p in image_paths[:20]]
    return {
        "source": str(path),
        "label": label,
        "exists": True,
        "relative_path": _safe_relative(path, project_root),
        "num_images": len(image_paths),
        "num_fingers": len(finger_ids),
        "finger_ids": finger_ids,
        "finger_impression_counts": counts,
        "image_paths_included": "full" if include_full_paths else "sample_only",
        path_list_key: path_list,
        "stat": safe_stat(path),
    }


def parse_finger_and_impression(filename: str) -> Tuple[str, Optional[str]]:
    stem = Path(filename).stem
    parts = stem.split("_")
    finger_id = parts[0] if parts else stem
    impression_id = parts[1] if len(parts) > 1 else None
    return finger_id, impression_id


def audit_final_d4_resources(config: Dict[str, Any], fallback_log: List[str]) -> Dict[str, Any]:
    project_root = Path(config["project_root"]).resolve()
    final_cfg = config.get("final_d4", {})
    rab_cfg = config.get("rab", {})
    include_full_selected_bits = bool(config.get("audit", {}).get("include_full_selected_bits", True))

    known_files = {}
    for key in [
        "freeze_dir",
        "results_json",
        "results_csv",
        "manifest_json",
        "config_json",
        "selected_bits_audit_csv",
        "embedding_meta_json",
        "referenced_mask_json",
    ]:
        path = resolve_path(final_cfg.get(key), project_root)
        known_files[key] = describe_known_path(key, path, project_root)

    results_json = resolve_path(final_cfg.get("results_json"), project_root)
    results_data = read_json(results_json, fallback_log) if results_json else None
    baseline = extract_final_d4_baseline(final_cfg, results_data)
    if not baseline["found"]:
        fallback_log.append("Final-D4 baseline metrics could not be verified from final_d4_results.json.")

    thresholds = extract_final_d4_thresholds(config, fallback_log)
    mask = extract_final_d4_mask(config, fallback_log, include_full_selected_bits)
    eval_files = [known_files[key] for key in ["results_json", "results_csv", "manifest_json"] if known_files[key]["exists"]]

    return {
        "source": "CTM-Net-v1 resource_audit.audit_final_d4_resources",
        "known_files": known_files,
        "baseline": baseline,
        "thresholds": thresholds,
        "mask": mask,
        "eval_files": eval_files,
        "rab_threshold_source_candidate": rab_cfg.get("pair_level_score_audit_json"),
    }


def describe_known_path(label: str, path: Optional[Path], project_root: Path) -> Dict[str, Any]:
    if path is None:
        return {"source": None, "label": label, "exists": False}
    return {
        "source": str(path),
        "label": label,
        "path": str(path),
        "relative_path": _safe_relative(path, project_root) if path.exists() else str(path),
        "exists": path.exists(),
        "stat": safe_stat(path) if path.exists() else {"exists": False},
    }


def read_json(path: Path, fallback_log: List[str]) -> Optional[Dict[str, Any]]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        fallback_log.append(f"JSON input missing: {path}")
    except json.JSONDecodeError as exc:
        fallback_log.append(f"JSON parse failed: {path} ({exc})")
    except OSError as exc:
        fallback_log.append(f"JSON read failed: {path} ({exc})")
    return None


def extract_final_d4_baseline(final_cfg: Dict[str, Any], results_data: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    expected = {
        "stolen_key_eer": final_cfg.get("expected_stolen_key_eer"),
        "unknown_key_eer": final_cfg.get("expected_unknown_key_eer"),
        "revocation_unlinkability": final_cfg.get("expected_revocation_unlinkability"),
    }
    if not results_data:
        return {"source": final_cfg.get("results_json"), "found": False, "expected": expected, "read": None}

    read = {
        "stolen_key_eer": results_data.get("stability_large100_stolen_key_eer", results_data.get("ctm_weighted_eer")),
        "unknown_key_eer": results_data.get("unknown_key_eer", results_data.get("stability_unknown_key_eer")),
        "revocation_unlinkability": results_data.get(
            "revocation_unlinkability",
            results_data.get("stability_revocation_unlinkability"),
        ),
        "full1024_eer": results_data.get("full1024_eer"),
        "candidate_name": results_data.get("candidate_name"),
        "short_name": results_data.get("short_name"),
    }
    matches_expected = {
        key: _float_equal(expected[key], read[key]) for key in expected if expected[key] is not None and read.get(key) is not None
    }
    return {
        "source": final_cfg.get("results_json"),
        "found": read["stolen_key_eer"] is not None,
        "expected": expected,
        "read": read,
        "matches_expected": matches_expected,
    }


def extract_final_d4_thresholds(config: Dict[str, Any], fallback_log: List[str]) -> Dict[str, Any]:
    project_root = Path(config["project_root"]).resolve()
    final_cfg = config.get("final_d4", {})
    rab_cfg = config.get("rab", {})
    config_json_path = resolve_path(final_cfg.get("config_json"), project_root)
    pair_audit_path = resolve_path(rab_cfg.get("pair_level_score_audit_json"), project_root)

    binarization_threshold = None
    if config_json_path and config_json_path.exists():
        cfg_data = read_json(config_json_path, fallback_log)
        if cfg_data:
            binarization_threshold = (cfg_data.get("binarization") or {}).get("threshold")

    matching_threshold = None
    if pair_audit_path and pair_audit_path.exists():
        pair_audit = read_json(pair_audit_path, fallback_log)
        if pair_audit:
            matching_threshold = pair_audit.get("final_d4_recomputed_threshold")
    else:
        fallback_log.append(f"Final-D4 matching threshold source missing: {pair_audit_path}")

    if matching_threshold is None:
        fallback_log.append("Final-D4 matching threshold unavailable; no threshold was inferred or fabricated.")

    return {
        "source": str(pair_audit_path) if matching_threshold is not None else None,
        "matching_threshold_found": matching_threshold is not None,
        "matching_threshold": matching_threshold,
        "matching_threshold_note": "Read from RAB pair_level_score_audit final_d4_recomputed_threshold; no EER recomputation performed.",
        "binarization_threshold_source": str(config_json_path) if binarization_threshold is not None else None,
        "binarization_threshold": binarization_threshold,
    }


def extract_final_d4_mask(
    config: Dict[str, Any],
    fallback_log: List[str],
    include_full_selected_bits: bool,
) -> Dict[str, Any]:
    project_root = Path(config["project_root"]).resolve()
    final_cfg = config.get("final_d4", {})
    audit_csv_path = resolve_path(final_cfg.get("selected_bits_audit_csv"), project_root)
    mask_json_path = resolve_path(final_cfg.get("referenced_mask_json"), project_root)

    audit_row = None
    if audit_csv_path and audit_csv_path.exists():
        try:
            with audit_csv_path.open("r", encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                audit_row = next(reader, None)
        except (OSError, StopIteration) as exc:
            fallback_log.append(f"Could not read Final-D4 selected bits audit CSV: {audit_csv_path} ({exc})")
    else:
        fallback_log.append(f"Final-D4 selected bits audit CSV missing: {audit_csv_path}")

    selected_bits = None
    mask_source = None
    mask_sha256 = None
    if mask_json_path and mask_json_path.exists():
        mask_data = read_json(mask_json_path, fallback_log)
        if mask_data:
            masks = mask_data.get("masks")
            if isinstance(masks, list) and masks:
                selected_bits = masks[0]
                mask_source = str(mask_json_path)
                mask_sha256 = sha256_file(mask_json_path)
    else:
        fallback_log.append(f"Referenced Final-D4 mask JSON missing: {mask_json_path}")

    found = selected_bits is not None or audit_row is not None
    rebuilt = bool(audit_row and "reconstructed" in str(audit_row.get("reason", "")).lower())
    if selected_bits is None and audit_row is not None:
        rebuilt = True
        fallback_log.append("Selected bit indices JSON unavailable; using selected_bits_audit_csv metadata only.")

    payload: Dict[str, Any] = {
        "source": mask_source or (str(audit_csv_path) if audit_csv_path else None),
        "found": found,
        "rebuilt": rebuilt,
        "selected_bits_audit_source": str(audit_csv_path) if audit_csv_path else None,
        "selected_bits_audit_first_row": audit_row,
        "mask_json_source": mask_source,
        "mask_json_sha256": mask_sha256,
        "num_selected_bits": len(selected_bits) if isinstance(selected_bits, list) else _safe_int_from_row(audit_row, "num_selected_bits"),
        "selected_bits_preview": selected_bits[:32] if isinstance(selected_bits, list) else None,
    }
    if include_full_selected_bits and isinstance(selected_bits, list):
        payload["selected_bits"] = selected_bits
    return payload


def _safe_int_from_row(row: Optional[Dict[str, str]], key: str) -> Optional[int]:
    if not row or row.get(key) is None:
        return None
    try:
        return int(float(row[key]))
    except (TypeError, ValueError):
        return None


def sha256_file(path: Path) -> Optional[str]:
    try:
        digest = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        return None


def _float_equal(a: Any, b: Any, tolerance: float = 1e-12) -> bool:
    try:
        return abs(float(a) - float(b)) <= tolerance
    except (TypeError, ValueError):
        return False


def _safe_relative(path: Path, root: Path) -> str:
    try:
        return str(path.resolve().relative_to(root.resolve()))
    except ValueError:
        return str(path.resolve())

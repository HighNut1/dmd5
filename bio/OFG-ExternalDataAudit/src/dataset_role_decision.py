from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

from .common import path_is_under, write_csv, write_json


def audit_augmentation_structure(datasets: list[dict], records: list[dict], results_dir: Path) -> tuple[list[dict], list[dict]]:
    by_dataset: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        by_dataset[record["dataset_name"]].append(record)
    structure_rows: list[dict] = []
    risk_rows: list[dict] = []
    for dataset in datasets:
        name = dataset["dataset_name"]
        items = by_dataset.get(name, [])
        lows = [str(r["image_path"]).lower() for r in items]
        filenames = [Path(r["image_path"]).name.lower() for r in items]
        has_raw = any(tok in p for p in lows for tok in ("/raw/", "/core/", "/original/"))
        has_enhanced = any(tok in p for p in lows for tok in ("enhance", "enhanced"))
        has_feature_derivatives = any("/feature/" in p for p in lows)
        has_augmented = any(("aug" in f or "augment" in f or "elastic" in f or "rotate" in f or "shift" in f) for f in filenames)
        has_orig = any("_orig" in f for f in filenames)
        has_train = any("/train/" in p for p in lows)
        has_test = any("/test/" in p for p in lows)
        db_parts = sorted({part for r in items for part in Path(r["image_path"]).parts if part.upper().startswith("DB")})
        base_to_variants: dict[str, set[str]] = defaultdict(set)
        for f in filenames:
            stem = Path(f).stem
            if "_aug" in stem:
                base, variant = stem.rsplit("_aug", 1)
                base_to_variants[base].add("aug" + variant)
            elif stem.endswith("_orig"):
                base_to_variants[stem[:-5]].add("orig")
        derived_groups = {k: sorted(v) for k, v in base_to_variants.items() if len(v) > 1}
        if has_augmented:
            prior_risk = "high"
            risk_note = "offline augmented images require per-image orientation/quality prior generation"
        elif has_feature_derivatives:
            prior_risk = "medium"
            risk_note = "feature or b-prefixed derivative images observed; generate orientation/quality priors per readable image and do not reuse source priors"
        elif has_enhanced and not has_raw:
            prior_risk = "medium"
            risk_note = "enhanced data present but source relation cannot be fully proven from filenames"
        elif has_enhanced:
            prior_risk = "medium"
            risk_note = "enhanced/core relation should not reuse original priors unless pixel aligned per image"
        else:
            prior_risk = "low"
            risk_note = "no offline augmentation token observed"
        structure_rows.append(
            {
                "dataset_name": name,
                "root_path": dataset["root_path"],
                "has_raw_core_original": has_raw,
                "has_enhanced": has_enhanced,
                "has_feature_derivatives": has_feature_derivatives,
                "has_augmented": has_augmented,
                "has_orig_marker": has_orig,
                "has_train_split": has_train,
                "has_test_split": has_test,
                "db_or_sensor_splits": db_parts,
                "derived_groups_detected": len(derived_groups),
                "derived_group_examples": dict(list(derived_groups.items())[:10]),
            }
        )
        risk_rows.append(
            {
                "dataset_name": name,
                "orientation_prior_risk": prior_risk,
                "must_generate_prior_per_image": has_augmented or has_enhanced,
                "can_reuse_original_prior_for_augmented": False if (has_augmented or has_enhanced) else "",
                "notes": risk_note,
            }
        )
    write_csv(results_dir / "augmentation_structure_audit.csv", structure_rows)
    write_csv(results_dir / "orientation_prior_risk_by_dataset.csv", risk_rows)
    return structure_rows, risk_rows


def decide_roles(
    datasets: list[dict],
    identity_summary: list[dict],
    prior_summary: list[dict],
    leakage_payload: dict[str, Any],
    duplicate_summary: dict[str, Any],
    augmentation_risk: list[dict],
    current_train_root: Path,
    current_test_root: Path,
    results_dir: Path,
) -> tuple[list[dict], list[dict]]:
    identity_by_name = {r["dataset_name"]: r for r in identity_summary}
    prior_by_name = {r["dataset_name"]: r for r in prior_summary}
    risk_by_name = {r["dataset_name"]: r for r in augmentation_risk}
    unsafe_paths = set(duplicate_summary.get("unsafe_any_paths", []))
    rows: list[dict] = []
    json_rows: list[dict] = []
    for dataset in datasets:
        name = dataset["dataset_name"]
        root = Path(dataset["root_path"])
        identity = identity_by_name.get(name, {})
        prior = prior_by_name.get(name, {})
        risk = risk_by_name.get(name, {})
        is_current_train = path_is_under(current_train_root, root) or path_is_under(root, current_train_root)
        is_current_test = path_is_under(current_test_root, root) or path_is_under(root, current_test_root)
        is_fvc2004 = "fvc2004" in name.lower() or "fvc2004" in str(root).lower()
        is_new_external = not is_fvc2004 and name.lower() not in {"processed_train", "processed_test"}
        dataset_has_unsafe = any(path_is_under(path, root) for path in unsafe_paths)
        roles: list[str] = []
        exclusion_reasons: list[str] = []
        if is_current_test:
            roles.append("final_eval_forbidden")
            exclusion_reasons.append("current FVC2004 test is reserved for final protocol evaluation")
        if is_current_train:
            roles.append("current_protocol_finetune")
        if dataset_has_unsafe:
            roles.append("final_eval_forbidden")
            exclusion_reasons.append("contains exact or near duplicate of current FVC2004 test")
        if identity.get("supervised_verification_ready") and is_new_external and not dataset_has_unsafe:
            roles.extend(["external_pretrain_supervised", "external_pretrain_ssl", "cross_database_validation"])
        elif identity.get("ssl_pretraining_ready") and is_new_external and not dataset_has_unsafe:
            roles.append("external_pretrain_ssl")
        if prior.get("orientation_prior_generation_feasible"):
            roles.append("orientation_quality_pretrain")
        if risk.get("orientation_prior_risk") in {"medium", "high"}:
            roles.append("robustness_pretrain")
        if identity.get("ssl_pretraining_ready") and not identity.get("supervised_verification_ready") and is_new_external:
            roles.append("not_recommended_until_label_fixed")
        if not roles:
            roles.append("not_recommended_until_label_fixed")
        license_status = dataset.get("license_status", "unknown")
        manual_license = dataset.get("manual_license_check_required", True)
        if license_status == "unknown":
            exclusion_reasons.append("license or usage metadata not found under dataset root")
        row = {
            "dataset_name": name,
            "root_path": str(root),
            "recommended_roles": sorted(set(roles)),
            "identity_parseable": identity.get("identity_parseable", False),
            "supervised_verification_ready": identity.get("supervised_verification_ready", False),
            "ssl_pretraining_ready": identity.get("ssl_pretraining_ready", False),
            "orientation_prior_generation_feasible": prior.get("orientation_prior_generation_feasible", False),
            "orientation_prior_risk": risk.get("orientation_prior_risk", ""),
            "contains_fvc2004_test_duplicate_or_near_duplicate": dataset_has_unsafe,
            "license_status": license_status,
            "manual_license_check_required": manual_license,
            "recommended_use_notes": "; ".join(exclusion_reasons) if exclusion_reasons else "usable subject to manual license check",
        }
        rows.append(row)
        json_rows.append(row)
    write_csv(results_dir / "dataset_role_decision.csv", rows)
    write_json(results_dir / "dataset_role_decision.json", json_rows)
    return rows, json_rows

from __future__ import annotations

from pathlib import Path
from typing import Any

from .common import safe_id, write_csv, write_json
from .label_mapper import parse_label_fields


ROLE_FIELDS = [
    "dataset_name",
    "source_path",
    "role",
    "allowed_uses",
    "final_eval_forbidden",
    "supervised_ready",
    "ssl_ready",
    "orientation_prior_required",
    "orientation_prior_risk",
    "license_status",
    "manual_license_check_required",
    "notes",
]


def assign_dataset_roles(audit_data: dict[str, Any], results_dir: Path) -> list[dict[str, Any]]:
    inventory = {row.get("dataset_name", ""): row for row in audit_data["external"].get("dataset_inventory_csv", [])}
    roles = [
        {
            "dataset_name": "FVC2004core/test",
            "source_path": "/root/autodl-tmp/cui/bio/data/processed/FVC2004core/test",
            "role": "final_eval_only",
            "allowed_uses": ["final_eval"],
            "final_eval_forbidden": True,
            "supervised_ready": True,
            "ssl_ready": False,
            "orientation_prior_required": True,
            "orientation_prior_risk": "low",
            "notes": "Current Final-D4/R0 final evaluation split; never used for training/pretraining.",
        },
        {
            "dataset_name": "processed_test",
            "source_path": "/root/autodl-tmp/cui/bio/data/processed/test",
            "role": "final_eval_duplicate_or_reserved",
            "allowed_uses": ["excluded_or_reserved"],
            "final_eval_forbidden": True,
            "supervised_ready": False,
            "ssl_ready": False,
            "orientation_prior_required": False,
            "orientation_prior_risk": "low",
            "notes": "Duplicate/reserved copy of FVC2004 current test; excluded from all training/pretraining.",
        },
        {
            "dataset_name": "FVC2004enhance/train",
            "source_path": "/root/autodl-tmp/cui/bio/data/processed/FVC2004enhance/train",
            "role": "current_protocol_finetune",
            "allowed_uses": ["current_protocol_finetune"],
            "final_eval_forbidden": False,
            "supervised_ready": True,
            "ssl_ready": False,
            "orientation_prior_required": True,
            "orientation_prior_risk": "high",
            "notes": "Offline _orig + _augN train set; prior is generated from each standard augmented image.",
        },
        {
            "dataset_name": "processed_train",
            "source_path": "/root/autodl-tmp/cui/bio/data/processed/train",
            "role": "current_protocol_duplicate",
            "allowed_uses": ["excluded_or_reserved"],
            "final_eval_forbidden": True,
            "supervised_ready": False,
            "ssl_ready": False,
            "orientation_prior_required": False,
            "orientation_prior_risk": "high",
            "notes": "Duplicate of FVC2004enhance/train; excluded to avoid double-counting.",
        },
        {
            "dataset_name": "FVC2002",
            "source_path": inventory.get("FVC2002", {}).get("root_path", "/root/autodl-tmp/cui/bio/data/processed/FVC2002"),
            "role": "external_supervised_pretrain+external_ssl_pretrain+orientation_quality_pretrain+cross_database_validation",
            "allowed_uses": ["external_supervised_pretrain", "external_ssl_pretrain", "orientation_quality_pretrain", "cross_database_validation"],
            "final_eval_forbidden": False,
            "supervised_ready": True,
            "ssl_ready": True,
            "orientation_prior_required": True,
            "orientation_prior_risk": "medium",
            "notes": "FVC identities are parsed from DB path and b/m/t/plain finger_impression filenames.",
        },
        {
            "dataset_name": "FVC2006",
            "source_path": inventory.get("FVC2006", {}).get("root_path", "/root/autodl-tmp/cui/bio/data/processed/FVC2006"),
            "role": "external_supervised_pretrain+external_ssl_pretrain+orientation_quality_pretrain+cross_database_validation",
            "allowed_uses": ["external_supervised_pretrain", "external_ssl_pretrain", "orientation_quality_pretrain", "cross_database_validation"],
            "final_eval_forbidden": False,
            "supervised_ready": True,
            "ssl_ready": True,
            "orientation_prior_required": True,
            "orientation_prior_risk": "medium",
            "notes": "FVC identities are parsed from DB path and b/m/t/plain finger_impression filenames.",
        },
        {
            "dataset_name": "NIST14",
            "source_path": inventory.get("NIST14", {}).get("root_path", "/root/autodl-tmp/cui/bio/data/processed/NIST14"),
            "role": "external_ssl_pretrain+orientation_quality_pretrain+robustness_pretrain",
            "allowed_uses": ["external_ssl_pretrain", "orientation_quality_pretrain", "robustness_pretrain"],
            "final_eval_forbidden": False,
            "supervised_ready": False,
            "ssl_ready": True,
            "orientation_prior_required": True,
            "orientation_prior_risk": "medium",
            "notes": "Only sequential record ids observed; excluded from supervised verification training.",
        },
        {
            "dataset_name": "FVC2004merge/raw_FVC2004/raw_FVC2004merge",
            "source_path": "/root/autodl-tmp/cui/bio/data",
            "role": "excluded_or_unsafe",
            "allowed_uses": ["excluded_or_unsafe"],
            "final_eval_forbidden": True,
            "supervised_ready": False,
            "ssl_ready": False,
            "orientation_prior_required": False,
            "orientation_prior_risk": "medium",
            "notes": "Unreadable or label-unusable images from audit; excluded from training.",
        },
    ]
    for row in roles:
        row["license_status"] = "unknown"
        row["manual_license_check_required"] = True
    write_csv(results_dir / "dataset_role_assignment.csv", roles, ROLE_FIELDS)
    write_json(results_dir / "dataset_role_assignment.json", roles)
    return roles


def _source_root(dataset_name: str) -> str:
    roots = {
        "FVC2002": "/root/autodl-tmp/cui/bio/data/processed/FVC2002",
        "FVC2006": "/root/autodl-tmp/cui/bio/data/processed/FVC2006",
        "NIST14": "/root/autodl-tmp/cui/bio/data/processed/NIST14",
        "FVC2004train": "/root/autodl-tmp/cui/bio/data/processed/FVC2004enhance/train",
        "FVC2004test": "/root/autodl-tmp/cui/bio/data/processed/FVC2004core/test",
    }
    return roots.get(dataset_name, "")


def _processed_bucket(dataset_alias: str) -> str:
    if dataset_alias == "FVC2002":
        return "fvc2002_224"
    if dataset_alias == "FVC2006":
        return "fvc2006_224"
    if dataset_alias == "NIST14":
        return "nist14_224"
    return "fvc2004_protocol_224"


def _prior_bucket(dataset_alias: str) -> str:
    if dataset_alias == "FVC2002":
        return "fvc2002"
    if dataset_alias == "FVC2006":
        return "fvc2006"
    if dataset_alias == "NIST14":
        return "nist14"
    return "fvc2004_protocol"


def build_source_rows(audit_data: dict[str, Any], config: dict[str, Any], output_root: Path) -> list[dict[str, Any]]:
    external = audit_data["external"]
    rows: list[dict[str, Any]] = []
    manifests = [
        ("FVC2004train", "current_protocol_finetune", False, False, external.get("manifests__fvc2004_current_train_manifest_csv", [])),
        ("FVC2004test", "final_eval_only", True, False, external.get("manifests__fvc2004_current_test_manifest_csv", [])),
        ("external", "external_pretrain", False, True, external.get("manifests__external_pretrain_manifest_csv", [])),
    ]
    per_dataset_seen: dict[str, int] = {}
    max_per_dataset = config.get("max_samples_per_dataset")
    for alias, default_use, final_forbidden, is_external, manifest_rows in manifests:
        for src in manifest_rows:
            dataset_alias = alias if alias != "external" else src.get("dataset_name", "")
            if max_per_dataset is not None:
                count = per_dataset_seen.get(dataset_alias, 0)
                if count >= int(max_per_dataset):
                    continue
                per_dataset_seen[dataset_alias] = count + 1
            original_path = src.get("image_path", "")
            if dataset_alias not in {"FVC2002", "FVC2006", "NIST14", "FVC2004train", "FVC2004test"}:
                continue
            label = parse_label_fields(src, dataset_alias, default_use)
            supervised_ready = bool(label["supervised_ready"]) and not (dataset_alias == "NIST14")
            ssl_ready = dataset_alias in {"FVC2002", "FVC2006", "NIST14"}
            if dataset_alias == "FVC2004test":
                ssl_ready = False
            if dataset_alias == "FVC2004train":
                ssl_ready = False
            recommended_use = src.get("recommended_use") or default_use
            if dataset_alias == "NIST14":
                recommended_use = "external_ssl_pretrain"
            elif dataset_alias in {"FVC2002", "FVC2006"}:
                recommended_use = "external_pretrain_supervised"
            elif dataset_alias == "FVC2004test":
                recommended_use = "final_eval_only"
            elif dataset_alias == "FVC2004train":
                recommended_use = "current_protocol_finetune"
            sid = safe_id(dataset_alias, original_path, src.get("sha256", ""))
            standard_path = output_root / "processed" / _processed_bucket(dataset_alias) / f"{sid}.png"
            prior_path = output_root / "prior_cache" / _prior_bucket(dataset_alias) / f"{sid}.npz"
            rows.append(
                {
                    "dataset_name": dataset_alias,
                    "source_dataset_root": _source_root(dataset_alias),
                    "original_image_path": original_path,
                    "standard_image_path": str(standard_path),
                    "prior_npz_path": str(prior_path),
                    "debug_preview_path": "",
                    "subject_id": src.get("subject_id", "") if supervised_ready else "",
                    "local_finger_id": label["local_finger_id"],
                    "global_finger_id": label["global_finger_id"],
                    "global_label_int": -1,
                    "impression_id": label["impression_id"],
                    "hand": src.get("hand", ""),
                    "db_name": label["db_name"],
                    "image_width": src.get("image_width", ""),
                    "image_height": src.get("image_height", ""),
                    "image_mode": src.get("image_mode", ""),
                    "original_sha256": src.get("sha256", ""),
                    "standard_sha256": "",
                    "phash": src.get("phash", ""),
                    "identity_parse_confidence": label["identity_parse_confidence"],
                    "recommended_use": recommended_use,
                    "split_recommendation": "",
                    "supervised_ready": supervised_ready,
                    "ssl_ready": ssl_ready,
                    "final_eval_forbidden": final_forbidden,
                    "exclusion_reason": "",
                    "license_status": "unknown",
                    "manual_license_check_required": True,
                    "preprocessing_policy": "grayscale_read_optional_foreground_crop_aspect_resize_pad_224_png",
                    "prior_policy": "generate_from_standard_image_per_sample_no_prior_reuse",
                    "augmentation_policy": "none_generated_policy_defined_only",
                    "safe_id": sid,
                    "standard_required": True,
                    "prior_required": True,
                }
            )

    excluded_rows = external.get("manifests__excluded_or_unsafe_manifest_csv", [])
    for src in excluded_rows:
        original_path = src.get("image_path", "")
        dataset_name = src.get("dataset_name", "")
        reason = src.get("exclusion_reason") or "excluded by previous audit or DataHub role rules"
        rows.append(
            {
                "dataset_name": dataset_name,
                "source_dataset_root": _source_root(dataset_name),
                "original_image_path": original_path,
                "standard_image_path": "",
                "prior_npz_path": "",
                "debug_preview_path": "",
                "subject_id": src.get("subject_id", ""),
                "local_finger_id": "",
                "global_finger_id": "",
                "global_label_int": -1,
                "impression_id": src.get("impression_id", ""),
                "hand": src.get("hand", ""),
                "db_name": "",
                "image_width": src.get("image_width", ""),
                "image_height": src.get("image_height", ""),
                "image_mode": src.get("image_mode", ""),
                "original_sha256": src.get("sha256", ""),
                "standard_sha256": "",
                "phash": src.get("phash", ""),
                "identity_parse_confidence": src.get("identity_parse_confidence", ""),
                "recommended_use": "excluded",
                "split_recommendation": "excluded_or_unsafe",
                "supervised_ready": False,
                "ssl_ready": False,
                "final_eval_forbidden": True,
                "exclusion_reason": reason,
                "license_status": "unknown",
                "manual_license_check_required": True,
                "preprocessing_policy": "not_preprocessed_excluded",
                "prior_policy": "not_generated_excluded",
                "augmentation_policy": "none",
                "safe_id": safe_id(dataset_name or "excluded", original_path, src.get("sha256", "")),
                "standard_required": False,
                "prior_required": False,
            }
        )
    return rows


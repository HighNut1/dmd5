from __future__ import annotations

from pathlib import Path
from typing import Any

from .common import read_csv, read_json, write_json


EXTERNAL_REQUIRED = [
    "dataset_inventory.csv",
    "dataset_identity_summary.csv",
    "dataset_role_decision.csv",
    "fvc2004_test_leakage_audit.json",
    "manifests/external_pretrain_manifest.csv",
    "manifests/external_ssl_manifest.csv",
    "manifests/external_supervised_manifest.csv",
    "manifests/external_validation_manifest.csv",
    "manifests/fvc2004_current_train_manifest.csv",
    "manifests/fvc2004_current_test_manifest.csv",
    "manifests/excluded_or_unsafe_manifest.csv",
]

OFG_REQUIRED = [
    "ofg_data_audit_decision.json",
    "dataloader_transform_audit.json",
]


def load_previous_audits(config: dict[str, Any], results_dir: Path) -> dict[str, Any]:
    external_root = Path(config["external_audit_results"])
    ofg_root = Path(config["ofg_data_audit_results"])
    loaded: list[str] = []
    missing: list[str] = []
    data: dict[str, Any] = {"external": {}, "ofg": {}}

    for rel in EXTERNAL_REQUIRED:
        path = external_root / rel
        key = rel.replace("/", "__").replace(".", "_")
        if path.exists():
            loaded.append(str(path))
            data["external"][key] = read_json(path, {}) if path.suffix == ".json" else read_csv(path)
        else:
            missing.append(str(path))
            data["external"][key] = {} if path.suffix == ".json" else []

    for rel in OFG_REQUIRED:
        path = ofg_root / rel
        key = rel.replace("/", "__").replace(".", "_")
        if path.exists():
            loaded.append(str(path))
            data["ofg"][key] = read_json(path, {})
        else:
            missing.append(str(path))
            data["ofg"][key] = {}

    inventory = data["external"].get("dataset_inventory_csv", [])
    source_roots = {row.get("dataset_name", ""): row.get("root_path", "") for row in inventory}
    external_manifest = data["external"].get("manifests__external_pretrain_manifest_csv", [])
    train_manifest = data["external"].get("manifests__fvc2004_current_train_manifest_csv", [])
    test_manifest = data["external"].get("manifests__fvc2004_current_test_manifest_csv", [])
    excluded_manifest = data["external"].get("manifests__excluded_or_unsafe_manifest_csv", [])
    final_eval_reserved = [
        row.get("image_path", "")
        for row in test_manifest + excluded_manifest
        if row.get("dataset_name") in {"FVC2004core", "processed_test"} or row.get("recommended_use") == "final_eval_forbidden"
    ]
    input_audit = {
        "loaded_previous_audit_files": loaded,
        "missing_previous_audit_files": missing,
        "fallback_scan_used": bool(missing),
        "discovered_dataset_names": sorted(source_roots),
        "source_data_roots": source_roots,
        "current_fvc2004_protocol_paths": {
            "train": "/root/autodl-tmp/cui/bio/data/processed/FVC2004enhance/train",
            "test": "/root/autodl-tmp/cui/bio/data/processed/FVC2004core/test",
            "train_manifest_rows": len(train_manifest),
            "test_manifest_rows": len(test_manifest),
        },
        "external_data_paths": sorted({row.get("image_path", "") for row in external_manifest if row.get("image_path")}),
        "final_eval_reserved_paths": sorted(set(p for p in final_eval_reserved if p)),
    }
    write_json(results_dir / "datahub_input_audit.json", input_audit)
    data["input_audit"] = input_audit
    return data


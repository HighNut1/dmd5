from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


PRIOR_KEYS = ("ori_sin", "ori_cos", "quality", "foreground")


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def audit_manifest(path: Path) -> dict[str, Any]:
    rows = read_csv_rows(path) if path.exists() else []
    readable_images = 0
    readable_priors = 0
    image_224 = 0
    prior_224 = 0
    finite_prior = 0
    prior_keys_ok = 0
    labels_ok = 0
    failures: list[dict[str, str]] = []
    for idx, row in enumerate(rows):
        image_path = Path(row.get("standard_image_path", ""))
        prior_path = Path(row.get("prior_npz_path", ""))
        image_ok = False
        try:
            with Image.open(image_path) as img:
                image_ok = True
                readable_images += 1
                if img.size == (224, 224):
                    image_224 += 1
        except Exception as exc:
            if len(failures) < 20:
                failures.append({"row": str(idx), "field": "standard_image_path", "path": str(image_path), "error": repr(exc)})
        try:
            with np.load(prior_path, allow_pickle=False) as npz:
                has_keys = all(key in npz.files for key in PRIOR_KEYS)
                if has_keys:
                    prior_keys_ok += 1
                    shapes_ok = all(tuple(np.asarray(npz[key]).shape) == (224, 224) for key in PRIOR_KEYS)
                    finite_ok = all(np.isfinite(np.asarray(npz[key])).all() for key in PRIOR_KEYS)
                    if shapes_ok:
                        prior_224 += 1
                    if finite_ok:
                        finite_prior += 1
                    if shapes_ok and finite_ok:
                        readable_priors += 1
                else:
                    raise KeyError(f"missing prior keys: {sorted(set(PRIOR_KEYS) - set(npz.files))}")
        except Exception as exc:
            if len(failures) < 20:
                failures.append({"row": str(idx), "field": "prior_npz_path", "path": str(prior_path), "error": repr(exc)})
        if image_ok and row.get("global_finger_id") and row.get("global_label_int"):
            labels_ok += 1
    return {
        "manifest_path": str(path),
        "row_count": len(rows),
        "readable_standard_image_count": readable_images,
        "readable_prior_count": readable_priors,
        "image_224_count": image_224,
        "prior_keys_ok_count": prior_keys_ok,
        "prior_224_count": prior_224,
        "finite_prior_count": finite_prior,
        "label_global_finger_id_present_count": labels_ok,
        "dataset_name_distribution": _counts(row.get("dataset_name", "") for row in rows),
        "unique_global_fingers": len({row.get("global_finger_id", "") for row in rows if row.get("global_finger_id")}),
        "failures": failures,
    }


def _counts(values) -> dict[str, int]:
    out: dict[str, int] = {}
    for value in values:
        out[value] = out.get(value, 0) + 1
    return dict(sorted(out.items()))


def run_resource_audit(config: dict[str, Any]) -> dict[str, Any]:
    results_dir = Path(config["experiment_root"]) / "results"
    datahub_root = Path(config["datahub_root"])
    train_manifest = Path(config["train_manifest"])
    test_manifest = Path(config["test_manifest"])
    r0_checkpoint = Path(config["r0_checkpoint"])
    final_d4_config = Path(config["final_d4_config"])
    profile_cache = Path(config["profile_cache"])
    adapters = [
        datahub_root / "adapters" / "ofg_prior_dataset.py",
        datahub_root / "adapters" / "standard_rgb_dataset.py",
    ]
    train_audit = audit_manifest(train_manifest)
    test_audit = audit_manifest(test_manifest)
    final_d4_resources = {
        "final_d4_config_found": final_d4_config.exists(),
        "profile_cache_found": profile_cache.exists(),
        "final_d4_config": str(final_d4_config),
        "profile_cache": str(profile_cache),
    }
    gate_reasons: list[str] = []
    if not datahub_root.exists():
        gate_reasons.append("DataHub root missing.")
    for path in [train_manifest, test_manifest, r0_checkpoint, final_d4_config, profile_cache, *adapters]:
        if not path.exists():
            gate_reasons.append(f"required resource missing: {path}")
    for name, audit in [("train", train_audit), ("test", test_audit)]:
        if audit["row_count"] == 0:
            gate_reasons.append(f"{name} manifest has no rows.")
        if audit["readable_standard_image_count"] != audit["row_count"]:
            gate_reasons.append(f"{name} manifest has unreadable standard images.")
        if audit["readable_prior_count"] != audit["row_count"]:
            gate_reasons.append(f"{name} manifest has unreadable or invalid priors.")
        if audit["label_global_finger_id_present_count"] != audit["row_count"]:
            gate_reasons.append(f"{name} manifest has missing label/global_finger_id metadata.")
    payload = {
        "datahub_root": str(datahub_root),
        "datahub_root_found": datahub_root.exists(),
        "train_manifest": train_audit,
        "test_manifest": test_audit,
        "adapters": {str(path): path.exists() for path in adapters},
        "r0_checkpoint": str(r0_checkpoint),
        "r0_checkpoint_found": r0_checkpoint.exists(),
        "final_d4_resources": final_d4_resources,
        "r0_anchors": config.get("anchors", {}),
        "gate_passed": len(gate_reasons) == 0,
        "gate_failed": len(gate_reasons) > 0,
        "gate_reasons": gate_reasons,
    }
    write_json(results_dir / "input_resource_audit.json", payload)
    return payload


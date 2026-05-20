from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image


PRIOR_KEYS = ("ori_sin", "ori_cos", "quality")
ALLOWED_EXTERNAL_DATASETS = {"FVC2002", "FVC2006"}


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _counts(values: Iterable[str]) -> dict[str, int]:
    out: dict[str, int] = {}
    for value in values:
        out[value] = out.get(value, 0) + 1
    return dict(sorted(out.items()))


def _is_readable(path: Path) -> bool:
    try:
        with path.open("rb"):
            return True
    except OSError:
        return False


def audit_manifest(path: Path, *, validate_pixels: bool = True) -> dict[str, Any]:
    rows = read_csv_rows(path) if path.exists() else []
    readable_images = 0
    readable_priors = 0
    image_224 = 0
    prior_224 = 0
    finite_prior = 0
    prior_keys_ok = 0
    failures: list[dict[str, str]] = []
    for idx, row in enumerate(rows):
        image_path = Path(row.get("standard_image_path", ""))
        prior_path = Path(row.get("prior_npz_path", ""))
        try:
            if not _is_readable(image_path):
                raise OSError("not readable")
            with Image.open(image_path) as img:
                readable_images += 1
                if img.size == (224, 224):
                    image_224 += 1
                elif len(failures) < 20:
                    failures.append({"row": str(idx), "field": "standard_image_path", "path": str(image_path), "error": f"shape {img.size} != (224, 224)"})
        except Exception as exc:
            if len(failures) < 20:
                failures.append({"row": str(idx), "field": "standard_image_path", "path": str(image_path), "error": repr(exc)})
        try:
            if not _is_readable(prior_path):
                raise OSError("not readable")
            with np.load(prior_path, allow_pickle=False) as npz:
                missing = sorted(set(PRIOR_KEYS) - set(npz.files))
                if missing:
                    raise KeyError(f"missing prior keys: {missing}")
                prior_keys_ok += 1
                shapes_ok = True
                finite_ok = True
                if validate_pixels:
                    for key in PRIOR_KEYS:
                        arr = np.asarray(npz[key])
                        if tuple(arr.shape) != (224, 224):
                            shapes_ok = False
                        if not np.isfinite(arr).all():
                            finite_ok = False
                if shapes_ok:
                    prior_224 += 1
                if finite_ok:
                    finite_prior += 1
                if shapes_ok and finite_ok:
                    readable_priors += 1
                elif len(failures) < 20:
                    failures.append({"row": str(idx), "field": "prior_npz_path", "path": str(prior_path), "error": "prior shape or finite check failed"})
        except Exception as exc:
            if len(failures) < 20:
                failures.append({"row": str(idx), "field": "prior_npz_path", "path": str(prior_path), "error": repr(exc)})
    return {
        "manifest_path": str(path),
        "row_count": len(rows),
        "readable_standard_image_count": readable_images,
        "readable_prior_count": readable_priors,
        "image_224_count": image_224,
        "prior_keys_ok_count": prior_keys_ok,
        "prior_224_count": prior_224,
        "finite_prior_count": finite_prior,
        "dataset_name_distribution": _counts(row.get("dataset_name", "") for row in rows),
        "unique_global_fingers": len({row.get("global_finger_id", "") for row in rows if row.get("global_finger_id")}),
        "standard_image_path_count": len({row.get("standard_image_path", "") for row in rows if row.get("standard_image_path")}),
        "prior_npz_path_count": len({row.get("prior_npz_path", "") for row in rows if row.get("prior_npz_path")}),
        "failures": failures,
    }


def _row_identity_sets(rows: list[dict[str, str]]) -> dict[str, set[str]]:
    return {
        "standard_image_path": {row.get("standard_image_path", "") for row in rows if row.get("standard_image_path")},
        "original_image_path": {row.get("original_image_path", "") for row in rows if row.get("original_image_path")},
        "standard_sha256": {row.get("standard_sha256", "") for row in rows if row.get("standard_sha256")},
        "global_finger_id": {row.get("global_finger_id", "") for row in rows if row.get("global_finger_id")},
    }


def run_resource_audit(config: dict[str, Any]) -> dict[str, Any]:
    root = Path(config["experiment_root"])
    results_dir = root / "results"
    datahub_root = Path(config["datahub_root"])
    paths = {
        "datahub_root": datahub_root,
        "external_supervised_train": Path(config["external_train_manifest"]),
        "external_supervised_val": Path(config["external_val_manifest"]),
        "fvc2004_finetune_train": Path(config["fvc2004_train_manifest"]),
        "fvc2004_final_test": Path(config["fvc2004_test_manifest"]),
        "standard_rgb_adapter": datahub_root / "adapters" / "standard_rgb_dataset.py",
        "ofg_prior_adapter": datahub_root / "adapters" / "ofg_prior_dataset.py",
        "r0_checkpoint": Path(config["r0_checkpoint"]),
        "final_d4_config": Path(config["final_d4_config"]),
        "profile_cache": Path(config["profile_cache"]),
    }
    gate_reasons: list[str] = []
    existence = {}
    for name, path in paths.items():
        exists = path.exists()
        readable = path.is_dir() if path.is_dir() else _is_readable(path)
        existence[name] = {"path": str(path), "exists": exists, "readable": readable}
        if not exists or not readable:
            gate_reasons.append(f"required resource missing or unreadable: {name} -> {path}")

    audits = {
        "external_supervised_train": audit_manifest(paths["external_supervised_train"]),
        "external_supervised_val": audit_manifest(paths["external_supervised_val"]),
        "fvc2004_finetune_train": audit_manifest(paths["fvc2004_finetune_train"]),
        "fvc2004_final_test": audit_manifest(paths["fvc2004_final_test"]),
    }
    ext_train_rows = read_csv_rows(paths["external_supervised_train"]) if paths["external_supervised_train"].exists() else []
    ext_val_rows = read_csv_rows(paths["external_supervised_val"]) if paths["external_supervised_val"].exists() else []
    final_rows = read_csv_rows(paths["fvc2004_final_test"]) if paths["fvc2004_final_test"].exists() else []
    ext_rows = ext_train_rows + ext_val_rows
    ext_datasets = {row.get("dataset_name", "") for row in ext_rows}
    nist14_rows = [row for row in ext_rows if "NIST14" in row.get("dataset_name", "").upper()]
    external_only_allowed = ext_datasets <= ALLOWED_EXTERNAL_DATASETS
    if not external_only_allowed:
        gate_reasons.append(f"external supervised train/val contains non-FVC2002/FVC2006 datasets: {sorted(ext_datasets)}")
    if nist14_rows:
        gate_reasons.append(f"NIST14 entered supervised train/val: {len(nist14_rows)} rows")

    ext_sets = _row_identity_sets(ext_rows)
    final_sets = _row_identity_sets(final_rows)
    leakage = {key: sorted(ext_sets[key] & final_sets[key])[:20] for key in ext_sets}
    leakage_counts = {key: len(ext_sets[key] & final_sets[key]) for key in ext_sets}
    if any(count > 0 for count in leakage_counts.values()):
        gate_reasons.append(f"FVC2004 final test leakage detected in external train/val: {leakage_counts}")

    for split_name, audit in audits.items():
        if audit["row_count"] == 0:
            gate_reasons.append(f"{split_name} has no rows")
        if audit["readable_standard_image_count"] != audit["row_count"] or audit["image_224_count"] != audit["row_count"]:
            gate_reasons.append(f"{split_name} has unreadable/non-224 standard images")
        if audit["readable_prior_count"] != audit["row_count"] or audit["prior_224_count"] != audit["row_count"] or audit["finite_prior_count"] != audit["row_count"]:
            gate_reasons.append(f"{split_name} has unreadable/non-finite/non-224 priors")

    payload = {
        "resource_paths": existence,
        "manifest_audits": audits,
        "external_supervised_dataset_names": sorted(ext_datasets),
        "external_supervised_only_fvc2002_fvc2006": external_only_allowed,
        "nist14_supervised_forbidden": len(nist14_rows) == 0,
        "fvc2004_final_test_leakage_counts": leakage_counts,
        "fvc2004_final_test_leakage_examples": leakage,
        "fvc2004_final_test_not_in_external_supervised": not any(count > 0 for count in leakage_counts.values()),
        "ssl_used": False,
        "new_augmented_images_generated": False,
        "gate_passed": len(gate_reasons) == 0,
        "gate_failed": len(gate_reasons) > 0,
        "gate_reasons": gate_reasons,
    }
    write_json(results_dir / "input_resource_audit.json", payload)
    return payload

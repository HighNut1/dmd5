from __future__ import annotations

import importlib.util
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from torch.utils.data import DataLoader

from .common import read_csv, write_csv, write_json


def _import_module(path: Path, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import {module_name} from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _check_image(path: str) -> tuple[bool, tuple[int, int] | None, str]:
    try:
        with Image.open(path) as img:
            img.load()
            return True, img.size, ""
    except Exception as exc:
        return False, None, f"{type(exc).__name__}:{exc}"


def _check_prior(path: str, expected_size: tuple[int, int]) -> tuple[bool, str]:
    try:
        with np.load(path, allow_pickle=False) as npz:
            for key in ("ori_sin", "ori_cos", "quality", "foreground", "metadata"):
                if key not in npz:
                    return False, f"missing_key:{key}"
            shape = tuple(npz["quality"].shape)
            if shape != (expected_size[1], expected_size[0]):
                return False, f"shape_mismatch:{shape}!={expected_size[::-1]}"
            for key in ("ori_sin", "ori_cos", "quality"):
                arr = npz[key]
                if np.isnan(arr).any() or np.isinf(arr).any():
                    return False, f"nan_or_inf:{key}"
        return True, ""
    except Exception as exc:
        return False, f"{type(exc).__name__}:{exc}"


def validate_datahub(output_root: Path, config: dict[str, Any], split_leakage: dict[str, Any]) -> dict[str, Any]:
    manifests_dir = output_root / "manifests"
    results_dir = output_root / "results"
    master_path = manifests_dir / "datahub_master_manifest.csv"
    master_rows = read_csv(master_path)
    validation_limit = config.get("validation_sample_limit")
    rows_to_validate = [r for r in master_rows if r.get("standard_image_path") and r.get("prior_npz_path")]
    if validation_limit is not None:
        rows_to_validate = rows_to_validate[: int(validation_limit)]

    image_failures: list[dict[str, str]] = []
    prior_failures: list[dict[str, str]] = []
    for row in rows_to_validate:
        ok, size, err = _check_image(row["standard_image_path"])
        if not ok or size != (224, 224):
            image_failures.append({"path": row["standard_image_path"], "error": err or f"size:{size}"})
            continue
        prior_ok, prior_err = _check_prior(row["prior_npz_path"], size)
        if not prior_ok:
            prior_failures.append({"path": row["prior_npz_path"], "error": prior_err})

    external_supervised = read_csv(manifests_dir / "external_supervised_pretrain_manifest.csv")
    external_ssl = read_csv(manifests_dir / "external_ssl_pretrain_manifest.csv")
    excluded = read_csv(manifests_dir / "excluded_or_unsafe_manifest.csv")
    current_test = read_csv(manifests_dir / "fvc2004_current_test_manifest.csv")
    supervised_datasets = sorted({r.get("dataset_name") for r in external_supervised})
    nist_in_supervised = any(r.get("dataset_name") == "NIST14" for r in external_supervised)
    test_paths = {r.get("original_image_path") for r in current_test}
    fvc2004_test_in_external = bool(test_paths & {r.get("original_image_path") for r in external_supervised + external_ssl})
    excluded_paths = {r.get("original_image_path") for r in excluded}
    training_paths = {r.get("original_image_path") for r in external_supervised + external_ssl}
    excluded_in_training = bool(excluded_paths & training_paths)

    label_to_gid: dict[int, str] = {}
    label_conflicts: list[dict[str, Any]] = []
    gid_counts: Counter[str] = Counter()
    for row in master_rows:
        gid = row.get("global_finger_id", "")
        label_raw = row.get("global_label_int", "-1")
        try:
            label = int(float(label_raw))
        except Exception:
            label = -1
        if gid:
            gid_counts[gid] += 1
        if label >= 0:
            old = label_to_gid.setdefault(label, gid)
            if old != gid:
                label_conflicts.append({"global_label_int": label, "gid_a": old, "gid_b": gid})

    label_rows = [
        {
            "global_finger_id": gid,
            "num_images": count,
            "dataset_name": gid.split("::")[0] if "::" in gid else "",
            "db_name": gid.split("::")[1] if "::" in gid else "",
            "local_finger_id": gid.split("::")[2] if "::" in gid else "",
        }
        for gid, count in sorted(gid_counts.items())
    ]
    write_csv(results_dir / "label_distribution.csv", label_rows)

    adapter_result = smoke_test_adapters(output_root, int(config.get("adapter_smoke_batch_size", 4)))
    validation = {
        "master_manifest_readable": master_path.exists() and len(master_rows) > 0,
        "master_manifest_rows": len(master_rows),
        "standard_images_checked": len(rows_to_validate),
        "standard_image_failures": image_failures[:50],
        "standard_images_readable": not image_failures,
        "prior_files_checked": len(rows_to_validate),
        "prior_failures": prior_failures[:50],
        "prior_files_readable": not prior_failures,
        "fvc2004_current_test_not_in_external_pretrain_manifest": not fvc2004_test_in_external,
        "external_supervised_manifest_only_fvc2002_fvc2006": set(supervised_datasets).issubset({"FVC2002", "FVC2006"}),
        "nist14_not_in_supervised_manifest": not nist_in_supervised,
        "excluded_samples_not_in_training_manifest": not excluded_in_training,
        "global_label_int_conflicts": label_conflicts[:50],
        "global_label_int_no_conflict": not label_conflicts,
        "global_finger_count": len(gid_counts),
        "min_images_per_global_finger": min(gid_counts.values()) if gid_counts else 0,
        "max_images_per_global_finger": max(gid_counts.values()) if gid_counts else 0,
        "split_leakage_check": split_leakage,
        "split_leakage_free": bool(split_leakage.get("leakage_free")),
        "adapter_smoke_test": adapter_result,
        "validation_passed": False,
    }
    validation["validation_passed"] = (
        validation["master_manifest_readable"]
        and validation["standard_images_readable"]
        and validation["prior_files_readable"]
        and validation["fvc2004_current_test_not_in_external_pretrain_manifest"]
        and validation["external_supervised_manifest_only_fvc2002_fvc2006"]
        and validation["nist14_not_in_supervised_manifest"]
        and validation["excluded_samples_not_in_training_manifest"]
        and validation["global_label_int_no_conflict"]
        and validation["split_leakage_free"]
        and adapter_result.get("all_smoke_tests_passed", False)
    )
    write_json(results_dir / "datahub_validation.json", validation)
    write_json(results_dir / "adapter_smoke_test.json", adapter_result)
    return validation


def smoke_test_adapters(output_root: Path, batch_size: int) -> dict[str, Any]:
    adapters_dir = output_root / "adapters"
    manifests_dir = output_root / "manifests"
    result: dict[str, Any] = {"tests": {}, "all_smoke_tests_passed": False}
    try:
        rgb_mod = _import_module(adapters_dir / "standard_rgb_dataset.py", "datahub_standard_rgb_dataset")
        ofg_mod = _import_module(adapters_dir / "ofg_prior_dataset.py", "datahub_ofg_prior_dataset")
        ssl_mod = _import_module(adapters_dir / "ssl_pair_dataset.py", "datahub_ssl_pair_dataset")

        rgb_ds = rgb_mod.StandardRGBDataset(manifests_dir / "fvc2004_current_train_manifest.csv", require_label=True)
        rgb_batch = next(iter(DataLoader(rgb_ds, batch_size=min(batch_size, len(rgb_ds)), shuffle=True)))
        result["tests"]["standard_rgb_dataset"] = {
            "ok": True,
            "dataset_len": len(rgb_ds),
            "image_batch_shape": list(rgb_batch[0].shape),
        }

        ofg_ds = ofg_mod.OFGPriorDataset(manifests_dir / "external_supervised_pretrain_manifest.csv", require_prior=True)
        ofg_batch = next(iter(DataLoader(ofg_ds, batch_size=min(batch_size, len(ofg_ds)), shuffle=True)))
        result["tests"]["ofg_prior_dataset"] = {
            "ok": True,
            "dataset_len": len(ofg_ds),
            "image_batch_shape": list(ofg_batch[0].shape),
            "ori_sin_batch_shape": list(ofg_batch[1].shape),
            "quality_batch_shape": list(ofg_batch[3].shape),
        }

        ssl_ds = ssl_mod.SSLPairDataset(manifests_dir / "external_ssl_pretrain_manifest.csv", use_prior=False)
        ssl_batch = next(iter(DataLoader(ssl_ds, batch_size=min(batch_size, len(ssl_ds)), shuffle=True)))
        result["tests"]["ssl_pair_dataset"] = {
            "ok": True,
            "dataset_len": len(ssl_ds),
            "view1_batch_shape": list(ssl_batch[0].shape),
            "view2_batch_shape": list(ssl_batch[1].shape),
        }
        result["all_smoke_tests_passed"] = True
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}:{exc}"
        result["all_smoke_tests_passed"] = False
    return result


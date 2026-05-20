from __future__ import annotations

import importlib.util
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .load_datahub import RESULTS_DIR, write_csv, write_json


def _load_module(module_name: str, path: Path):
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _shape(value: Any) -> list[int]:
    if hasattr(value, "shape"):
        return [int(x) for x in value.shape]
    return []


def _finite_tensor(value: torch.Tensor) -> bool:
    return bool(torch.isfinite(value).all().item())


def run_adapter_smoke(manifests: dict[str, Path], adapters: dict[str, Path]) -> dict[str, Any]:
    random.seed(123)
    np.random.seed(123)
    torch.manual_seed(123)
    sample_rows: list[dict[str, Any]] = []
    checks: dict[str, Any] = {}

    try:
        standard_mod = _load_module("datahub_standard_rgb_dataset", adapters["standard_rgb_dataset"])
        ofg_mod = _load_module("datahub_ofg_prior_dataset", adapters["ofg_prior_dataset"])
        ssl_mod = _load_module("datahub_ssl_pair_dataset", adapters["ssl_pair_dataset"])
        checks["modules_loaded"] = True
    except Exception as exc:
        payload = {"passed": False, "modules_loaded": False, "error": repr(exc)}
        write_json(RESULTS_DIR / "adapter_smoke_test.json", payload)
        write_csv(RESULTS_DIR / "adapter_sample_shapes.csv", [])
        return payload

    def standard_case(case_name: str, manifest_key: str) -> bool:
        ds = standard_mod.StandardRGBDataset(manifests[manifest_key], require_label=True)
        image, label, metadata = ds[0]
        ok = (
            list(image.shape) == [3, 224, 224]
            and isinstance(label, int)
            and {"standard_image_path", "global_finger_id", "dataset_name"}.issubset(metadata)
            and _finite_tensor(image)
        )
        sample_rows.append(
            {
                "adapter": "standard_rgb_dataset",
                "case_name": case_name,
                "manifest": manifest_key,
                "dataset_length": len(ds),
                "image_shape": _shape(image),
                "label": label,
                "dataset_name": metadata.get("dataset_name"),
                "global_finger_id": metadata.get("global_finger_id"),
                "finite": _finite_tensor(image),
                "passed": ok,
            }
        )
        checks[case_name] = ok
        return ok

    def ofg_case(case_name: str, manifest_key: str) -> bool:
        ds = ofg_mod.OFGPriorDataset(manifests[manifest_key], require_prior=True)
        image, ori_sin, ori_cos, quality, label, metadata = ds[0]
        prior_ok = all(list(x.shape) == [1, 224, 224] and _finite_tensor(x) for x in [ori_sin, ori_cos, quality])
        ok = list(image.shape) == [3, 224, 224] and prior_ok and isinstance(label, int) and label >= 0
        sample_rows.append(
            {
                "adapter": "ofg_prior_dataset",
                "case_name": case_name,
                "manifest": manifest_key,
                "dataset_length": len(ds),
                "image_shape": _shape(image),
                "ori_sin_shape": _shape(ori_sin),
                "ori_cos_shape": _shape(ori_cos),
                "quality_shape": _shape(quality),
                "label": label,
                "dataset_name": metadata.get("dataset_name"),
                "global_finger_id": metadata.get("global_finger_id"),
                "finite": _finite_tensor(image) and prior_ok,
                "passed": ok,
            }
        )
        checks[case_name] = ok
        return ok

    def ssl_case(case_name: str, sample_nist14: bool = False) -> bool:
        ds = ssl_mod.SSLPairDataset(manifests["external_ssl_train_split"], use_prior=False)
        idx = 0
        if sample_nist14:
            for i, row in enumerate(ds.rows):
                if row.get("dataset_name") == "NIST14":
                    idx = i
                    break
        view1, view2, metadata = ds[idx]
        ok = list(view1.shape) == [3, 224, 224] and list(view2.shape) == [3, 224, 224] and _finite_tensor(view1) and _finite_tensor(view2)
        if sample_nist14:
            ok = ok and metadata.get("dataset_name") == "NIST14"
        sample_rows.append(
            {
                "adapter": "ssl_pair_dataset",
                "case_name": case_name,
                "manifest": "external_ssl_train_split",
                "dataset_length": len(ds),
                "sample_index": idx,
                "view1_shape": _shape(view1),
                "view2_shape": _shape(view2),
                "dataset_name": metadata.get("dataset_name"),
                "global_finger_id": metadata.get("global_finger_id"),
                "finite": _finite_tensor(view1) and _finite_tensor(view2),
                "passed": ok,
            }
        )
        checks[case_name] = ok
        return ok

    all_ok = True
    for case_name, manifest_key in [
        ("standard_fvc2004_current_finetune_train", "fvc2004_current_finetune_train"),
        ("standard_external_supervised_train", "external_supervised_train_split"),
    ]:
        try:
            all_ok = standard_case(case_name, manifest_key) and all_ok
        except Exception as exc:
            checks[case_name] = {"passed": False, "error": repr(exc)}
            all_ok = False
    for case_name, manifest_key in [
        ("ofg_fvc2004_current_finetune_train", "fvc2004_current_finetune_train"),
        ("ofg_fvc2004_current_final_test", "fvc2004_current_final_test"),
    ]:
        try:
            all_ok = ofg_case(case_name, manifest_key) and all_ok
        except Exception as exc:
            checks[case_name] = {"passed": False, "error": repr(exc)}
            all_ok = False
    for case_name, sample_nist14 in [("ssl_external_ssl_train", False), ("ssl_external_ssl_train_nist14", True)]:
        try:
            all_ok = ssl_case(case_name, sample_nist14=sample_nist14) and all_ok
        except Exception as exc:
            checks[case_name] = {"passed": False, "error": repr(exc)}
            all_ok = False

    payload = {
        "passed": bool(all_ok),
        "checks": checks,
        "sample_count": len(sample_rows),
        "prior_default_disabled_for_ssl": True,
    }
    write_json(RESULTS_DIR / "adapter_smoke_test.json", payload)
    write_csv(RESULTS_DIR / "adapter_sample_shapes.csv", sample_rows)
    return payload


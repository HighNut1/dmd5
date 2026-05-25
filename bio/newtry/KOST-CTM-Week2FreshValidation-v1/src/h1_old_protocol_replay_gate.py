"""H1 old-protocol replay gate for the Week2D method-specific decision."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import auc, roc_curve

from . import BIO_ROOT, ROOT, rel_path, write_json
from . import h1_arbitrary_exporter
from .model_resource_resolver import H1_REF_TEST


EXPECTED = {
    "EER": 0.07242364532019703,
    "full1024": 0.07799671592775041,
    "allpairs": 0.09170258620689656,
    "unknown": 8.210180623973729e-06,
    "revocation": 0.409233455657959,
}
NOBIN_CONFIG = BIO_ROOT / "NoBinarization-Diagnostic-v1/configs/no_binarization_default.json"
DISTANCE_METRICS = BIO_ROOT / "NoBinarization-Diagnostic-v1/src/distance_metrics.py"


def _load_dm() -> Any:
    spec = importlib.util.spec_from_file_location("week2d_h1_distance_metrics", DISTANCE_METRICS)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {DISTANCE_METRICS}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["week2d_h1_distance_metrics"] = module
    spec.loader.exec_module(module)
    return module


def _eer(distances: np.ndarray, labels: np.ndarray) -> float | None:
    if distances.size == 0 or np.unique(labels).size < 2:
        return None
    fpr, tpr, _ = roc_curve(labels.astype(np.int8), -distances.astype(np.float32))
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fpr - fnr)))
    return float(fpr[idx])


def _rows_from_reference() -> list[dict[str, Any]]:
    with np.load(H1_REF_TEST, allow_pickle=False) as data:
        return [
            {
                "path": str(data["image_paths"][i]),
                "standard_image_path": str(data["image_paths"][i]),
                "finger_id": str(data["user_ids"][i]),
                "impression_id": str(data["impression_ids"][i]),
                "split": "old_h1_reference_test",
            }
            for i in range(int(data["prebinary_z"].shape[0]))
        ]


def _load_or_export(allow_cpu: bool) -> tuple[dict[str, Any], dict[str, Any]]:
    out = ROOT / "cache/alignment/old_reference_test_h1_new_export.npz"
    report_path = ROOT / "results/old_reference_test_h1_export_report.json"
    if not out.exists():
        h1_arbitrary_exporter.export_rows(_rows_from_reference(), out, report_path, allow_cpu=allow_cpu, batch_size=64, export_name="old_h1_reference_test")
    with np.load(out, allow_pickle=False) as data:
        export = {
            "z": data["prebinary_z"].astype(np.float32),
            "hard": data["hard_binary"].astype(np.int8),
            "user_ids": data["user_ids"].astype(str),
            "impression_ids": data["impression_ids"].astype(str),
            "image_paths": data["image_paths"].astype(str),
            "path": out,
        }
    report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}
    return export, report


def _selected_hamming(data: dict[str, Any], use_full1024: bool = False) -> tuple[float | None, float | None]:
    dm = _load_dm()
    users = data["user_ids"].astype(str)
    impressions = data["impression_ids"].astype(str)
    left, right, labels = dm.protocol_pairs(users, impressions)
    all_left, all_right, all_labels = dm.all_pairs(users)
    bits = data["hard"].astype(bool)
    if use_full1024:
        scores = np.mean(bits[left] != bits[right], axis=1, dtype=np.float32)
        all_scores = np.mean(bits[all_left] != bits[all_right], axis=1, dtype=np.float32)
    else:
        config = json.loads(NOBIN_CONFIG.read_text(encoding="utf-8"))
        selected, _ = dm.selected_indices_by_user(users, config, int(bits.shape[1]))
        scores = np.empty(left.shape[0], dtype=np.float32)
        all_scores = np.empty(all_left.shape[0], dtype=np.float32)
        for i, (lidx, ridx) in enumerate(zip(left, right)):
            sel = selected[str(users[lidx])]
            scores[i] = np.mean(bits[lidx, sel] != bits[ridx, sel], dtype=np.float32)
        for i, (lidx, ridx) in enumerate(zip(all_left, all_right)):
            sel = selected[str(users[lidx])]
            all_scores[i] = np.mean(bits[lidx, sel] != bits[ridx, sel], dtype=np.float32)
    return _eer(scores, labels), _eer(all_scores, all_labels)


def run(allow_cpu: bool = True) -> dict[str, Any]:
    if not H1_REF_TEST.exists():
        payload = {"h1_replay_pass": False, "reason": "missing H1 reference NPZ"}
        write_json(ROOT / "results/h1_old_protocol_replay_gate.json", payload)
        return payload
    export, report = _load_or_export(allow_cpu)
    with np.load(H1_REF_TEST, allow_pickle=False) as ref:
        ref_z = ref["prebinary_z"].astype(np.float32)
        ref_paths = ref["image_paths"].astype(str)
    path_order_match = list(ref_paths) == list(export["image_paths"])
    shape_match = tuple(ref_z.shape) == tuple(export["z"].shape)
    diff = export["z"].astype(np.float64) - ref_z.astype(np.float64)
    embedding_mae = float(np.mean(np.abs(diff)))
    embedding_max = float(np.max(np.abs(diff)))
    eer, allpairs = _selected_hamming(export, use_full1024=False)
    full1024, _ = _selected_hamming(export, use_full1024=True)
    payload = {
        "expected": EXPECTED,
        "actual": {"EER": eer, "full1024": full1024, "allpairs": allpairs},
        "diffs": {
            "EER": abs(float(eer) - EXPECTED["EER"]) if eer is not None else None,
            "full1024": abs(float(full1024) - EXPECTED["full1024"]) if full1024 is not None else None,
            "allpairs": abs(float(allpairs) - EXPECTED["allpairs"]) if allpairs is not None else None,
            "embedding_MAE": embedding_mae,
            "embedding_max_abs_diff": embedding_max,
        },
        "path_order_match": path_order_match,
        "shape_match": shape_match,
        "export_report": report,
        "fresh_dataset_used_for_tolerance": False,
        "final_or_fresh_data_used_for_tolerance": False,
        "h1_replay_pass": bool(
            shape_match
            and path_order_match
            and eer is not None
            and allpairs is not None
            and abs(float(eer) - EXPECTED["EER"]) <= 1e-6
            and abs(float(allpairs) - EXPECTED["allpairs"]) <= 1e-6
        ),
        "blocking_scope": "H1 fresh baseline only; does not block final KOST validation",
    }
    if not payload["h1_replay_pass"]:
        payload["reason"] = "H1 old protocol replay did not meet exact EER/allpairs tolerance"
    write_json(ROOT / "results/h1_old_protocol_replay_gate.json", payload)
    return payload

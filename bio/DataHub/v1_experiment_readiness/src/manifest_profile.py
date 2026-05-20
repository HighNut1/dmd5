from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .load_datahub import RESULTS_DIR, read_csv_rows, to_bool, to_int, write_csv


REQUIRED_PRIOR_KEYS = ("ori_sin", "ori_cos", "quality")


def _readable_image(path_text: str, cache: dict[str, bool]) -> bool:
    if not path_text:
        return False
    if path_text in cache:
        return cache[path_text]
    path = Path(path_text)
    ok = False
    try:
        with Image.open(path) as img:
            img.verify()
        ok = True
    except Exception:
        ok = False
    cache[path_text] = ok
    return ok


def _readable_prior(path_text: str, cache: dict[str, bool]) -> bool:
    if not path_text:
        return False
    if path_text in cache:
        return cache[path_text]
    path = Path(path_text)
    ok = False
    try:
        with np.load(path, allow_pickle=False) as npz:
            ok = all(key in npz.files for key in REQUIRED_PRIOR_KEYS)
            if ok:
                ok = all(tuple(npz[key].shape) == (224, 224) for key in REQUIRED_PRIOR_KEYS)
    except Exception:
        ok = False
    cache[path_text] = ok
    return ok


def _labels(rows: list[dict[str, str]]) -> list[int]:
    out: list[int] = []
    for row in rows:
        label = to_int(row.get("global_label_int"), -1)
        if label >= 0:
            out.append(label)
    return out


def _labels_contiguous(labels: list[int]) -> bool:
    if not labels:
        return False
    uniq = sorted(set(labels))
    return uniq == list(range(uniq[0], uniq[-1] + 1))


def profile_manifests(manifests: dict[str, Path]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    image_cache: dict[str, bool] = {}
    prior_cache: dict[str, bool] = {}
    profiles: list[dict[str, Any]] = []
    label_summary: dict[str, Any] = {}

    for name, path in manifests.items():
        if not path.exists():
            profiles.append({"manifest_name": name, "manifest_path": str(path), "missing": True})
            continue
        rows = read_csv_rows(path)
        labels = _labels(rows)
        dataset_dist = Counter(row.get("dataset_name", "") for row in rows)
        finger_values = {row.get("global_finger_id", "") for row in rows if row.get("global_finger_id")}
        supervised_ready = sum(1 for row in rows if to_bool(row.get("supervised_ready")))
        ssl_ready = sum(1 for row in rows if to_bool(row.get("ssl_ready")))
        final_forbidden = sum(1 for row in rows if to_bool(row.get("final_eval_forbidden")))
        image_ok = sum(1 for row in rows if _readable_image(row.get("standard_image_path", ""), image_cache))
        prior_ok = sum(1 for row in rows if _readable_prior(row.get("prior_npz_path", ""), prior_cache))
        examples = [
            {
                "dataset_name": row.get("dataset_name"),
                "standard_image_path": row.get("standard_image_path"),
                "prior_npz_path": row.get("prior_npz_path"),
                "global_finger_id": row.get("global_finger_id"),
                "global_label_int": row.get("global_label_int"),
            }
            for row in rows[:3]
        ]
        label_min = min(labels) if labels else None
        label_max = max(labels) if labels else None
        profile = {
            "manifest_name": name,
            "manifest_path": str(path),
            "missing": False,
            "image_count": len(rows),
            "readable_standard_image_count": image_ok,
            "readable_prior_count": prior_ok,
            "unique_global_fingers": len(finger_values),
            "unique_global_label_int": len(set(labels)),
            "dataset_name_distribution": dict(sorted(dataset_dist.items())),
            "supervised_ready_count": supervised_ready,
            "ssl_ready_count": ssl_ready,
            "final_eval_forbidden_count": final_forbidden,
            "label_min": label_min,
            "label_max": label_max,
            "labels_contiguous": _labels_contiguous(labels),
            "num_classes_needed": (label_max + 1) if label_max is not None else 0,
            "examples": examples,
        }
        profiles.append(profile)
        label_summary[name] = {
            "image_count": len(rows),
            "unique_labels": len(set(labels)),
            "label_min": label_min,
            "label_max": label_max,
            "labels_contiguous": profile["labels_contiguous"],
            "num_classes_needed_if_using_global_label_int": profile["num_classes_needed"],
            "dataset_name_distribution": profile["dataset_name_distribution"],
        }

    write_csv(
        RESULTS_DIR / "manifest_profile.csv",
        profiles,
        [
            "manifest_name",
            "manifest_path",
            "missing",
            "image_count",
            "readable_standard_image_count",
            "readable_prior_count",
            "unique_global_fingers",
            "unique_global_label_int",
            "dataset_name_distribution",
            "supervised_ready_count",
            "ssl_ready_count",
            "final_eval_forbidden_count",
            "label_min",
            "label_max",
            "labels_contiguous",
            "num_classes_needed",
            "examples",
        ],
    )
    (RESULTS_DIR / "label_space_summary.json").write_text(
        json.dumps(label_summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return profiles, label_summary


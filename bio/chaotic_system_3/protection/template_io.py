from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def save_json(obj: dict[str, Any], save_path: Path) -> None:
    save_path.parent.mkdir(parents=True, exist_ok=True)
    with open(save_path, "w", encoding="utf-8") as handle:
        json.dump(obj, handle, indent=2, ensure_ascii=False)


def save_template_bundle(
    save_path: Path,
    scheme: str,
    templates: np.ndarray,
    user_ids: np.ndarray,
    impression_ids: np.ndarray,
    variants: np.ndarray,
    image_paths: np.ndarray,
    metadata: dict[str, Any],
    extra_arrays: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    extra_arrays = extra_arrays or {}
    save_path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "templates": np.asarray(templates),
        "user_ids": np.asarray(user_ids, dtype=np.str_),
        "impression_ids": np.asarray(impression_ids, dtype=np.int32),
        "variants": np.asarray(variants, dtype=np.str_),
        "image_paths": np.asarray(image_paths, dtype=np.str_),
    }
    for key, value in extra_arrays.items():
        payload[key] = np.asarray(value)

    np.savez_compressed(save_path, **payload)

    summary = {
        "scheme": scheme,
        "output": str(save_path),
        "num_records": int(len(payload["user_ids"])),
        "template_shape": list(np.asarray(templates).shape),
    }
    for key, value in extra_arrays.items():
        summary[f"{key}_shape"] = list(np.asarray(value).shape)
    summary.update(metadata)
    save_json(summary, save_path.with_suffix(".json"))
    return summary


def load_template_bundle(npz_path: Path) -> dict[str, np.ndarray]:
    with np.load(npz_path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}

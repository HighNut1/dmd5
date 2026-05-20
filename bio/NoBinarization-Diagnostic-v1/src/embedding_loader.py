from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class LoadedEmbedding:
    method_id: str
    source_experiment: str
    source_family: str
    checkpoint_tag: str
    train_npz: str
    test_npz: str
    z_train: np.ndarray
    z_test: np.ndarray
    soft_test: np.ndarray
    hard_test: np.ndarray
    labels_test: np.ndarray
    user_ids_test: np.ndarray
    impression_ids_test: np.ndarray
    paths_test: np.ndarray
    valid_for_eval: bool
    inventory_row: dict[str, Any]


def append_csv(path: Path, row: dict[str, Any], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        writer.writerow({key: row.get(key, "") for key in fieldnames})


def _load_npz(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return {key: np.asarray(data[key]) for key in data.files}


def _first_2d(data: dict[str, np.ndarray], names: list[str]) -> tuple[str | None, np.ndarray | None]:
    for name in names:
        if name in data and data[name].ndim == 2:
            return name, data[name].astype(np.float32, copy=False)
    return None, None


def _first_1d(data: dict[str, np.ndarray], names: list[str]) -> tuple[str | None, np.ndarray | None]:
    for name in names:
        if name in data and data[name].ndim == 1:
            return name, np.asarray(data[name])
    return None, None


def _recover_user_from_path(path: str) -> str:
    name = Path(path).name
    match = re.search(r"_(\d{3})_", f"_{name}_")
    if match:
        return match.group(1)
    match = re.search(r"(\d{3})[_-]\d+", name)
    return match.group(1) if match else ""


def _recover_impression_from_path(path: str) -> int:
    name = Path(path).name
    match = re.search(r"_(\d{3})_(\d+)", f"_{name}")
    if match:
        return int(match.group(2))
    match = re.search(r"\d{3}[_-](\d+)", name)
    return int(match.group(1)) if match else 1


def _parse_metadata_array(arr: np.ndarray | None) -> list[dict[str, Any]]:
    if arr is None:
        return []
    out: list[dict[str, Any]] = []
    for item in arr.astype(str):
        try:
            parsed = json.loads(item)
            out.append(parsed if isinstance(parsed, dict) else {})
        except json.JSONDecodeError:
            out.append({})
    return out


def _labels_and_ids(data: dict[str, np.ndarray], n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]:
    _label_name, labels = _first_1d(data, ["labels", "local_labels", "finger_ids"])
    _user_name, user_ids = _first_1d(data, ["user_ids", "finger_ids", "global_finger_ids"])
    _imp_name, impression_ids = _first_1d(data, ["impression_ids"])
    _path_name, paths = _first_1d(data, ["paths", "image_paths", "original_image_paths"])
    metadata = _parse_metadata_array(data.get("metadata_json", data.get("metadata")))
    if paths is None:
        paths = np.asarray([""] * n, dtype="<U1")
    paths = paths.astype(str)
    if user_ids is None or len(user_ids) != n:
        recovered: list[str] = []
        for idx in range(n):
            meta = metadata[idx] if idx < len(metadata) else {}
            recovered.append(str(meta.get("local_finger_id") or meta.get("user_id") or meta.get("global_finger_id") or _recover_user_from_path(str(paths[idx]))))
        user_ids = np.asarray(recovered, dtype="<U128")
    else:
        user_ids = user_ids.astype(str)
    if impression_ids is None or len(impression_ids) != n:
        recovered_imp: list[int] = []
        for idx in range(n):
            meta = metadata[idx] if idx < len(metadata) else {}
            try:
                recovered_imp.append(int(float(meta.get("impression_id", "") or _recover_impression_from_path(str(paths[idx])))))
            except (TypeError, ValueError):
                recovered_imp.append(1)
        impression_ids = np.asarray(recovered_imp, dtype=np.int64)
    else:
        impression_ids = impression_ids.astype(np.int64, copy=False)
    if labels is None or len(labels) != n:
        label_map = {user: i for i, user in enumerate(sorted(set(user_ids.astype(str))))}
        labels = np.asarray([label_map[str(user)] for user in user_ids], dtype=np.int64)
    else:
        labels = labels.astype(np.int64, copy=False)
    valid = len(user_ids) == n and len(impression_ids) == n and len(labels) == n and len(set(user_ids.astype(str))) > 1
    return labels, user_ids, impression_ids, paths, bool(valid)


def load_embedding_source(source: dict[str, Any], beta: float) -> LoadedEmbedding:
    train = _load_npz(source["train_npz"])
    test = _load_npz(source["test_npz"])
    train_field, z_train = _first_2d(train, ["prebinary_z", "prebinary", "z", "embeddings", "norm_embeddings"])
    test_field, z_test = _first_2d(test, ["prebinary_z", "prebinary", "z", "embeddings", "norm_embeddings"])
    if z_train is None or z_test is None:
        raise ValueError(f"missing prebinary/z fields for {source['method_id']}")
    _soft_field, soft = _first_2d(test, ["soft_binary"])
    if soft is None:
        soft = np.tanh(float(beta) * z_test).astype(np.float32, copy=False)
    _hard_field, hard = _first_2d(test, ["hard_binary"])
    if hard is None:
        hard = (z_test >= 0.0).astype(np.int8)
    else:
        hard = (hard >= 0).astype(np.int8)
    labels, user_ids, impression_ids, paths, valid_meta = _labels_and_ids(test, int(z_test.shape[0]))
    valid = bool(valid_meta and z_test.ndim == 2 and z_test.shape[0] == 240)
    row = {
        "method_id": source["method_id"],
        "source_experiment": source.get("source_experiment", ""),
        "source_family": source.get("source_family", ""),
        "checkpoint_tag": source.get("checkpoint_tag", ""),
        "train_npz": source["train_npz"],
        "test_npz": source["test_npz"],
        "num_train": int(z_train.shape[0]),
        "num_test": int(z_test.shape[0]),
        "z_shape": str(tuple(z_test.shape)),
        "prebinary_field": test_field,
        "has_prebinary": bool(test_field is not None),
        "has_hard_binary": "hard_binary" in test,
        "has_soft_binary": "soft_binary" in test,
        "has_labels": "labels" in test or "user_ids" in test,
        "valid_for_eval": valid,
    }
    return LoadedEmbedding(
        method_id=source["method_id"],
        source_experiment=source.get("source_experiment", ""),
        source_family=source.get("source_family", ""),
        checkpoint_tag=source.get("checkpoint_tag", ""),
        train_npz=source["train_npz"],
        test_npz=source["test_npz"],
        z_train=z_train,
        z_test=z_test,
        soft_test=soft,
        hard_test=hard,
        labels_test=labels,
        user_ids_test=user_ids.astype(str),
        impression_ids_test=impression_ids,
        paths_test=paths,
        valid_for_eval=valid,
        inventory_row=row,
    )


def load_all_embeddings(config: dict[str, Any]) -> list[LoadedEmbedding]:
    rows: list[LoadedEmbedding] = []
    sources = list(config["sources"])
    max_sources = int(config.get("quick_max_sources", 0) or 0)
    if max_sources > 0:
        sources = sources[:max_sources]
    inventory_path = Path(config["experiment_root"]) / "results" / "embedding_inventory.csv"
    if inventory_path.exists():
        inventory_path.unlink()
    fields = [
        "method_id",
        "source_experiment",
        "source_family",
        "checkpoint_tag",
        "train_npz",
        "test_npz",
        "num_train",
        "num_test",
        "z_shape",
        "prebinary_field",
        "has_prebinary",
        "has_hard_binary",
        "has_soft_binary",
        "has_labels",
        "valid_for_eval",
    ]
    for source in sources:
        try:
            item = load_embedding_source(source, beta=float(config.get("eval_beta_default", 31.0)))
            rows.append(item)
            append_csv(inventory_path, item.inventory_row, fields)
        except Exception as exc:
            row = {
                "method_id": source["method_id"],
                "source_experiment": source.get("source_experiment", ""),
                "source_family": source.get("source_family", ""),
                "checkpoint_tag": source.get("checkpoint_tag", ""),
                "train_npz": source["train_npz"],
                "test_npz": source["test_npz"],
                "num_train": 0,
                "num_test": 0,
                "z_shape": "",
                "prebinary_field": "",
                "has_prebinary": False,
                "has_hard_binary": False,
                "has_soft_binary": False,
                "has_labels": False,
                "valid_for_eval": False,
                "error": repr(exc),
            }
            append_csv(inventory_path, row, fields)
    return [row for row in rows if row.valid_for_eval]

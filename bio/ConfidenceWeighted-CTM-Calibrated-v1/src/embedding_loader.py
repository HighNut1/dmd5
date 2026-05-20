from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class EmbeddingSplit:
    z: np.ndarray | None
    hard_binary: np.ndarray | None
    labels: np.ndarray
    local_finger_ids: np.ndarray
    global_finger_ids: np.ndarray
    paths: np.ndarray
    z_field: str
    has_exact_z: bool
    has_hard_binary: bool
    labels_available: bool
    finger_ids_available: bool


@dataclass
class LoadedSource:
    source_id: str
    source_name: str
    checkpoint: str
    source_family: str
    train_npz: str
    test_npz: str
    train: EmbeddingSplit
    test: EmbeddingSplit
    valid_for_weighted: bool
    z_dim: int


def _load_npz(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=True) as data:
        return {key: np.asarray(data[key]) for key in data.files}


def _first_2d(data: dict[str, np.ndarray], names: list[str]) -> tuple[str, np.ndarray | None, bool]:
    exact = {"prebinary_z", "prebinary", "z"}
    for name in names:
        if name in data and data[name].ndim == 2:
            return name, data[name].astype(np.float32, copy=False), name in exact
    return "", None, False


def _first_1d(data: dict[str, np.ndarray], names: list[str]) -> tuple[str, np.ndarray | None]:
    for name in names:
        if name in data and data[name].ndim == 1:
            return name, np.asarray(data[name])
    return "", None


def _parse_metadata(data: dict[str, np.ndarray], n: int) -> list[dict[str, Any]]:
    arr = data.get("metadata_json", data.get("metadata"))
    if arr is None:
        return [{} for _ in range(n)]
    out: list[dict[str, Any]] = []
    for item in arr.astype(str):
        try:
            parsed = json.loads(item)
            out.append(parsed if isinstance(parsed, dict) else {})
        except json.JSONDecodeError:
            out.append({})
    while len(out) < n:
        out.append({})
    return out[:n]


def _recover_local_from_path(path: str) -> str:
    name = Path(path).name
    match = re.search(r"(?:^|_)(\d{3})[_-]\d+", name)
    return match.group(1) if match else ""


def _default_global(local_id: str, split_name: str) -> str:
    if not local_id:
        return ""
    if split_name == "train":
        return f"FVC2004train::train::{local_id}"
    return f"FVC2004test::test::{local_id}"


def _split_payload(path: str, split_name: str) -> EmbeddingSplit:
    data = _load_npz(path)
    z_field, z, has_exact_z = _first_2d(data, ["prebinary_z", "prebinary", "z", "embeddings", "norm_embeddings"])
    n = int(z.shape[0]) if z is not None else int(next(iter(data.values())).shape[0])
    _path_field, paths = _first_1d(data, ["paths", "image_paths", "standard_image_paths", "original_image_paths"])
    if paths is None or len(paths) != n:
        paths = np.asarray([""] * n, dtype="<U1")
    paths = paths.astype(str)
    metadata = _parse_metadata(data, n)
    label_field, labels = _first_1d(data, ["labels", "local_labels", "finger_ids"])
    local_field, local_ids = _first_1d(data, ["local_finger_ids", "user_ids", "finger_ids"])
    global_field, global_ids = _first_1d(data, ["global_finger_ids"])
    if local_ids is None or len(local_ids) != n:
        recovered = []
        for idx in range(n):
            meta = metadata[idx]
            recovered.append(str(meta.get("local_finger_id") or meta.get("user_id") or _recover_local_from_path(str(paths[idx]))))
        local_ids = np.asarray(recovered, dtype="<U128")
    else:
        local_ids = local_ids.astype(str)
    if global_ids is None or len(global_ids) != n:
        recovered_global = []
        for idx in range(n):
            meta = metadata[idx]
            local_id = str(local_ids[idx])
            recovered_global.append(str(meta.get("global_finger_id") or _default_global(local_id, split_name)))
        global_ids = np.asarray(recovered_global, dtype="<U160")
    else:
        global_ids = global_ids.astype(str)
    if labels is None or len(labels) != n:
        mapping = {gid: i for i, gid in enumerate(sorted(set(global_ids.astype(str))))}
        labels = np.asarray([mapping[str(gid)] for gid in global_ids], dtype=np.int64)
    else:
        labels = labels.astype(np.int64, copy=False)
    hard_field, hard, _hard_exact = _first_2d(data, ["hard_binary"])
    if hard is None and z is not None:
        hard = np.where(z >= 0.0, 1, -1).astype(np.int8)
    elif hard is not None:
        hard = np.where(hard >= 0, 1, -1).astype(np.int8)
    return EmbeddingSplit(
        z=z,
        hard_binary=hard,
        labels=labels,
        local_finger_ids=local_ids,
        global_finger_ids=global_ids,
        paths=paths,
        z_field=z_field,
        has_exact_z=has_exact_z,
        has_hard_binary=bool(hard_field),
        labels_available=bool(label_field),
        finger_ids_available=bool(local_field or global_field),
    )


def _inventory_row(source: LoadedSource) -> dict[str, Any]:
    return {
        "source_id": source.source_id,
        "source_name": source.source_name,
        "train_npz": source.train_npz,
        "test_npz": source.test_npz,
        "has_train_z": bool(source.train.z is not None),
        "has_test_z": bool(source.test.z is not None),
        "train_z_field": source.train.z_field,
        "test_z_field": source.test.z_field,
        "exact_train_z_or_prebinary": bool(source.train.has_exact_z),
        "exact_test_z_or_prebinary": bool(source.test.has_exact_z),
        "num_train": int(source.train.z.shape[0]) if source.train.z is not None else 0,
        "num_test": int(source.test.z.shape[0]) if source.test.z is not None else 0,
        "z_dim": int(source.z_dim),
        "valid_for_weighted": bool(source.valid_for_weighted),
        "labels_available": bool(source.train.labels_available and source.test.labels_available),
        "finger_ids_available": bool(source.train.finger_ids_available and source.test.finger_ids_available),
    }


def load_embedding_source(source: dict[str, Any]) -> LoadedSource:
    train = _split_payload(source["train_npz"], "train")
    test = _split_payload(source["test_npz"], "test")
    valid = bool(train.z is not None and test.z is not None and train.z.ndim == 2 and test.z.ndim == 2)
    z_dim = int(test.z.shape[1]) if test.z is not None else 0
    return LoadedSource(
        source_id=source["source_id"],
        source_name=source.get("source_name", source["source_id"]),
        checkpoint=source.get("checkpoint", ""),
        source_family=source.get("source_family", ""),
        train_npz=source["train_npz"],
        test_npz=source["test_npz"],
        train=train,
        test=test,
        valid_for_weighted=valid,
        z_dim=z_dim,
    )


def load_all_embeddings(config: dict[str, Any]) -> dict[str, LoadedSource]:
    out: dict[str, LoadedSource] = {}
    rows: list[dict[str, Any]] = []
    for source in config["sources"]:
        try:
            item = load_embedding_source(source)
            out[item.source_id] = item
            rows.append(_inventory_row(item))
        except Exception as exc:
            rows.append(
                {
                    "source_id": source["source_id"],
                    "source_name": source.get("source_name", source["source_id"]),
                    "train_npz": source.get("train_npz", ""),
                    "test_npz": source.get("test_npz", ""),
                    "has_train_z": False,
                    "has_test_z": False,
                    "train_z_field": "",
                    "test_z_field": "",
                    "exact_train_z_or_prebinary": False,
                    "exact_test_z_or_prebinary": False,
                    "num_train": 0,
                    "num_test": 0,
                    "z_dim": 0,
                    "valid_for_weighted": False,
                    "labels_available": False,
                    "finger_ids_available": False,
                    "error": repr(exc),
                }
            )
    fields = [
        "source_id",
        "source_name",
        "train_npz",
        "test_npz",
        "has_train_z",
        "has_test_z",
        "train_z_field",
        "test_z_field",
        "exact_train_z_or_prebinary",
        "exact_test_z_or_prebinary",
        "num_train",
        "num_test",
        "z_dim",
        "valid_for_weighted",
        "labels_available",
        "finger_ids_available",
        "error",
    ]
    path = Path(config["experiment_root"]) / "results" / "embedding_inventory.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fields})
    return out

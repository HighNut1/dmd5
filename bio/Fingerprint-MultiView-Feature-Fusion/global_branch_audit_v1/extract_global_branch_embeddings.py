from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


def _field(files: list[str], candidates: list[str]) -> str | None:
    for name in candidates:
        if name in files:
            return name
    return None


def extract_global_npz(train_path: str | Path, test_path: str | Path) -> tuple[dict[str, Any], dict[str, dict[str, np.ndarray]]]:
    train_npz = np.load(train_path, allow_pickle=True)
    test_npz = np.load(test_path, allow_pickle=True)
    files = list(test_npz.files)
    z_field = _field(files, ["z_global", "global_z", "z_prebinary", "embeddings"])
    soft_field = _field(files, ["soft_global", "global_soft", "soft_binary"])
    hard_field = _field(files, ["hard_global", "global_hard", "hard_binary"])
    label_field = _field(files, ["labels", "identity_ids"])
    fid_field = _field(files, ["finger_ids", "user_ids"])
    path_field = _field(files, ["paths", "image_paths"])
    order_field = _field(files, ["order_ids", "impression_ids"])
    if z_field is None or label_field is None or fid_field is None:
        raise ValueError("target global embeddings do not contain required z/labels/finger_ids fields")

    def split_payload(npz) -> dict[str, np.ndarray]:
        z = np.asarray(npz[z_field], dtype=np.float32)
        soft = np.asarray(npz[soft_field], dtype=np.float32) if soft_field else np.tanh(z).astype(np.float32)
        if hard_field:
            hard = np.asarray(npz[hard_field], dtype=np.float32)
        else:
            hard = np.where(z >= 0.0, 1.0, -1.0).astype(np.float32)
        payload = {
            "z": z,
            "soft": soft,
            "hard": hard,
            "labels": np.asarray(npz[label_field], dtype=np.int64),
            "finger_ids": np.asarray([str(x) for x in np.asarray(npz[fid_field]).tolist()], dtype=object),
            "paths": np.asarray([str(x) for x in np.asarray(npz[path_field]).tolist()], dtype=object) if path_field else np.asarray(["" for _ in range(len(z))], dtype=object),
            "order_ids": np.asarray(npz[order_field], dtype=np.int64) if order_field else np.arange(len(z), dtype=np.int64),
        }
        return payload

    train = split_payload(train_npz)
    test = split_payload(test_npz)
    audit = {
        "used_fields": {
            "z_global": z_field,
            "soft_global": soft_field or "reconstructed_tanh_z",
            "hard_global": hard_field or "reconstructed_sign_z",
            "labels": label_field,
            "finger_ids": fid_field,
            "paths": path_field,
            "order_ids": order_field,
        },
        "hard_global_reconstructed_from_z": hard_field is None,
        "soft_global_reconstructed_from_z": soft_field is None,
        "num_train_samples": int(len(train["z"])),
        "num_test_samples": int(len(test["z"])),
        "train_z_shape": list(train["z"].shape),
        "test_z_shape": list(test["z"].shape),
    }
    return audit, {"train": train, "test": test}


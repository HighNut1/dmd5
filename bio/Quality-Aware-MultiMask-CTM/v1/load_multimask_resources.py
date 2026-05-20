from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np

from build_multimask_templates import (
    CTM_FINAL_D4,
    PROFILE_CACHE,
    REFERENCE_FILES,
    ROOT,
    TEST_EMBEDDINGS,
    TRAIN_EMBEDDINGS,
    EmbeddingSet,
    sha256_file,
    write_json,
)
from normalize_binary_fields import normalize_binary_fields, pick_first_key


def _load_embedding(path: Path, name: str) -> EmbeddingSet:
    with np.load(path, allow_pickle=False) as data:
        hard_pm1, z, audit = normalize_binary_fields(data)
        keys = list(data.files)
        labels_key = pick_first_key(keys, ["labels", "label"])
        finger_key = pick_first_key(keys, ["finger_ids", "finger_id", "user_ids", "user_id", "labels"])
        path_key = pick_first_key(keys, ["paths", "image_paths", "filenames", "filename"])
        impression_key = pick_first_key(keys, ["impression_ids", "impression_id", "impressions"])
        labels = np.asarray(data[labels_key]) if labels_key else np.arange(hard_pm1.shape[0], dtype=np.int64)
        finger_ids = np.asarray(data[finger_key]).astype(str) if finger_key else labels.astype(str)
        paths = np.asarray(data[path_key]).astype(str) if path_key else np.asarray([f"{name}_{i}" for i in range(hard_pm1.shape[0])])
        if impression_key:
            impression_ids = np.asarray(data[impression_key], dtype=np.int64)
        else:
            impression_ids = np.arange(hard_pm1.shape[0], dtype=np.int64)

    order = sorted(
        range(int(hard_pm1.shape[0])),
        key=lambda idx: (str(finger_ids[idx]), int(impression_ids[idx]), str(paths[idx])),
    )
    order_arr = np.asarray(order, dtype=np.int64)
    hard_pm1 = hard_pm1[order_arr]
    z = None if z is None else z[order_arr]
    labels = labels[order_arr]
    finger_ids = finger_ids[order_arr]
    impression_ids = impression_ids[order_arr]
    paths = paths[order_arr]
    grouped: dict[str, list[int]] = {}
    for idx, fid in enumerate(finger_ids.tolist()):
        grouped.setdefault(str(fid), []).append(int(idx))
    grouped = {fid: inds for fid, inds in sorted(grouped.items()) if len(inds) >= 2}
    all_probe_by_user = {fid: np.asarray(inds[1:], dtype=np.int64) for fid, inds in grouped.items()}
    attack_probe_indices: dict[str, np.ndarray] = {}
    for target in grouped:
        chunks = [arr for fid, arr in all_probe_by_user.items() if fid != target and arr.size]
        attack_probe_indices[target] = np.concatenate(chunks).astype(np.int64, copy=False) if chunks else np.asarray([], dtype=np.int64)
    audit.update(
        {
            "labels_field": labels_key,
            "finger_id_field": finger_key,
            "paths_field": path_key,
            "impression_id_field": impression_key,
            "sorted_by": ["finger_id", "impression_id", "path"],
            "sha256": sha256_file(path),
            "num_samples": int(hard_pm1.shape[0]),
            "num_bits": int(hard_pm1.shape[1]),
            "num_fingers_with_at_least_2_samples": int(len(grouped)),
        }
    )
    return EmbeddingSet(
        name=name,
        path=path,
        hard_pm1=hard_pm1,
        z=z,
        labels=labels,
        finger_ids=finger_ids,
        impression_ids=impression_ids,
        paths=paths,
        field_audit=audit,
        grouped=grouped,
        attack_probe_indices=attack_probe_indices,
    )


def _load_profile_cache() -> tuple[list[dict[str, Any]] | None, dict[str, Any]]:
    if not PROFILE_CACHE.exists():
        return None, {"available": False, "path": str(PROFILE_CACHE), "reason": "missing"}
    try:
        with PROFILE_CACHE.open("rb") as handle:
            payload = pickle.load(handle)
        rows = list(payload.get("profile_rows", []))
        return rows, {
            "available": bool(rows),
            "path": str(PROFILE_CACHE),
            "num_rows": int(len(rows)),
            "pair_audit": payload.get("pair_audit", {}),
        }
    except Exception as exc:
        return None, {"available": False, "path": str(PROFILE_CACHE), "reason": repr(exc)}


def audit_input_resources() -> dict[str, Any]:
    ctm_files = [
        CTM_FINAL_D4 / "final_d4_results.json",
        CTM_FINAL_D4 / "final_d4_selected_bits_audit.csv",
        CTM_FINAL_D4 / "final_d4_config.json",
        CTM_FINAL_D4 / "final_d4_manifest.json",
    ]
    refs = [{"path": str(path), "exists": path.exists()} for path in REFERENCE_FILES]
    missing = [item["path"] for item in refs if not item["exists"]]
    return {
        "train_embeddings_path": str(TRAIN_EMBEDDINGS),
        "train_embeddings_exists": TRAIN_EMBEDDINGS.exists(),
        "test_embeddings_path": str(TEST_EMBEDDINGS),
        "test_embeddings_exists": TEST_EMBEDDINGS.exists(),
        "ctm_final_d4_path": str(CTM_FINAL_D4),
        "ctm_final_d4_exists": CTM_FINAL_D4.exists(),
        "ctm_required_files": [{"path": str(path), "exists": path.exists()} for path in ctm_files],
        "reference_files": refs,
        "missing_sources": missing,
        "write_root": str(ROOT),
    }


def load_multimask_resources() -> dict[str, Any]:
    audit = audit_input_resources()
    train = _load_embedding(TRAIN_EMBEDDINGS, "train") if TRAIN_EMBEDDINGS.exists() else None
    test = _load_embedding(TEST_EMBEDDINGS, "test") if TEST_EMBEDDINGS.exists() else None
    profile_rows, profile_audit = _load_profile_cache()
    audit["train_loaded"] = train is not None
    audit["test_loaded"] = test is not None
    audit["profile_cache"] = profile_audit
    if train is not None:
        audit["train_field_audit"] = train.field_audit
    if test is not None:
        audit["test_field_audit"] = test.field_audit
    write_json(ROOT / "results" / "input_resource_audit.json", audit)
    return {"train": train, "test": test, "profile_rows": profile_rows, "audit": audit}

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .eval_metrics import roc_eer_auc
from .reporting import BIO_ROOT, BASELINE_EER, OLD_RAB_ROOT, ROOT, read_json, write_csv, write_json


@dataclass
class EmbeddingSet:
    hard_pm1: np.ndarray
    z: np.ndarray
    labels: np.ndarray
    user_ids: np.ndarray
    impression_ids: np.ndarray
    image_paths: np.ndarray
    grouped: dict[str, list[int]]
    path: Path


def pick_first(keys: list[str], candidates: list[str]) -> str | None:
    key_set = set(keys)
    for key in candidates:
        if key in key_set:
            return key
    return None


def load_embedding(path: str | Path) -> EmbeddingSet:
    path = Path(path)
    with np.load(path, allow_pickle=False) as data:
        keys = list(data.files)
        z_key = pick_first(keys, ["embeddings", "z_prebinary", "z_global", "norm_embeddings"])
        hard_key = pick_first(keys, ["hard_binary", "hard_global", "binary"])
        labels_key = pick_first(keys, ["labels", "label"])
        user_key = pick_first(keys, ["user_ids", "user_id", "finger_ids", "finger_id", "labels"])
        imp_key = pick_first(keys, ["impression_ids", "impression_id", "impressions"])
        path_key = pick_first(keys, ["image_paths", "paths", "filenames", "filename"])
        if z_key is None and hard_key is None:
            raise ValueError(f"no embedding/binary field in {path}, keys={keys}")
        z = np.asarray(data[z_key], dtype=np.float32) if z_key else np.asarray(data[hard_key], dtype=np.float32)
        hard_source = np.asarray(data[hard_key]) if hard_key else z
        hard = np.where(hard_source >= 0.0, 1, -1).astype(np.int8)
        labels = np.asarray(data[labels_key]) if labels_key else np.arange(hard.shape[0])
        user_ids = np.asarray(data[user_key]).astype(str) if user_key else labels.astype(str)
        impression_ids = np.asarray(data[imp_key], dtype=np.int64) if imp_key else np.arange(hard.shape[0], dtype=np.int64)
        image_paths = np.asarray(data[path_key]).astype(str) if path_key else np.asarray([f"sample_{i}" for i in range(hard.shape[0])])
    order = sorted(range(hard.shape[0]), key=lambda idx: (str(user_ids[idx]), int(impression_ids[idx]), str(image_paths[idx])))
    order_arr = np.asarray(order, dtype=np.int64)
    hard = hard[order_arr]
    z = z[order_arr]
    labels = labels[order_arr]
    user_ids = user_ids[order_arr]
    impression_ids = impression_ids[order_arr]
    image_paths = image_paths[order_arr]
    grouped: dict[str, list[int]] = {}
    for idx, user in enumerate(user_ids.tolist()):
        grouped.setdefault(str(user), []).append(int(idx))
    grouped = {user: indices for user, indices in sorted(grouped.items()) if len(indices) >= 2}
    return EmbeddingSet(hard, z, labels, user_ids, impression_ids, image_paths, grouped, path)


def build_pairs(source: EmbeddingSet) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    users = sorted(source.grouped)
    for user in users:
        indices = source.grouped[user]
        enroll = int(indices[0])
        for probe in indices[1:]:
            rows.append(
                {
                    "sample_a_idx": enroll,
                    "sample_b_idx": int(probe),
                    "sample_a": str(source.image_paths[enroll]),
                    "sample_b": str(source.image_paths[probe]),
                    "finger_a": str(source.user_ids[enroll]),
                    "finger_b": str(source.user_ids[probe]),
                    "label": 1,
                    "is_genuine": 1,
                }
            )
        attack = []
        for other in users:
            if other == user:
                continue
            attack.extend(source.grouped[other][1:])
        for probe in attack:
            rows.append(
                {
                    "sample_a_idx": enroll,
                    "sample_b_idx": int(probe),
                    "sample_a": str(source.image_paths[enroll]),
                    "sample_b": str(source.image_paths[probe]),
                    "finger_a": str(source.user_ids[enroll]),
                    "finger_b": str(source.user_ids[probe]),
                    "label": 0,
                    "is_genuine": 0,
                }
            )
    for idx, row in enumerate(rows):
        row["pair_id"] = f"{'g' if row['is_genuine'] else 'i'}::{row['finger_a']}::{row['sample_a_idx']}->{row['sample_b_idx']}::{idx}"
    return rows


def load_selected_bits() -> tuple[np.ndarray, dict[str, Any]]:
    mask_path = BIO_ROOT / "Quality-Aware-MultiMask-CTM" / "v1" / "masks" / "B0_FinalD4_single.json"
    if mask_path.exists():
        payload = read_json(mask_path, default={}) or {}
        masks = payload.get("masks") or []
        if masks:
            return np.asarray(masks[0], dtype=np.int64), {"found": True, "path": str(mask_path), "fallback": False, "source": "Quality-Aware-MultiMask reconstructed Final-D4 mask"}
    quality_path = BIO_ROOT / "Quality-Aware-MultiMask-CTM" / "v1" / "results" / "bit_quality_table.csv"
    if quality_path.exists():
        with quality_path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        selected = sorted(int(row["bit_idx"]) for row in sorted(rows, key=lambda row: float(row.get("quality_score") or 0.0), reverse=True)[:768])
        return np.asarray(selected, dtype=np.int64), {"found": False, "path": str(quality_path), "fallback": True, "source": "top768 bit_quality_score"}
    return np.arange(1024, dtype=np.int64), {"found": False, "path": "", "fallback": True, "source": "fallback_all_bits"}


def confidence_score(source: EmbeddingSet, left: np.ndarray, right: np.ndarray, selected: np.ndarray) -> np.ndarray:
    hard = source.hard_pm1
    z = source.z
    out = np.empty(left.size, dtype=np.float32)
    for start in range(0, left.size, 8192):
        end = min(start + 8192, left.size)
        a = hard[left[start:end]][:, selected]
        b = hard[right[start:end]][:, selected]
        ca = np.abs(z[left[start:end]][:, selected]).astype(np.float32)
        cb = np.abs(z[right[start:end]][:, selected]).astype(np.float32)
        weights = np.power(np.minimum(ca, cb).clip(min=1e-6), 2.0).astype(np.float32)
        mismatch = (a != b).astype(np.float32)
        out[start:end] = np.sum(mismatch * weights, axis=1) / np.sum(weights, axis=1).clip(min=1e-6)
    return out


def block_scores(source: EmbeddingSet, left: np.ndarray, right: np.ndarray) -> np.ndarray:
    hard = source.hard_pm1.reshape(source.hard_pm1.shape[0], 16, 64)
    cols = []
    for block in range(16):
        cols.append((hard[left, block] != hard[right, block]).mean(axis=1).astype(np.float32))
    return np.stack(cols, axis=1)


def attach_scores(source: EmbeddingSet, rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    selected, selected_audit = load_selected_bits()
    left = np.asarray([int(row["sample_a_idx"]) for row in rows], dtype=np.int64)
    right = np.asarray([int(row["sample_b_idx"]) for row in rows], dtype=np.int64)
    final = confidence_score(source, left, right, selected)
    blocks = block_scores(source, left, right)
    labels = np.asarray([int(row["is_genuine"]) for row in rows], dtype=np.int8)
    g = final[labels == 1]
    i = final[labels == 0]
    roc = roc_eer_auc(g, i)
    baseline_threshold = float(roc["threshold"])
    # Rebuild the leaked RAB-v0 diagnostic score only for audit/comparison.
    leaked_blocks = np.asarray([7, 3, 5], dtype=np.int64)
    rab_v0_diag = 0.3 * final + 0.7 * blocks[:, leaked_blocks].mean(axis=1)
    for idx, row in enumerate(rows):
        row["final_d4_score"] = float(final[idx])
        row["final_d4_pred_at_baseline_threshold"] = int(final[idx] <= baseline_threshold)
        for block in range(16):
            row[f"block_{block}_score"] = float(blocks[idx, block])
        row["rab_v0_best_multi_region_score"] = float(rab_v0_diag[idx])
        row["source_split"] = "unassigned"
        row["metadata"] = json.dumps(
            {
                "impression_a": int(source.impression_ids[int(row["sample_a_idx"])]),
                "impression_b": int(source.impression_ids[int(row["sample_b_idx"])]),
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    diag_roc = roc_eer_auc(rab_v0_diag[labels == 1], rab_v0_diag[labels == 0])
    audit = {
        "pair_score_table_available": False,
        "pair_score_table_rebuilt": True,
        "embedding_path": str(source.path),
        "num_pairs": int(len(rows)),
        "num_genuine": int(np.sum(labels == 1)),
        "num_impostor": int(np.sum(labels == 0)),
        "expected_num_genuine": 210,
        "expected_num_impostor": 6090,
        "counts_match_previous": bool(np.sum(labels == 1) == 210 and np.sum(labels == 0) == 6090),
        "selected_bits": selected_audit,
        "selected_bit_count": int(selected.size),
        "final_d4_recomputed_eer": float(roc["eer"]),
        "final_d4_recomputed_threshold": baseline_threshold,
        "final_d4_reference_eer": BASELINE_EER,
        "rab_v0_leaked_diagnostic_recomputed_eer": float(diag_roc["eer"]),
        "rab_v0_leaked_diagnostic_expected_eer": 0.06592775041050902,
        "rab_v0_leaked_regions": leaked_blocks.tolist(),
        "rab_v0_leaked_alpha": 0.3,
    }
    return rows, audit


def rebuild_pair_level_scores(config: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    existing_candidates = [
        OLD_RAB_ROOT / "results" / "pair_level_scores.csv",
        OLD_RAB_ROOT / "cache" / "pair_level_scores.csv",
    ]
    existing = next((path for path in existing_candidates if path.exists()), None)
    if existing is not None:
        with existing.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        audit = {
            "pair_score_table_available": True,
            "pair_score_table_rebuilt": False,
            "source": str(existing),
            "num_pairs": len(rows),
            "num_genuine": sum(1 for row in rows if str(row.get("is_genuine")) == "1"),
            "num_impostor": sum(1 for row in rows if str(row.get("is_genuine")) == "0"),
        }
    else:
        source = load_embedding(config["test_embeddings"])
        rows = build_pairs(source)
        rows, audit = attach_scores(source, rows)
    write_csv(ROOT / "results" / "pair_level_scores.csv", rows)
    write_json(ROOT / "results" / "pair_level_score_audit.json", audit)
    return rows, audit


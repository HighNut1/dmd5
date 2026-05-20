from __future__ import annotations

import csv
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .embedding_loader import LoadedSource


@dataclass
class PairTable:
    split: str
    pair_id: np.ndarray
    left_index: np.ndarray
    right_index: np.ndarray
    label: np.ndarray
    left_path: np.ndarray
    right_path: np.ndarray
    left_finger_id: np.ndarray
    right_finger_id: np.ndarray


def _groups(global_ids: np.ndarray, indices: list[int] | np.ndarray) -> dict[str, list[int]]:
    out: dict[str, list[int]] = defaultdict(list)
    for idx in indices:
        out[str(global_ids[int(idx)])].append(int(idx))
    for key in list(out):
        out[key] = sorted(out[key])
    return dict(out)


def _train_pairs(
    split_name: str,
    global_ids: np.ndarray,
    paths: np.ndarray,
    indices: list[int],
    seed: int,
    impostor_per_genuine: int,
) -> PairTable:
    grouped = _groups(global_ids, indices)
    left: list[int] = []
    right: list[int] = []
    labels: list[int] = []
    for ids in grouped.values():
        for pos, i in enumerate(ids):
            for j in ids[pos + 1 :]:
                left.append(i)
                right.append(j)
                labels.append(1)
    genuine_count = len(labels)
    rng = np.random.default_rng(seed + (17 if split_name == "validation" else 0))
    all_indices = np.asarray(indices, dtype=np.int64)
    target_impostors = int(genuine_count * max(1, int(impostor_per_genuine)))
    seen: set[tuple[int, int]] = set()
    attempts = 0
    while len(labels) < genuine_count + target_impostors and attempts < target_impostors * 20 + 1000:
        attempts += 1
        a = int(rng.choice(all_indices))
        b = int(rng.choice(all_indices))
        if a == b or str(global_ids[a]) == str(global_ids[b]):
            continue
        i, j = (a, b) if a < b else (b, a)
        key = (i, j)
        if key in seen:
            continue
        seen.add(key)
        left.append(i)
        right.append(j)
        labels.append(0)
    return _make_pair_table(split_name, left, right, labels, paths, global_ids)


def _final_protocol_pairs(global_ids: np.ndarray, paths: np.ndarray, indices: list[int] | np.ndarray, split_name: str = "final_test") -> PairTable:
    grouped = _groups(global_ids, indices)
    left: list[int] = []
    right: list[int] = []
    labels: list[int] = []
    for target, ids in grouped.items():
        if len(ids) < 2:
            continue
        enroll = ids[0]
        for probe in ids[1:]:
            left.append(enroll)
            right.append(probe)
            labels.append(1)
        for attacker, attacker_ids in grouped.items():
            if attacker == target:
                continue
            for probe in attacker_ids[1:]:
                left.append(enroll)
                right.append(probe)
                labels.append(0)
    return _make_pair_table(split_name, left, right, labels, paths, global_ids)


def _all_pairs(global_ids: np.ndarray, paths: np.ndarray, indices: list[int] | np.ndarray, split_name: str = "final_test_allpairs") -> PairTable:
    idx = np.asarray(indices, dtype=np.int64)
    local_left, local_right = np.triu_indices(len(idx), k=1)
    left = idx[local_left].astype(np.int64)
    right = idx[local_right].astype(np.int64)
    labels = (global_ids[left].astype(str) == global_ids[right].astype(str)).astype(np.int8)
    return _make_pair_table(split_name, left.tolist(), right.tolist(), labels.tolist(), paths, global_ids)


def _make_pair_table(split_name: str, left: list[int], right: list[int], labels: list[int], paths: np.ndarray, global_ids: np.ndarray) -> PairTable:
    n = len(labels)
    pair_id = np.asarray([f"{split_name}_{i:08d}" for i in range(n)], dtype="<U64")
    left_arr = np.asarray(left, dtype=np.int64)
    right_arr = np.asarray(right, dtype=np.int64)
    return PairTable(
        split=split_name,
        pair_id=pair_id,
        left_index=left_arr,
        right_index=right_arr,
        label=np.asarray(labels, dtype=np.int8),
        left_path=paths[left_arr].astype(str),
        right_path=paths[right_arr].astype(str),
        left_finger_id=global_ids[left_arr].astype(str),
        right_finger_id=global_ids[right_arr].astype(str),
    )


def write_pairs(path: Path, pairs: PairTable) -> None:
    fields = [
        "pair_id",
        "left_index",
        "right_index",
        "left_path",
        "right_path",
        "left_finger_id",
        "right_finger_id",
        "label",
        "split",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for i in range(len(pairs.label)):
            writer.writerow(
                {
                    "pair_id": str(pairs.pair_id[i]),
                    "left_index": int(pairs.left_index[i]),
                    "right_index": int(pairs.right_index[i]),
                    "left_path": str(pairs.left_path[i]),
                    "right_path": str(pairs.right_path[i]),
                    "left_finger_id": str(pairs.left_finger_id[i]),
                    "right_finger_id": str(pairs.right_finger_id[i]),
                    "label": int(pairs.label[i]),
                    "split": pairs.split,
                }
            )


def build_pair_protocols(config: dict[str, Any], canonical: LoadedSource, splits: dict[str, Any]) -> dict[str, PairTable]:
    train_global = canonical.train.global_finger_ids.astype(str)
    test_global = canonical.test.global_finger_ids.astype(str)
    train_paths = canonical.train.paths.astype(str)
    test_paths = canonical.test.paths.astype(str)
    seed = int(config.get("random_seed", 20260520))
    ratio = int(config.get("impostor_per_genuine", 5))
    pairs = {
        "calibration": _train_pairs("calibration", train_global, train_paths, splits["calibration_indices"], seed, ratio),
        "validation": _train_pairs("validation", train_global, train_paths, splits["validation_indices"], seed, ratio),
        "final_test": _final_protocol_pairs(test_global, test_paths, splits["final_test_indices"], "final_test"),
    }
    root = Path(config["experiment_root"])
    for split_name, table in pairs.items():
        write_pairs(root / "cache" / f"pairs_{split_name}.csv", table)
    rows = []
    for split_name, table in pairs.items():
        rows.append(
            {
                "split": split_name,
                "num_pairs": int(len(table.label)),
                "num_genuine": int(np.sum(table.label == 1)),
                "num_impostor": int(np.sum(table.label == 0)),
                "num_images": int(len(set(table.left_index.tolist() + table.right_index.tolist()))),
                "num_fingers": int(len(set(table.left_finger_id.tolist() + table.right_finger_id.tolist()))),
                "impostor_sampling": "fixed_seed_sampled" if split_name in {"calibration", "validation"} else "fvc2004_enroll_probe_protocol",
                "impostor_per_genuine": ratio if split_name in {"calibration", "validation"} else "",
            }
        )
    fields = ["split", "num_pairs", "num_genuine", "num_impostor", "num_images", "num_fingers", "impostor_sampling", "impostor_per_genuine"]
    with (root / "results" / "pair_protocol_summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return pairs


def build_final_protocol_for_indices(source: LoadedSource, indices: list[int] | np.ndarray, split_name: str) -> PairTable:
    return _final_protocol_pairs(source.test.global_finger_ids.astype(str), source.test.paths.astype(str), indices, split_name)


def build_all_pairs_for_indices(source: LoadedSource, indices: list[int] | np.ndarray, split_name: str = "final_test_allpairs") -> PairTable:
    return _all_pairs(source.test.global_finger_ids.astype(str), source.test.paths.astype(str), indices, split_name)

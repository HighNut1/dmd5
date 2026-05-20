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
    left_kind: np.ndarray
    right_kind: np.ndarray
    pair_kind: np.ndarray
    difficulty: np.ndarray


def _groups(global_ids: np.ndarray, indices: list[int] | np.ndarray) -> dict[str, list[int]]:
    out: dict[str, list[int]] = defaultdict(list)
    for idx in indices:
        out[str(global_ids[int(idx)])].append(int(idx))
    return {key: sorted(value) for key, value in out.items()}


def _pair_kind(a: str, b: str) -> str:
    if a == "orig" and b == "orig":
        return "orig_orig"
    if {a, b} == {"orig", "aug"}:
        return "orig_aug"
    if a == "aug" and b == "aug":
        return "aug_aug"
    return "unknown"


def _make_pair_table(
    split_name: str,
    left: list[int],
    right: list[int],
    labels: list[int],
    paths: np.ndarray,
    global_ids: np.ndarray,
    sample_kinds: np.ndarray,
    difficulty: np.ndarray | None = None,
) -> PairTable:
    n = len(labels)
    left_arr = np.asarray(left, dtype=np.int64)
    right_arr = np.asarray(right, dtype=np.int64)
    left_kind = sample_kinds[left_arr].astype(str)
    right_kind = sample_kinds[right_arr].astype(str)
    return PairTable(
        split=split_name,
        pair_id=np.asarray([f"{split_name}_{i:08d}" for i in range(n)], dtype="<U80"),
        left_index=left_arr,
        right_index=right_arr,
        label=np.asarray(labels, dtype=np.int8),
        left_path=paths[left_arr].astype(str),
        right_path=paths[right_arr].astype(str),
        left_finger_id=global_ids[left_arr].astype(str),
        right_finger_id=global_ids[right_arr].astype(str),
        left_kind=left_kind,
        right_kind=right_kind,
        pair_kind=np.asarray([_pair_kind(str(left_kind[i]), str(right_kind[i])) for i in range(n)], dtype="<U16"),
        difficulty=np.zeros(n, dtype=np.float32) if difficulty is None else difficulty.astype(np.float32, copy=False),
    )


def write_pairs(path: Path, pairs: PairTable) -> None:
    fields = [
        "pair_id", "left_index", "right_index", "left_path", "right_path", "left_finger_id", "right_finger_id",
        "left_kind", "right_kind", "pair_kind", "label", "difficulty", "split",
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
                    "left_kind": str(pairs.left_kind[i]),
                    "right_kind": str(pairs.right_kind[i]),
                    "pair_kind": str(pairs.pair_kind[i]),
                    "label": int(pairs.label[i]),
                    "difficulty": float(pairs.difficulty[i]),
                    "split": pairs.split,
                }
            )


def _train_random_pairs(
    split_name: str,
    global_ids: np.ndarray,
    paths: np.ndarray,
    sample_kinds: np.ndarray,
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
    rng = np.random.default_rng(seed + (31 if split_name == "validation_random" else 0))
    all_indices = np.asarray(indices, dtype=np.int64)
    target_impostors = int(genuine_count * max(1, int(impostor_per_genuine)))
    seen: set[tuple[int, int]] = set()
    attempts = 0
    while len(labels) < genuine_count + target_impostors and attempts < target_impostors * 50 + 1000:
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
    return _make_pair_table(split_name, left, right, labels, paths, global_ids, sample_kinds)


def _final_protocol_pairs(global_ids: np.ndarray, paths: np.ndarray, sample_kinds: np.ndarray, indices: list[int] | np.ndarray, split_name: str = "final_test") -> PairTable:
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
    return _make_pair_table(split_name, left, right, labels, paths, global_ids, sample_kinds)


def _all_pairs(global_ids: np.ndarray, paths: np.ndarray, sample_kinds: np.ndarray, indices: list[int] | np.ndarray, split_name: str = "final_test_allpairs") -> PairTable:
    idx = np.asarray(indices, dtype=np.int64)
    local_left, local_right = np.triu_indices(len(idx), k=1)
    left = idx[local_left].astype(np.int64)
    right = idx[local_right].astype(np.int64)
    labels = (global_ids[left].astype(str) == global_ids[right].astype(str)).astype(np.int8)
    return _make_pair_table(split_name, left.tolist(), right.tolist(), labels.tolist(), paths, global_ids, sample_kinds)


def _attach_full1024_difficulty(source: LoadedSource, pairs: PairTable, batch_size: int = 8192) -> PairTable:
    bits = source.train.hard_binary
    if bits is None:
        if source.train.z is None:
            return pairs
        bits = np.where(source.train.z >= 0, 1, -1).astype(np.int8)
    out = np.empty(len(pairs.label), dtype=np.float32)
    for start in range(0, len(pairs.label), batch_size):
        end = min(start + batch_size, len(pairs.label))
        out[start:end] = np.mean(bits[pairs.left_index[start:end]] != bits[pairs.right_index[start:end]], axis=1, dtype=np.float32)
    pairs.difficulty = out
    return pairs


def _hard_from_random(base: PairTable, split_name: str, top_percent: int) -> PairTable:
    labels = base.label
    genuine_idx = np.where(labels == 1)[0]
    impostor_idx = np.where(labels == 0)[0]
    k_g = max(1, int(np.ceil(len(genuine_idx) * (top_percent / 100.0))))
    k_i = max(1, int(np.ceil(len(impostor_idx) * (top_percent / 100.0))))
    hard_g = genuine_idx[np.argsort(-base.difficulty[genuine_idx], kind="mergesort")[:k_g]]
    hard_i = impostor_idx[np.argsort(base.difficulty[impostor_idx], kind="mergesort")[:k_i]]
    selected = np.sort(np.concatenate([hard_g, hard_i]))
    return PairTable(
        split=split_name,
        pair_id=np.asarray([f"{split_name}_{i:08d}" for i in range(len(selected))], dtype="<U80"),
        left_index=base.left_index[selected],
        right_index=base.right_index[selected],
        label=base.label[selected],
        left_path=base.left_path[selected],
        right_path=base.right_path[selected],
        left_finger_id=base.left_finger_id[selected],
        right_finger_id=base.right_finger_id[selected],
        left_kind=base.left_kind[selected],
        right_kind=base.right_kind[selected],
        pair_kind=base.pair_kind[selected],
        difficulty=base.difficulty[selected],
    )


def _summary_row(name: str, pairs: PairTable, impostor_ratio: int | str, mode: str) -> dict[str, Any]:
    kinds = {kind: int(np.sum(pairs.pair_kind == kind)) for kind in ["orig_orig", "orig_aug", "aug_aug", "unknown"]}
    return {
        "split": name,
        "num_pairs": int(len(pairs.label)),
        "num_genuine": int(np.sum(pairs.label == 1)),
        "num_impostor": int(np.sum(pairs.label == 0)),
        "num_images": int(len(set(pairs.left_index.tolist() + pairs.right_index.tolist()))),
        "num_fingers": int(len(set(pairs.left_finger_id.tolist() + pairs.right_finger_id.tolist()))),
        "impostor_sampling": mode,
        "impostor_per_genuine": impostor_ratio,
        "orig_orig_pairs": kinds["orig_orig"],
        "orig_aug_pairs": kinds["orig_aug"],
        "aug_aug_pairs": kinds["aug_aug"],
        "unknown_kind_pairs": kinds["unknown"],
        "difficulty_mean": float(np.mean(pairs.difficulty)) if len(pairs.label) else "",
    }


def build_pair_protocols(config: dict[str, Any], canonical: LoadedSource, splits: dict[str, Any]) -> dict[str, PairTable]:
    seed = int(config.get("random_seed", 20260520))
    ratio = int(config.get("impostor_per_genuine", 5))
    train_global = canonical.train.global_finger_ids.astype(str)
    test_global = canonical.test.global_finger_ids.astype(str)
    train_paths = canonical.train.paths.astype(str)
    test_paths = canonical.test.paths.astype(str)
    train_kinds = canonical.train.sample_kinds.astype(str)
    test_kinds = canonical.test.sample_kinds.astype(str)
    pairs: dict[str, PairTable] = {}
    pairs["calibration_random"] = _attach_full1024_difficulty(
        canonical,
        _train_random_pairs("calibration_random", train_global, train_paths, train_kinds, splits["calibration_indices"], seed, ratio),
    )
    pairs["validation_random"] = _attach_full1024_difficulty(
        canonical,
        _train_random_pairs("validation_random", train_global, train_paths, train_kinds, splits["validation_indices"], seed, ratio),
    )
    for top in config.get("hard_top_percent_grid", [10, 20, 30]):
        pairs[f"calibration_hard_top{top}"] = _hard_from_random(pairs["calibration_random"], f"calibration_hard_top{top}", int(top))
        pairs[f"validation_hard_top{top}"] = _hard_from_random(pairs["validation_random"], f"validation_hard_top{top}", int(top))
    pairs["final_test"] = _final_protocol_pairs(test_global, test_paths, test_kinds, splits["final_test_indices"], "final_test")
    root = Path(config["experiment_root"])
    for split_name, table in pairs.items():
        if split_name.endswith("_random"):
            filename = f"pairs_{split_name}.csv"
        elif split_name == "final_test":
            filename = "pairs_final_test.csv"
        else:
            filename = f"pairs_{split_name}.csv"
        write_pairs(root / "cache" / filename, table)
    rows = []
    for split_name, table in pairs.items():
        mode = "fixed_seed_sampled_all_genuine" if "random" in split_name else "r0_full1024_hamming_topk" if "hard" in split_name else "fvc2004_enroll_probe_protocol"
        rows.append(_summary_row(split_name, table, ratio if "random" in split_name else "", mode))
    fields = [
        "split", "num_pairs", "num_genuine", "num_impostor", "num_images", "num_fingers", "impostor_sampling",
        "impostor_per_genuine", "orig_orig_pairs", "orig_aug_pairs", "aug_aug_pairs", "unknown_kind_pairs", "difficulty_mean",
    ]
    with (root / "results" / "pair_protocol_summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fields})
    return pairs


def build_final_protocol_for_indices(source: LoadedSource, indices: list[int] | np.ndarray, split_name: str) -> PairTable:
    return _final_protocol_pairs(source.test.global_finger_ids.astype(str), source.test.paths.astype(str), source.test.sample_kinds.astype(str), indices, split_name)


def build_all_pairs_for_indices(source: LoadedSource, indices: list[int] | np.ndarray, split_name: str = "final_test_allpairs") -> PairTable:
    return _all_pairs(source.test.global_finger_ids.astype(str), source.test.paths.astype(str), source.test.sample_kinds.astype(str), indices, split_name)


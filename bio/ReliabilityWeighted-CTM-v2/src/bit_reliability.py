from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np

from .embedding_loader import LoadedSource
from .pair_builder import PairTable
from .weighted_distance import selected_indices_by_local_id


def _mismatch_rate(bits: np.ndarray, pairs: PairTable, label_value: int | None, batch_size: int = 8192) -> tuple[np.ndarray, int]:
    dim = int(bits.shape[1])
    counts = np.zeros(dim, dtype=np.float64)
    total = 0
    idx = np.arange(len(pairs.label)) if label_value is None else np.where(pairs.label == int(label_value))[0]
    for start in range(0, len(idx), batch_size):
        sel = idx[start : start + batch_size]
        if sel.size == 0:
            continue
        mismatch = bits[pairs.left_index[sel]] != bits[pairs.right_index[sel]]
        counts += np.sum(mismatch, axis=0)
        total += int(sel.size)
    if total == 0:
        return np.full(dim, np.nan, dtype=np.float64), 0
    return counts / float(total), total


def _mismatch_rate_mask(bits: np.ndarray, pairs: PairTable, mask: np.ndarray, batch_size: int = 8192) -> tuple[np.ndarray, int]:
    dim = int(bits.shape[1])
    counts = np.zeros(dim, dtype=np.float64)
    total = 0
    idx = np.where(mask)[0]
    for start in range(0, len(idx), batch_size):
        sel = idx[start : start + batch_size]
        mismatch = bits[pairs.left_index[sel]] != bits[pairs.right_index[sel]]
        counts += np.sum(mismatch, axis=0)
        total += int(sel.size)
    if total == 0:
        return np.full(dim, np.nan, dtype=np.float64), 0
    return counts / float(total), total


def _selected_counts(source: LoadedSource, config: dict[str, Any], indices: list[int]) -> tuple[np.ndarray, np.ndarray]:
    dim = int(source.z_dim)
    try:
        local_ids = source.train.local_finger_ids.astype(str)
        selected_by_user, _ = selected_indices_by_local_id(local_ids, config, dim)
        users = sorted({str(local_ids[i]) for i in indices})
        counts = np.zeros(dim, dtype=np.int64)
        for user in users:
            if user in selected_by_user:
                counts[selected_by_user[user]] += 1
        ranks = np.full(dim, -1, dtype=np.int64)
        nonzero = np.where(counts > 0)[0]
        order = nonzero[np.argsort(-counts[nonzero], kind="mergesort")]
        ranks[order] = np.arange(1, order.size + 1)
        return counts, ranks
    except Exception:  # noqa: BLE001
        counts = np.ones(dim, dtype=np.int64)
        return counts, np.arange(1, dim + 1, dtype=np.int64)


def build_bit_reliability_for_source(
    config: dict[str, Any],
    source: LoadedSource,
    calibration_pairs: PairTable,
    hard_pairs: PairTable,
    calibration_indices: list[int],
) -> list[dict[str, Any]]:
    if source.train.z is None or source.train.hard_binary is None:
        raise ValueError(f"{source.source_id} is not usable for bit reliability")
    z = source.train.z.astype(np.float32, copy=False)
    bits = source.train.hard_binary
    genuine_mismatch, _ = _mismatch_rate(bits, calibration_pairs, 1)
    impostor_mismatch, _ = _mismatch_rate(bits, calibration_pairs, 0)
    hard_genuine_mismatch, hard_total = _mismatch_rate(bits, hard_pairs, 1)
    orig_aug_mask = (calibration_pairs.label == 1) & (calibration_pairs.pair_kind == "orig_aug")
    orig_aug_mismatch, orig_aug_total = _mismatch_rate_mask(bits, calibration_pairs, orig_aug_mask)
    cal_idx = np.asarray(calibration_indices, dtype=np.int64)
    abs_z = np.abs(z[cal_idx])
    confidence_mean = np.mean(abs_z, axis=0)
    confidence_median = np.median(abs_z, axis=0)
    near_zero = {tau: np.mean(abs_z < float(tau), axis=0) for tau in [0.01, 0.02, 0.05, 0.1]}
    positive_ratio = np.mean(bits[cal_idx] > 0, axis=0)
    bit_balance = 1.0 - 2.0 * np.abs(positive_ratio - 0.5)
    selected_counts, selected_rank = _selected_counts(source, config, calibration_indices)
    rows: list[dict[str, Any]] = []
    for bit in range(int(source.z_dim)):
        gm = float(genuine_mismatch[bit])
        im = float(impostor_mismatch[bit])
        rows.append(
            {
                "bit_index": bit,
                "selected_rank": int(selected_rank[bit]),
                "selected_count_in_calibration_users": int(selected_counts[bit]),
                "genuine_mismatch": gm,
                "impostor_mismatch": im,
                "stability": float(1.0 - gm),
                "separation": float(im - gm),
                "confidence_mean": float(confidence_mean[bit]),
                "confidence_median": float(confidence_median[bit]),
                "near_zero_ratio_tau001": float(near_zero[0.01][bit]),
                "near_zero_ratio_tau002": float(near_zero[0.02][bit]),
                "near_zero_ratio_tau005": float(near_zero[0.05][bit]),
                "near_zero_ratio_tau01": float(near_zero[0.1][bit]),
                "bit_balance": float(bit_balance[bit]),
                "orig_aug_stability": "" if orig_aug_total == 0 else float(1.0 - orig_aug_mismatch[bit]),
                "hard_pair_stability": "" if hard_total == 0 else float(1.0 - hard_genuine_mismatch[bit]),
                "source_id": source.source_id,
            }
        )
    path = Path(config["experiment_root"]) / "results" / f"bit_reliability_{source.source_id}.csv"
    fields = [
        "bit_index", "selected_rank", "selected_count_in_calibration_users", "genuine_mismatch", "impostor_mismatch",
        "stability", "separation", "confidence_mean", "confidence_median", "near_zero_ratio_tau001",
        "near_zero_ratio_tau002", "near_zero_ratio_tau005", "near_zero_ratio_tau01", "bit_balance",
        "orig_aug_stability", "hard_pair_stability", "source_id",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fields})
    return rows


def build_all_bit_reliability(config: dict[str, Any], sources: dict[str, LoadedSource], pair_tables: dict[str, PairTable], splits: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    hard_key = f"calibration_hard_top{int(config.get('selection_hard_top_percent', 20))}"
    for source_id, source in sources.items():
        if not source.valid_for_reliability:
            continue
        out[source_id] = build_bit_reliability_for_source(
            config,
            source,
            pair_tables["calibration_random"],
            pair_tables.get(hard_key, pair_tables["calibration_hard_top20"]),
            splits["calibration_indices"],
        )
    return out


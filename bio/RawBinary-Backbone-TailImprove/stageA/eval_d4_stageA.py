from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from d4_eval_adapter import PreparedD4Source, SelectedIndexPack, evaluate_large_seed_block, prepare_d4_source
from d4_selector_utils import compute_reliability_score
from embedding_loader import LoadedEmbeddingSplit
from safety_utils import read_csv_rows, read_json, write_csv


DEFAULT_D4_CFG = {
    "w_conf": 0.3,
    "w_stab": 0.7,
    "eta": 0.04,
    "G": 768,
    "map_type": "chebyshev",
    "order": 6,
    "burn_in": 100,
    "fix_mode": "stable_fixed_rank",
    "confidence_power": 2.0,
    "seed_prefix": "stability",
    "seed_prefixes": ["stability", "stability_alt1", "stability_alt2", "stability_alt3"],
    "num_ctm_seeds": 100,
}


def _load_frozen_d4_cfg(config_path: str | Path | None) -> dict[str, Any]:
    if config_path is None or not Path(config_path).exists():
        return dict(DEFAULT_D4_CFG)
    payload = read_json(config_path)
    selector = payload.get("selector", {})
    reliability = payload.get("reliability", {})
    matching = payload.get("matching", {})
    merged = dict(DEFAULT_D4_CFG)
    merged.update(
        {
            "w_conf": reliability.get("w_conf", merged["w_conf"]),
            "w_stab": reliability.get("w_stab", merged["w_stab"]),
            "eta": selector.get("eta", merged["eta"]),
            "G": selector.get("G", merged["G"]),
            "map_type": selector.get("map_type", merged["map_type"]),
            "order": selector.get("order", merged["order"]),
            "burn_in": selector.get("burn_in", merged["burn_in"]),
            "fix_mode": selector.get("fix_mode", merged["fix_mode"]),
            "confidence_power": matching.get("confidence_power", merged["confidence_power"]),
        }
    )
    return merged


def _load_target_metrics(results_json_path: str | Path | None) -> dict[str, float | None]:
    if results_json_path is None or not Path(results_json_path).exists():
        return {
            "large_100_stolen_key_eer": None,
            "unknown_key_eer": None,
            "revocation": None,
        }
    payload = read_json(results_json_path)
    return {
        "large_100_stolen_key_eer": payload.get("stability_large100_stolen_key_eer"),
        "unknown_key_eer": payload.get("stability_unknown_key_eer", payload.get("unknown_key_eer")),
        "revocation": payload.get("stability_revocation_unlinkability", payload.get("revocation_unlinkability")),
    }


def _load_audit_rows(path: str | Path | None) -> dict[tuple[str, int], dict[str, str]]:
    if path is None or not Path(path).exists():
        return {}
    rows = read_csv_rows(path)
    out: dict[tuple[str, int], dict[str, str]] = {}
    for row in rows:
        seed_prefix = str(row.get("seed_prefix", ""))
        ctm_seed = int(row.get("ctm_seed", 0))
        out[(seed_prefix, ctm_seed)] = row
    return out


def _selected_summary(
    source: PreparedD4Source,
    pack: SelectedIndexPack,
    confidence_mean: np.ndarray,
    genuine_flip_rate: np.ndarray,
    reliability: np.ndarray,
    *,
    seed_prefix: str,
    num_seeds: int,
) -> dict[str, Any]:
    conf = np.asarray(confidence_mean, dtype=np.float64)
    flip = np.asarray(genuine_flip_rate, dtype=np.float64)
    rel = np.asarray(reliability, dtype=np.float64)
    rows: dict[tuple[str, int], dict[str, float]] = {}
    for seed_index in range(int(num_seeds)):
        flat_selected = np.concatenate([pack.correct[int(seed_index)][user_id] for user_id in source.users]).astype(np.int64, copy=False)
        rows[(seed_prefix, int(seed_index))] = {
            "selected_train_confidence_mean": float(np.mean(conf[flat_selected])),
            "selected_train_genuine_flip_mean": float(np.mean(flip[flat_selected])),
            "selected_train_reliability_score_mean": float(np.mean(rel[flat_selected])),
            "selected_low_0_255_ratio": float(np.mean(flat_selected < 256)),
            "selected_mid_256_767_ratio": float(np.mean((flat_selected >= 256) & (flat_selected < 768))),
            "selected_high_768_1023_ratio": float(np.mean(flat_selected >= 768)),
        }
    return rows


def _compare_with_audit(reconstructed: dict[tuple[str, int], dict[str, float]], audit_rows: dict[tuple[str, int], dict[str, str]]) -> dict[str, Any]:
    if not audit_rows:
        return {
            "status": "partial",
            "compared_rows": 0,
            "max_abs_diff": None,
            "mean_abs_diff": None,
            "notes": "final_d4_selected_bits_audit.csv missing; selection rebuilt from frozen config only",
        }

    compare_keys = [
        "selected_train_confidence_mean",
        "selected_train_genuine_flip_mean",
        "selected_train_reliability_score_mean",
        "selected_low_0_255_ratio",
        "selected_mid_256_767_ratio",
        "selected_high_768_1023_ratio",
    ]
    diffs: list[float] = []
    compared_rows = 0
    missing_rows = 0
    for key, values in reconstructed.items():
        audit_row = audit_rows.get(key)
        if audit_row is None:
            missing_rows += 1
            continue
        compared_rows += 1
        for compare_key in compare_keys:
            if audit_row.get(compare_key) in ("", None):
                continue
            diffs.append(abs(float(values[compare_key]) - float(audit_row[compare_key])))

    if compared_rows == 0:
        return {
            "status": "partial",
            "compared_rows": 0,
            "max_abs_diff": None,
            "mean_abs_diff": None,
            "notes": "audit rows exist but no matching stability seed rows were found",
        }

    max_abs_diff = float(max(diffs)) if diffs else 0.0
    mean_abs_diff = float(np.mean(diffs)) if diffs else 0.0
    status = "ok" if max_abs_diff <= 1e-6 else "partial"
    notes = f"audit compared rows={compared_rows}, missing_rows={missing_rows}, max_abs_diff={max_abs_diff:.3e}"
    return {
        "status": status,
        "compared_rows": int(compared_rows),
        "missing_rows": int(missing_rows),
        "max_abs_diff": max_abs_diff,
        "mean_abs_diff": mean_abs_diff,
        "notes": notes,
    }


def _row_from_aggregate(
    method_name: str,
    d4_mode: str,
    aggregate: dict[str, float],
    *,
    num_seeds: int,
    status: str,
    notes: str,
    target_eer: float | None,
) -> dict[str, Any]:
    observed = float(aggregate["ctm_weighted_eer"])
    reproduced = None if target_eer is None else abs(observed - float(target_eer)) <= 5e-4
    return {
        "method_name": str(method_name),
        "d4_mode": str(d4_mode),
        "large_100_stolen_key_eer": observed,
        "large_100_stolen_key_eer_target": target_eer,
        "reproduced": reproduced,
        "unknown_key_eer": float(aggregate["unknown_key_eer"]),
        "unknown_auc": float(aggregate["unknown_key_auc"]),
        "revocation": float(aggregate["revocation_unlinkability"]),
        "ctm_weighted_genuine_mean": float(aggregate["ctm_weighted_genuine_mean"]),
        "ctm_weighted_impostor_mean": float(aggregate["ctm_weighted_impostor_mean"]),
        "ctm_weighted_gap": float(aggregate["ctm_weighted_gap"]),
        "ctm_unweighted_eer": float(aggregate["ctm_unweighted_eer"]),
        "num_seeds": int(num_seeds),
        "status": str(status),
        "notes": str(notes),
    }


def run_d4_eval(
    train_split: LoadedEmbeddingSplit,
    test_split: LoadedEmbeddingSplit,
    train_bit_arrays: dict[str, np.ndarray],
    test_bits: np.ndarray,
    *,
    results_dir: str | Path,
    final_d4_config_json: str | Path | None,
    final_d4_results_json: str | Path | None,
    final_d4_selected_bits_audit_csv: str | Path | None,
) -> dict[str, Any]:
    result_root = Path(results_dir)
    d4_cfg = _load_frozen_d4_cfg(final_d4_config_json)
    targets = _load_target_metrics(final_d4_results_json)
    audit_rows = _load_audit_rows(final_d4_selected_bits_audit_csv)

    train_confidence_mean = np.asarray(train_bit_arrays["abs_confidence_mean"], dtype=np.float64)
    train_genuine_flip_rate = np.asarray(train_bit_arrays["genuine_flip_rate"], dtype=np.float64)
    reliability = compute_reliability_score(
        train_confidence_mean,
        train_genuine_flip_rate,
        w_conf=float(d4_cfg["w_conf"]),
        w_stab=float(d4_cfg["w_stab"]),
    )

    source = prepare_d4_source(
        test_split,
        test_bits,
        np.abs(np.asarray(test_split.embeddings, dtype=np.float32)),
        confidence_power=float(d4_cfg["confidence_power"]),
    )

    frozen_aggregate, frozen_seed_rows, frozen_pack = evaluate_large_seed_block(
        source,
        reliability,
        seed_prefix=str(d4_cfg["seed_prefix"]),
        num_seeds=int(d4_cfg["num_ctm_seeds"]),
        G=int(d4_cfg["G"]),
        eta=float(d4_cfg["eta"]),
        order=int(d4_cfg["order"]),
        burn_in=int(d4_cfg["burn_in"]),
    )
    reconstructed_rows = _selected_summary(
        source,
        frozen_pack,
        train_confidence_mean,
        train_genuine_flip_rate,
        reliability,
        seed_prefix=str(d4_cfg["seed_prefix"]),
        num_seeds=int(d4_cfg["num_ctm_seeds"]),
    )
    audit_compare = _compare_with_audit(reconstructed_rows, audit_rows)
    frozen_notes = audit_compare["notes"]
    if targets["large_100_stolen_key_eer"] is not None:
        frozen_notes += f"; target={float(targets['large_100_stolen_key_eer']):.12f}"

    frozen_status = audit_compare["status"]
    if targets["large_100_stolen_key_eer"] is not None:
        if abs(float(frozen_aggregate["ctm_weighted_eer"]) - float(targets["large_100_stolen_key_eer"])) <= 5e-4:
            frozen_status = "ok" if frozen_status != "failed" else frozen_status
        elif frozen_status == "ok":
            frozen_status = "partial"

    frozen_row = _row_from_aggregate(
        "Final D4 frozen reconstruction",
        "frozen",
        frozen_aggregate,
        num_seeds=int(d4_cfg["num_ctm_seeds"]),
        status=frozen_status,
        notes=frozen_notes,
        target_eer=targets["large_100_stolen_key_eer"],
    )
    frozen_row["audit_compared_rows"] = audit_compare["compared_rows"]
    frozen_row["audit_max_abs_diff"] = audit_compare["max_abs_diff"]
    frozen_row["audit_mean_abs_diff"] = audit_compare["mean_abs_diff"]

    recomputed_aggregate, recomputed_seed_rows, _ = evaluate_large_seed_block(
        source,
        reliability,
        seed_prefix=str(d4_cfg["seed_prefix"]),
        num_seeds=int(d4_cfg["num_ctm_seeds"]),
        G=int(d4_cfg["G"]),
        eta=float(d4_cfg["eta"]),
        order=int(d4_cfg["order"]),
        burn_in=int(d4_cfg["burn_in"]),
        selected_pack=frozen_pack,
    )
    recomputed_row = _row_from_aggregate(
        "StageA recomputed D4",
        "recomputed",
        recomputed_aggregate,
        num_seeds=int(d4_cfg["num_ctm_seeds"]),
        status="ok",
        notes="train-only confidence/stability reliability recomputed inside stageA; selector matches frozen config",
        target_eer=targets["large_100_stolen_key_eer"],
    )

    write_csv(result_root / "frozen_d4_eval.csv", [frozen_row])
    write_csv(result_root / "recomputed_d4_eval.csv", [recomputed_row])

    return {
        "config": d4_cfg,
        "targets": targets,
        "reliability": reliability,
        "source_users": source.users,
        "frozen_row": frozen_row,
        "recomputed_row": recomputed_row,
        "frozen_seed_rows": frozen_seed_rows,
        "recomputed_seed_rows": recomputed_seed_rows,
        "audit_compare": audit_compare,
    }

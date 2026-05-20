from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from d4_eval_adapter import build_selected_index_pack, compute_reliability_score, evaluate_large_seed_block, prepare_d4_source
from metric_utils import (
    LoadedEmbeddingSplit,
    build_all_pairs,
    build_frozen_eval_pairs,
    compute_exact_per_bit_quality,
    evaluate_pair_pack,
    hard_sign_binary,
    load_embedding_npz,
)
from safety_utils import read_json, write_csv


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
    "num_ctm_seeds": 100,
}


def _load_frozen_d4_cfg(config_path: str | Path) -> dict[str, Any]:
    if not Path(config_path).exists():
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
            "order": selector.get("order", merged["order"]),
            "burn_in": selector.get("burn_in", merged["burn_in"]),
            "confidence_power": matching.get("confidence_power", merged["confidence_power"]),
        }
    )
    return merged


def _load_target_metrics(results_json_path: str | Path) -> dict[str, float | None]:
    if not Path(results_json_path).exists():
        return {"large_100_stolen_key_eer": None, "unknown_key_eer": None, "revocation": None}
    payload = read_json(results_json_path)
    return {
        "large_100_stolen_key_eer": payload.get("stability_large100_stolen_key_eer"),
        "unknown_key_eer": payload.get("stability_unknown_key_eer", payload.get("unknown_key_eer")),
        "revocation": payload.get("stability_revocation_unlinkability", payload.get("revocation_unlinkability")),
    }


def _metrics_row(group_name: str, protocol: str, metrics: dict[str, Any], *, target_eer: float | None, tolerance: float | None) -> dict[str, Any]:
    observed = float(metrics["eer"])
    reproduced = None
    if target_eer is not None and tolerance is not None and np.isfinite(observed):
        reproduced = abs(observed - float(target_eer)) <= float(tolerance)
    row = {
        "group_name": str(group_name),
        "protocol": str(protocol),
        "binarization_type": "hard_sign",
        "threshold": 0,
        "binary_length": 1024,
        "num_genuine_pairs": int(metrics["num_genuine_pairs"]),
        "num_impostor_pairs": int(metrics["num_impostor_pairs"]),
        "eer": observed,
        "target_eer": target_eer,
        "reproduced": reproduced,
    }
    row.update({key: value for key, value in metrics.items() if key not in {"num_genuine_pairs", "num_impostor_pairs"}})
    return row


def evaluate_embedding_group(
    *,
    group_name: str,
    train_embedding_path: str | Path,
    test_embedding_path: str | Path,
    config: dict[str, Any],
    frozen_reliability: np.ndarray,
    frozen_pack_cache: dict[str, Any] | None,
) -> dict[str, Any]:
    targets = config["targets"]
    tolerances = config["tolerances"]
    d4_cfg = _load_frozen_d4_cfg(config["input_paths"]["final_d4_config_json"])
    d4_targets = _load_target_metrics(config["input_paths"]["final_d4_results_json"])

    train_split = load_embedding_npz(train_embedding_path, "train")
    test_split = load_embedding_npz(test_embedding_path, "test")
    if train_split.embeddings is None or test_split.embeddings is None:
        raise ValueError(f"failed to load embeddings for {group_name}")

    train_bits = hard_sign_binary(train_split.embeddings)
    test_bits = hard_sign_binary(test_split.embeddings)
    gate_pairs = build_frozen_eval_pairs(test_split)
    allpairs = build_all_pairs(test_split)
    gate_metrics, _, _ = evaluate_pair_pack(test_bits, gate_pairs)
    allpairs_metrics, _, _ = evaluate_pair_pack(test_bits, allpairs)
    full_row = _metrics_row(
        group_name,
        "frozen_protocol_gate",
        gate_metrics,
        target_eer=float(targets["full1024_gate_eer"]),
        tolerance=float(tolerances["full1024_gate_tolerance"]),
    )
    allpairs_row = _metrics_row(
        group_name,
        "all_pairs",
        allpairs_metrics,
        target_eer=float(targets["allpairs_eer"]),
        tolerance=float(tolerances["allpairs_tolerance"]),
    )

    train_bit_rows, train_bit_arrays, _ = compute_exact_per_bit_quality("train", np.asarray(train_split.embeddings, dtype=np.float32), train_bits, train_split)
    test_bit_rows, test_bit_arrays, _ = compute_exact_per_bit_quality("test", np.asarray(test_split.embeddings, dtype=np.float32), test_bits, test_split)
    per_bit_rows = [{"group_name": str(group_name), **row} for row in (train_bit_rows + test_bit_rows)]
    if frozen_reliability is None:
        frozen_reliability = compute_reliability_score(
            np.asarray(train_bit_arrays["abs_confidence_mean"], dtype=np.float64),
            np.asarray(train_bit_arrays["genuine_flip_rate"], dtype=np.float64),
            w_conf=float(d4_cfg["w_conf"]),
            w_stab=float(d4_cfg["w_stab"]),
        )

    source = prepare_d4_source(test_split, test_bits, np.abs(np.asarray(test_split.embeddings, dtype=np.float32)), confidence_power=float(d4_cfg["confidence_power"]))
    if frozen_pack_cache is None:
        frozen_pack = build_selected_index_pack(
            source.users,
            frozen_reliability,
            seed_prefix=str(d4_cfg["seed_prefix"]),
            num_seeds=int(d4_cfg["num_ctm_seeds"]),
            dim=int(source.dim),
            G=int(d4_cfg["G"]),
            eta=float(d4_cfg["eta"]),
            order=int(d4_cfg["order"]),
            burn_in=int(d4_cfg["burn_in"]),
        )
        frozen_pack_cache = {"pack": frozen_pack, "users": source.users}
    else:
        frozen_pack = frozen_pack_cache["pack"]

    frozen_aggregate, _, _ = evaluate_large_seed_block(
        source,
        frozen_reliability,
        seed_prefix=str(d4_cfg["seed_prefix"]),
        num_seeds=int(d4_cfg["num_ctm_seeds"]),
        G=int(d4_cfg["G"]),
        eta=float(d4_cfg["eta"]),
        order=int(d4_cfg["order"]),
        burn_in=int(d4_cfg["burn_in"]),
        selected_pack=frozen_pack,
    )
    frozen_row = {
        "group_name": str(group_name),
        "method_name": "Final D4 frozen reconstruction",
        "d4_mode": "frozen",
        "large_100_stolen_key_eer": float(frozen_aggregate["ctm_weighted_eer"]),
        "large_100_stolen_key_eer_target": d4_targets["large_100_stolen_key_eer"],
        "reproduced": None if d4_targets["large_100_stolen_key_eer"] is None else abs(float(frozen_aggregate["ctm_weighted_eer"]) - float(d4_targets["large_100_stolen_key_eer"])) <= float(tolerances["d4_tolerance"]),
        "unknown_key_eer": float(frozen_aggregate["unknown_key_eer"]),
        "unknown_auc": float(frozen_aggregate["unknown_key_auc"]),
        "revocation": float(frozen_aggregate["revocation_unlinkability"]),
        "ctm_weighted_genuine_mean": float(frozen_aggregate["ctm_weighted_genuine_mean"]),
        "ctm_weighted_impostor_mean": float(frozen_aggregate["ctm_weighted_impostor_mean"]),
        "ctm_weighted_gap": float(frozen_aggregate["ctm_weighted_gap"]),
        "ctm_unweighted_eer": float(frozen_aggregate["ctm_unweighted_eer"]),
        "num_seeds": int(d4_cfg["num_ctm_seeds"]),
        "status": "ok",
        "notes": "frozen reliability and selected-bit policy reused from Stage A baseline",
    }

    recomputed_reliability = compute_reliability_score(
        np.asarray(train_bit_arrays["abs_confidence_mean"], dtype=np.float64),
        np.asarray(train_bit_arrays["genuine_flip_rate"], dtype=np.float64),
        w_conf=float(d4_cfg["w_conf"]),
        w_stab=float(d4_cfg["w_stab"]),
    )
    recomputed_aggregate, _, _ = evaluate_large_seed_block(
        source,
        recomputed_reliability,
        seed_prefix=str(d4_cfg["seed_prefix"]),
        num_seeds=int(d4_cfg["num_ctm_seeds"]),
        G=int(d4_cfg["G"]),
        eta=float(d4_cfg["eta"]),
        order=int(d4_cfg["order"]),
        burn_in=int(d4_cfg["burn_in"]),
    )
    recomputed_row = {
        "group_name": str(group_name),
        "method_name": "StageB recomputed D4",
        "d4_mode": "recomputed",
        "large_100_stolen_key_eer": float(recomputed_aggregate["ctm_weighted_eer"]),
        "large_100_stolen_key_eer_target": d4_targets["large_100_stolen_key_eer"],
        "reproduced": None if d4_targets["large_100_stolen_key_eer"] is None else abs(float(recomputed_aggregate["ctm_weighted_eer"]) - float(d4_targets["large_100_stolen_key_eer"])) <= float(tolerances["d4_tolerance"]),
        "unknown_key_eer": float(recomputed_aggregate["unknown_key_eer"]),
        "unknown_auc": float(recomputed_aggregate["unknown_key_auc"]),
        "revocation": float(recomputed_aggregate["revocation_unlinkability"]),
        "ctm_weighted_genuine_mean": float(recomputed_aggregate["ctm_weighted_genuine_mean"]),
        "ctm_weighted_impostor_mean": float(recomputed_aggregate["ctm_weighted_impostor_mean"]),
        "ctm_weighted_gap": float(recomputed_aggregate["ctm_weighted_gap"]),
        "ctm_unweighted_eer": float(recomputed_aggregate["ctm_unweighted_eer"]),
        "num_seeds": int(d4_cfg["num_ctm_seeds"]),
        "status": "ok",
        "notes": "train-only reliability recomputed from current group train embeddings",
    }

    test_near_zero_mean = float(np.mean(np.asarray(test_bit_arrays["near_zero_ratio_010"], dtype=np.float64)))
    test_genuine_flip_mean = float(np.mean(np.asarray(test_bit_arrays["genuine_flip_rate"], dtype=np.float64)))
    test_impostor_diff_mean = float(np.mean(np.asarray(test_bit_arrays["impostor_diff_rate"], dtype=np.float64)))
    return {
        "group_name": str(group_name),
        "train_split": train_split,
        "test_split": test_split,
        "full_row": full_row,
        "allpairs_row": allpairs_row,
        "frozen_row": frozen_row,
        "recomputed_row": recomputed_row,
        "per_bit_rows": per_bit_rows,
        "frozen_pack_cache": frozen_pack_cache,
        "summary_metrics": {
            "near_zero_ratio_010": test_near_zero_mean,
            "genuine_flip_mean": test_genuine_flip_mean,
            "impostor_diff_mean": test_impostor_diff_mean,
        },
        "train_reliability": np.asarray(
            compute_reliability_score(
                np.asarray(train_bit_arrays["abs_confidence_mean"], dtype=np.float64),
                np.asarray(train_bit_arrays["genuine_flip_rate"], dtype=np.float64),
                w_conf=float(d4_cfg["w_conf"]),
                w_stab=float(d4_cfg["w_stab"]),
            ),
            dtype=np.float32,
        ),
    }


def write_eval_tables(eval_results: list[dict[str, Any]], *, results_dir: str | Path) -> None:
    result_root = Path(results_dir)
    full_rows = [item["full_row"] for item in eval_results]
    allpairs_rows = [item["allpairs_row"] for item in eval_results]
    frozen_rows = [item["frozen_row"] for item in eval_results]
    recomputed_rows = [item["recomputed_row"] for item in eval_results]
    per_bit_rows = [row for item in eval_results for row in item["per_bit_rows"]]
    write_csv(result_root / "full1024_eval.csv", full_rows)
    write_csv(result_root / "allpairs_tail_eval.csv", allpairs_rows)
    write_csv(result_root / "frozen_d4_eval.csv", frozen_rows)
    write_csv(result_root / "recomputed_d4_eval.csv", recomputed_rows)
    write_csv(result_root / "per_bit_quality.csv", per_bit_rows)

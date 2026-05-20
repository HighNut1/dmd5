from __future__ import annotations

import csv
import json
import math
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "configs" / "baseline_vs_best_bqct_config.json"
STAGEA_DIR = Path("/root/autodl-tmp/cui/bio/RawBinary-Backbone-TailImprove/stageA")
if str(STAGEA_DIR) not in sys.path:
    sys.path.insert(0, str(STAGEA_DIR))

from d4_eval_adapter import evaluate_large_seed_block, prepare_d4_source  # type: ignore  # noqa: E402
from d4_selector_utils import compute_reliability_score  # type: ignore  # noqa: E402
from embedding_loader import LoadedEmbeddingSplit, load_embedding_npz  # type: ignore  # noqa: E402
from metric_utils import (  # type: ignore  # noqa: E402
    build_all_pairs,
    build_frozen_eval_pairs,
    compute_exact_per_bit_quality,
    evaluate_pair_pack,
    hard_sign_binary,
)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: str | Path, payload: Any) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def read_text(path: str | Path) -> str:
    return Path(path).read_text(encoding="utf-8")


def read_csv_rows(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv_rows(path: str | Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: stringify_csv_value(row.get(key)) for key in fieldnames})


def stringify_csv_value(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return "NaN"
        return repr(float(value))
    if isinstance(value, (np.floating,)):
        fvalue = float(value)
        if math.isnan(fvalue) or math.isinf(fvalue):
            return "NaN"
        return repr(fvalue)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, bool):
        return "true" if value else "false"
    return value


def parse_float(value: Any) -> float:
    if value in (None, "", "NaN", "nan", "N/A", "n/a", "unavailable"):
        return math.nan
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    try:
        return float(value)
    except Exception:
        return math.nan


def parse_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if value in (None, ""):
        return None
    lowered = str(value).strip().lower()
    if lowered in {"true", "yes", "1"}:
        return True
    if lowered in {"false", "no", "0"}:
        return False
    return None


def metric_percent_value(metric_name: str, value: Any) -> float:
    numeric = parse_float(value)
    if math.isnan(numeric):
        return math.nan
    non_percent_metrics = {
        "abs_z_mean",
        "abs_z_mean_test",
        "bit_entropy_mean",
        "bit_entropy_mean_test",
        "effective_bit_count",
        "revocation",
        "weighted_hamming_gap",
        "bqct_role",
        "safe_feasible",
        "deploy_feasible",
    }
    if metric_name in non_percent_metrics:
        return math.nan
    if 0.0 <= numeric <= 1.0:
        return numeric * 100.0
    return math.nan


def entropy_from_probability(prob: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(prob, dtype=np.float64), 1e-12, 1.0 - 1e-12)
    return -(clipped * np.log2(clipped) + (1.0 - clipped) * np.log2(1.0 - clipped))


def weighted_mean(values: np.ndarray, weights: np.ndarray) -> float:
    arr = np.asarray(values, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if arr.size == 0 or w.size == 0 or float(np.sum(w)) <= 0.0:
        return math.nan
    return float(np.sum(arr * w) / np.sum(w))


def first_row(rows: list[dict[str, str]]) -> dict[str, str] | None:
    return rows[0] if rows else None


def rows_by_key(rows: list[dict[str, str]], key: str) -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    for row in rows:
        if key in row:
            out[str(row[key])] = row
    return out


def rows_by_keys(rows: list[dict[str, str]], key_a: str, key_b: str) -> dict[tuple[str, str], dict[str, str]]:
    out: dict[tuple[str, str], dict[str, str]] = {}
    for row in rows:
        if key_a in row and key_b in row:
            out[(str(row[key_a]), str(row[key_b]))] = row
    return out


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    return read_json(config_path or CONFIG_PATH)


def audit_input_resources(config: dict[str, Any]) -> dict[str, Any]:
    resources: list[dict[str, Any]] = []
    loaded: list[str] = []
    missing: list[str] = []
    for resource_id, meta in config["inputs"].items():
        path = Path(meta["path"])
        exists = path.exists()
        entry = {
            "resource_id": resource_id,
            "path": str(path),
            "required": bool(meta.get("required", False)),
            "exists": exists,
            "kind": "dir" if path.is_dir() else "file",
            "status": "loaded" if exists else "missing",
        }
        resources.append(entry)
        if exists:
            loaded.append(resource_id)
        else:
            missing.append(resource_id)
    return {
        "generated_utc": utc_now_iso(),
        "mode_line": config["mode_line"],
        "base_dir": config["base_dir"],
        "loaded_resources": loaded,
        "missing_sources": missing,
        "resource_status": resources,
    }


def _load_optional_csv(config: dict[str, Any], key: str) -> list[dict[str, str]]:
    path = Path(config["inputs"][key]["path"])
    return read_csv_rows(path) if path.exists() else []


def _load_optional_json(config: dict[str, Any], key: str) -> Any:
    path = Path(config["inputs"][key]["path"])
    return read_json(path) if path.exists() else {}


def _parse_per_bit_quality_rows(
    rows: list[dict[str, str]],
) -> dict[str, dict[str, np.ndarray]]:
    split_rows: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        split_rows.setdefault(str(row.get("split", "")), []).append(row)
    output: dict[str, dict[str, np.ndarray]] = {}
    for split_name, current_rows in split_rows.items():
        current_rows = sorted(current_rows, key=lambda row: int(row["bit_index"]))
        output[split_name] = {
            "bit_mean": np.asarray([parse_float(row["bit_mean"]) for row in current_rows], dtype=np.float64),
            "bit_balance_error": np.asarray([parse_float(row["bit_balance_error"]) for row in current_rows], dtype=np.float64),
            "near_zero_ratio_010": np.asarray([parse_float(row["near_zero_ratio_010"]) for row in current_rows], dtype=np.float64),
            "abs_confidence_mean": np.asarray([parse_float(row["abs_confidence_mean"]) for row in current_rows], dtype=np.float64),
            "genuine_flip_rate": np.asarray([parse_float(row["genuine_flip_rate"]) for row in current_rows], dtype=np.float64),
            "genuine_stability": np.asarray([parse_float(row["genuine_stability"]) for row in current_rows], dtype=np.float64),
            "impostor_diff_rate": np.asarray([parse_float(row["impostor_diff_rate"]) for row in current_rows], dtype=np.float64),
            "quality_gap": np.asarray([parse_float(row["quality_gap"]) for row in current_rows], dtype=np.float64),
        }
    return output


def _build_per_bit_quality_context(config: dict[str, Any]) -> tuple[LoadedEmbeddingSplit, LoadedEmbeddingSplit, np.ndarray, np.ndarray, dict[str, np.ndarray], dict[str, np.ndarray]]:
    train_split = load_embedding_npz(config["inputs"]["train_embeddings_npz"]["path"], "train")
    test_split = load_embedding_npz(config["inputs"]["test_embeddings_npz"]["path"], "test")
    if train_split.embeddings is None or test_split.embeddings is None:
        raise FileNotFoundError("Required embeddings are missing; BQ-CT audit cannot proceed.")

    train_bits = hard_sign_binary(train_split.embeddings)
    test_bits = hard_sign_binary(test_split.embeddings)
    per_bit_rows = _load_optional_csv(config, "stageA_per_bit_quality_csv")
    if per_bit_rows:
        parsed = _parse_per_bit_quality_rows(per_bit_rows)
        train_arrays = parsed.get("train")
        test_arrays = parsed.get("test")
        if train_arrays is None or test_arrays is None:
            per_bit_rows = []

    if not per_bit_rows:
        _, train_arrays, _ = compute_exact_per_bit_quality("train", train_split.embeddings, train_bits, train_split)
        _, test_arrays, _ = compute_exact_per_bit_quality("test", test_split.embeddings, test_bits, test_split)

    return train_split, test_split, train_bits, test_bits, train_arrays, test_arrays


def _fallback_full1024_row(test_split: LoadedEmbeddingSplit, test_bits: np.ndarray) -> dict[str, Any]:
    summary, _, _ = evaluate_pair_pack(test_bits, build_frozen_eval_pairs(test_split))
    row = {
        "protocol": "frozen_protocol_gate",
        "binarization_type": "hard_sign",
        "threshold": 0,
        "binary_length": int(test_bits.shape[1]),
        "num_genuine_pairs": summary["num_genuine_pairs"],
        "num_impostor_pairs": summary["num_impostor_pairs"],
    }
    row.update(summary)
    return row


def _fallback_allpairs_row(test_split: LoadedEmbeddingSplit, test_bits: np.ndarray) -> dict[str, Any]:
    summary, _, _ = evaluate_pair_pack(test_bits, build_all_pairs(test_split))
    row = {
        "protocol": "all_pairs",
        "binarization_type": "hard_sign",
        "threshold": 0,
        "binary_length": int(test_bits.shape[1]),
        "num_genuine_pairs": summary["num_genuine_pairs"],
        "num_impostor_pairs": summary["num_impostor_pairs"],
    }
    row.update(summary)
    return row


def _selected_metric_bundle(metric_arrays: dict[str, np.ndarray], weights: np.ndarray) -> dict[str, float]:
    entropy = entropy_from_probability(metric_arrays["bit_mean"])
    return {
        "genuine_flip_rate": weighted_mean(metric_arrays["genuine_flip_rate"], weights),
        "impostor_diff_rate": weighted_mean(metric_arrays["impostor_diff_rate"], weights),
        "quality_gap": weighted_mean(metric_arrays["quality_gap"], weights),
        "near_zero_ratio_010": weighted_mean(metric_arrays["near_zero_ratio_010"], weights),
        "abs_confidence_mean": weighted_mean(metric_arrays["abs_confidence_mean"], weights),
        "balance_deviation": weighted_mean(np.abs(metric_arrays["bit_mean"] - 0.5), weights),
        "bit_entropy": weighted_mean(entropy, weights),
    }


def _global_metric_bundle(metric_arrays: dict[str, np.ndarray]) -> dict[str, float]:
    entropy = entropy_from_probability(metric_arrays["bit_mean"])
    return {
        "genuine_flip_rate": float(np.mean(metric_arrays["genuine_flip_rate"])),
        "impostor_diff_rate": float(np.mean(metric_arrays["impostor_diff_rate"])),
        "quality_gap": float(np.mean(metric_arrays["quality_gap"])),
        "near_zero_ratio_010": float(np.mean(metric_arrays["near_zero_ratio_010"])),
        "abs_confidence_mean": float(np.mean(metric_arrays["abs_confidence_mean"])),
        "balance_deviation": float(np.mean(np.abs(metric_arrays["bit_mean"] - 0.5))),
        "bit_entropy": float(np.mean(entropy)),
        "effective_bit_count": float(np.sum(entropy)),
    }


def _average_selected_audit_rows(rows: list[dict[str, str]]) -> dict[str, float]:
    if not rows:
        return {}
    keys = [
        "selected_train_confidence_mean",
        "selected_train_genuine_flip_mean",
        "selected_train_reliability_score_mean",
        "selected_low_0_255_ratio",
        "selected_mid_256_767_ratio",
        "selected_high_768_1023_ratio",
    ]
    output: dict[str, float] = {}
    for key in keys:
        values = [parse_float(row.get(key)) for row in rows]
        clean = [value for value in values if not math.isnan(value)]
        output[key] = float(np.mean(clean)) if clean else math.nan
    return output


def _build_selected_quality_context(
    config: dict[str, Any],
    train_split: LoadedEmbeddingSplit,
    test_split: LoadedEmbeddingSplit,
    train_bits: np.ndarray,
    test_bits: np.ndarray,
    train_arrays: dict[str, np.ndarray],
    test_arrays: dict[str, np.ndarray],
    final_manifest: dict[str, Any],
) -> dict[str, Any]:
    selector_cfg = final_manifest.get("config", {}).get("selector", {})
    reliability_cfg = final_manifest.get("config", {}).get("reliability", {})
    matching_cfg = final_manifest.get("config", {}).get("matching", {})
    metric_policy = config["metric_policy"]

    w_conf = float(reliability_cfg.get("w_conf", 0.3))
    w_stab = float(reliability_cfg.get("w_stab", 0.7))
    G = int(selector_cfg.get("G", metric_policy["selected_bits"]))
    eta = float(selector_cfg.get("eta", 0.04))
    order = int(selector_cfg.get("order", 6))
    burn_in = int(selector_cfg.get("burn_in", 100))
    seed_prefix = str(metric_policy.get("seed_prefix", "stability"))
    num_seeds = int(metric_policy.get("num_ctm_seeds", 100))
    confidence_power = float(matching_cfg.get("confidence_power", 2.0))

    reliability = compute_reliability_score(
        train_arrays["abs_confidence_mean"],
        train_arrays["genuine_flip_rate"],
        w_conf=w_conf,
        w_stab=w_stab,
    )
    source = prepare_d4_source(
        test_split,
        test_bits,
        np.abs(np.asarray(test_split.embeddings, dtype=np.float32)),
        confidence_power=confidence_power,
    )
    aggregate, seed_rows, selected_pack = evaluate_large_seed_block(
        source,
        reliability,
        seed_prefix=seed_prefix,
        num_seeds=num_seeds,
        G=G,
        eta=eta,
        order=order,
        burn_in=burn_in,
    )

    frequency = np.zeros(test_bits.shape[1], dtype=np.int64)
    total_selected_instances = 0
    for seed_index in range(num_seeds):
        for user_id in source.users:
            selected_indices = selected_pack.correct[int(seed_index)][user_id]
            frequency[selected_indices] += 1
            total_selected_instances += int(selected_indices.size)

    selected_available = int(np.sum(frequency)) > 0
    selected_train = _selected_metric_bundle(train_arrays, frequency) if selected_available else {}
    selected_test = _selected_metric_bundle(test_arrays, frequency) if selected_available else {}
    global_train = _global_metric_bundle(train_arrays)
    global_test = _global_metric_bundle(test_arrays)
    audit_rows = _load_optional_csv(config, "final_d4_selected_bits_audit_csv")
    audit_summary = _average_selected_audit_rows(audit_rows)

    return {
        "available": selected_available,
        "params": {
            "w_conf": w_conf,
            "w_stab": w_stab,
            "G": G,
            "eta": eta,
            "order": order,
            "burn_in": burn_in,
            "seed_prefix": seed_prefix,
            "num_seeds": num_seeds,
            "confidence_power": confidence_power,
        },
        "aggregate": aggregate,
        "seed_rows_mean": {
            key: float(np.mean([float(row[key]) for row in seed_rows])) for key in seed_rows[0].keys()
        }
        if seed_rows
        else {},
        "reliability_mean": float(np.mean(reliability)),
        "reliability_selected_mean": weighted_mean(reliability, frequency) if selected_available else math.nan,
        "selected_frequency": frequency,
        "selected_total_instances": int(total_selected_instances),
        "selected_nonzero_bits": int(np.sum(frequency > 0)),
        "selected_frequency_min": int(np.min(frequency[frequency > 0])) if np.any(frequency > 0) else 0,
        "selected_frequency_max": int(np.max(frequency)) if frequency.size else 0,
        "global_train": global_train,
        "selected_train": selected_train,
        "global_test": global_test,
        "selected_test": selected_test,
        "audit_summary": audit_summary,
        "audit_rows_found": int(len(audit_rows)),
        "train_selector_quality_note": "train_only_selector_quality_diagnostic",
        "test_selector_quality_note": "test_deployment_subset_diagnostic",
    }


def load_context(config_path: str | Path | None = None) -> dict[str, Any]:
    config = load_config(config_path)
    input_audit = audit_input_resources(config)
    train_split, test_split, train_bits, test_bits, train_arrays, test_arrays = _build_per_bit_quality_context(config)

    stagea_summary_rows = _load_optional_csv(config, "stageA_summary_csv")
    full1024_rows = _load_optional_csv(config, "stageA_full1024_eval_csv")
    allpairs_rows = _load_optional_csv(config, "stageA_allpairs_eval_csv")
    frozen_d4_rows = _load_optional_csv(config, "stageA_frozen_d4_eval_csv")
    recomputed_d4_rows = _load_optional_csv(config, "stageA_recomputed_d4_eval_csv")
    unknown_summary_rows = _load_optional_csv(config, "unknown_audit_summary_csv")
    fixed_threshold_rows = _load_optional_csv(config, "fixed_threshold_audit_csv")
    bootstrap_unknown_rows = _load_optional_csv(config, "bootstrap_unknown_ci_csv")
    pareto_master_rows = _load_optional_csv(config, "pareto_master_table_csv")
    final_candidate_v12_rows = _load_optional_csv(config, "final_candidate_table_v12_csv")
    paper_final_candidate_rows = _load_optional_csv(config, "paper_final_candidate_table_csv")
    paper_final_master_rows = _load_optional_csv(config, "paper_final_master_results_csv")
    main_ctm_comparison_rows = _load_optional_csv(config, "paper_main_ctm_comparison_csv")

    full1024_row = first_row(full1024_rows) or _fallback_full1024_row(test_split, test_bits)
    allpairs_row = first_row(allpairs_rows) or _fallback_allpairs_row(test_split, test_bits)
    stagea_summary_row = first_row(stagea_summary_rows) or {}
    frozen_d4_row = first_row(frozen_d4_rows) or {}
    recomputed_d4_row = first_row(recomputed_d4_rows) or {}
    final_d4_results = _load_optional_json(config, "final_d4_results_json")
    final_d4_manifest = _load_optional_json(config, "final_d4_manifest_json")
    pareto_v12_report = _load_optional_json(config, "pareto_v12_decision_report_json")
    pareto_report_text = read_text(config["inputs"]["pareto_report_v12_md"]["path"]) if Path(config["inputs"]["pareto_report_v12_md"]["path"]).exists() else ""

    selected_quality = _build_selected_quality_context(
        config,
        train_split,
        test_split,
        train_bits,
        test_bits,
        train_arrays,
        test_arrays,
        final_d4_manifest,
    )

    return {
        "config": config,
        "input_audit": input_audit,
        "train_split": train_split,
        "test_split": test_split,
        "train_bits": train_bits,
        "test_bits": test_bits,
        "train_bit_arrays": train_arrays,
        "test_bit_arrays": test_arrays,
        "train_entropy": entropy_from_probability(train_arrays["bit_mean"]),
        "test_entropy": entropy_from_probability(test_arrays["bit_mean"]),
        "stagea_summary_row": stagea_summary_row,
        "full1024_row": full1024_row,
        "allpairs_row": allpairs_row,
        "frozen_d4_row": frozen_d4_row,
        "recomputed_d4_row": recomputed_d4_row,
        "final_d4_results": final_d4_results,
        "final_d4_manifest": final_d4_manifest,
        "pareto_v12_report": pareto_v12_report,
        "pareto_report_text": pareto_report_text,
        "unknown_summary_by_id": rows_by_key(unknown_summary_rows, "method_id"),
        "fixed_threshold_by_id": rows_by_key(fixed_threshold_rows, "method_id"),
        "bootstrap_unknown_by_id_metric": rows_by_keys(bootstrap_unknown_rows, "method_id", "metric"),
        "pareto_master_by_id": rows_by_key(pareto_master_rows, "method_id"),
        "final_candidate_v12_by_id": rows_by_key(final_candidate_v12_rows, "method_id"),
        "paper_final_candidates_by_method": rows_by_key(paper_final_candidate_rows, "Method"),
        "paper_final_master_by_id": rows_by_key(paper_final_master_rows, "internal_method_id"),
        "main_ctm_comparison_by_method": rows_by_key(main_ctm_comparison_rows, "Method"),
        "selected_quality": selected_quality,
    }

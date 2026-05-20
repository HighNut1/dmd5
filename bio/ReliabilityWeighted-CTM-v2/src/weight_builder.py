from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from .embedding_loader import LoadedSource
from .weighted_distance import normalize_score, selected_indices_by_local_id


FORMULAS: dict[str, dict[str, float]] = {
    "stability_only": {"a": 1.0, "b": 0.0, "c": 0.0, "d": 0.0, "e": 0.0},
    "separation_only": {"a": 0.0, "b": 1.0, "c": 0.0, "d": 0.0, "e": 0.0},
    "confidence_only": {"a": 0.0, "b": 0.0, "c": 1.0, "d": 0.0, "e": 0.0},
    "stability+separation": {"a": 1.0, "b": 1.0, "c": 0.0, "d": 0.0, "e": 0.0},
    "stability+confidence": {"a": 1.0, "b": 0.0, "c": 1.0, "d": 0.0, "e": 0.0},
    "stability+separation+balance": {"a": 1.0, "b": 1.0, "c": 0.0, "d": 1.0, "e": 0.0},
    "stability+separation+confidence+balance-nearzero": {"a": 1.0, "b": 1.0, "c": 1.0, "d": 1.0, "e": 1.0},
}


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _score(rows: list[dict[str, str]], coeff: dict[str, float]) -> np.ndarray:
    stability = normalize_score(np.asarray([float(r["stability"]) for r in rows], dtype=np.float64))
    separation = normalize_score(np.asarray([float(r["separation"]) for r in rows], dtype=np.float64))
    confidence = normalize_score(np.asarray([float(r["confidence_median"]) for r in rows], dtype=np.float64))
    balance = normalize_score(np.asarray([float(r["bit_balance"]) for r in rows], dtype=np.float64))
    nearzero = normalize_score(np.asarray([float(r["near_zero_ratio_tau005"]) for r in rows], dtype=np.float64))
    raw = (
        coeff["a"] * stability
        + coeff["b"] * separation
        + coeff["c"] * confidence
        + coeff["d"] * balance
        - coeff["e"] * nearzero
    )
    return np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def _effective_dim(weights: np.ndarray, source: LoadedSource, config: dict[str, Any]) -> int:
    if not bool(config.get("selected_dims_available", True)):
        return int(np.count_nonzero(weights))
    try:
        selected_by_user, _ = selected_indices_by_local_id(source.train.local_finger_ids.astype(str), config, int(source.z_dim))
        counts = [int(np.count_nonzero(weights[sel] > 0)) for sel in selected_by_user.values()]
        return int(round(float(np.mean(counts)))) if counts else int(np.count_nonzero(weights))
    except Exception:  # noqa: BLE001
        return int(np.count_nonzero(weights))


def _write_weight_files(root: Path, source_id: str, config_id: str, payload: dict[str, Any], weights: np.ndarray) -> tuple[str, str]:
    wdir = root / "cache" / "weights" / source_id
    wdir.mkdir(parents=True, exist_ok=True)
    json_path = wdir / f"{config_id}.json"
    csv_path = wdir / f"{config_id}.csv"
    json_payload = dict(payload)
    json_payload["weights"] = [float(x) for x in weights.tolist()]
    json_path.write_text(json.dumps(json_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["bit_index", "weight", "source_id", "weight_config_id"])
        writer.writeheader()
        for i, w in enumerate(weights):
            writer.writerow({"bit_index": i, "weight": float(w), "source_id": source_id, "weight_config_id": config_id})
    return str(json_path), str(csv_path)


def _record(
    root: Path,
    source: LoadedSource,
    config: dict[str, Any],
    formula_type: str,
    formula: str,
    coeff: dict[str, float] | None,
    weights: np.ndarray,
    w_max: float | str = "",
    low_q: float | str = "",
    high_q: float | str = "",
    keep_ratio: float | str = "",
    threshold: float | str = "",
) -> dict[str, Any] | None:
    effective = _effective_dim(weights, source, config)
    if effective < int(config.get("min_effective_dim", 384)):
        return None
    nonzero = int(np.count_nonzero(weights > 0))
    source_id = source.source_id
    safe_formula = formula.replace("+", "plus").replace("-", "minus").replace(".", "p").replace("/", "_")
    parts = [formula_type, safe_formula]
    if w_max != "":
        parts.append(f"w{str(w_max).replace('.', 'p')}")
    if low_q != "":
        parts.append(f"l{str(low_q).replace('.', 'p')}")
    if high_q != "":
        parts.append(f"h{str(high_q).replace('.', 'p')}")
    if keep_ratio != "":
        parts.append(f"k{str(keep_ratio).replace('.', 'p')}")
    if threshold != "":
        parts.append(f"t{str(threshold).replace('.', 'p')}")
    config_id = "__".join(parts)
    payload = {
        "weight_config_id": config_id,
        "source_id": source_id,
        "formula_type": formula_type,
        "formula": formula,
        "coefficients": coeff or {},
        "w_max": w_max,
        "low_q": low_q,
        "high_q": high_q,
        "keep_ratio": keep_ratio,
        "threshold": threshold,
        "effective_dim": effective,
        "nonzero_weight_count": nonzero,
        "weight_mean": float(np.mean(weights)),
        "weight_std": float(np.std(weights)),
        "selected_dims_used": True,
    }
    json_path, csv_path = _write_weight_files(root, source_id, config_id, payload, weights.astype(np.float32))
    payload["weight_json"] = json_path
    payload["weight_csv"] = csv_path
    return payload


def build_weight_configs(config: dict[str, Any], sources: dict[str, LoadedSource]) -> list[dict[str, Any]]:
    root = Path(config["experiment_root"])
    rows_out: list[dict[str, Any]] = []
    for source in sources.values():
        rel_path = root / "results" / f"bit_reliability_{source.source_id}.csv"
        if not rel_path.exists():
            continue
        rows = _read_csv(rel_path)
        dim = int(source.z_dim)
        one = np.ones(dim, dtype=np.float32)
        baseline = _record(root, source, config, "baseline", "hard_finald4_baseline", {}, one, w_max="")
        if baseline:
            rows_out.append(baseline)
        scores = {name: _score(rows, coeff) for name, coeff in FORMULAS.items()}
        for name, score in scores.items():
            coeff = FORMULAS[name]
            for w_max in config.get("w_max_grid", [1, 2, 5]):
                weights = np.clip(score, 0.0, float(w_max)).astype(np.float32)
                rec = _record(root, source, config, "static_continuous_weight", name, coeff, weights, w_max=float(w_max))
                if rec:
                    rows_out.append(rec)
            for low_q in config.get("low_quantile_grid", [0.1, 0.2, 0.3]):
                for high_q in config.get("high_quantile_grid", [0.7, 0.8, 0.9]):
                    if float(low_q) >= float(high_q):
                        continue
                    lo = float(np.quantile(score, float(low_q)))
                    hi = float(np.quantile(score, float(high_q)))
                    weights = np.ones(dim, dtype=np.float32)
                    weights[score <= lo] = 0.0
                    weights[score >= hi] = 2.0
                    rec = _record(root, source, config, "discrete_012_weight", name, coeff, weights, low_q=float(low_q), high_q=float(high_q))
                    if rec:
                        rows_out.append(rec)
            for keep_ratio in config.get("keep_ratio_grid", [0.5, 0.6, 0.7, 0.8, 0.9]):
                threshold = float(np.quantile(score, 1.0 - float(keep_ratio)))
                weights = (score >= threshold).astype(np.float32)
                rec = _record(root, source, config, "hard_gate_ternary_weight", name, coeff, weights, keep_ratio=float(keep_ratio), threshold=threshold)
                if rec:
                    rows_out.append(rec)
        nearzero = np.asarray([float(r["near_zero_ratio_tau005"]) for r in rows], dtype=np.float32)
        for threshold in config.get("near_zero_gate_threshold_grid", [0.1, 0.2, 0.3, 0.4]):
            weights = (nearzero <= float(threshold)).astype(np.float32)
            rec = _record(root, source, config, "near_zero_gate", "near_zero_ratio_tau005", {}, weights, threshold=float(threshold))
            if rec:
                rows_out.append(rec)
    fields = [
        "weight_config_id", "source_id", "formula_type", "formula", "coefficients", "w_max", "low_q", "high_q",
        "keep_ratio", "threshold", "effective_dim", "nonzero_weight_count", "weight_mean", "weight_std",
        "selected_dims_used", "weight_json", "weight_csv",
    ]
    path = root / "results" / "weight_config_inventory.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows_out:
            writer.writerow({key: row.get(key, "") for key in fields})
    return rows_out


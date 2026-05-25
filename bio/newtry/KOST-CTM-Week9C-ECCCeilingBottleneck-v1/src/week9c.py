"""Week9C no-training ECC ceiling audit.

This audit estimates whether Week9A/Week9B failed mostly because the toy ECC is
too weak or because the binary representation itself is too unstable. It does
not train, does not read DB2, and never uses DB1 final for selection.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
BIO_ROOT = ROOT.parents[1]
RESULTS = ROOT / "results"
REPORTS = ROOT / "reports"

WEEK7A = BIO_ROOT / "newtry/KOST-CTM-Week7A-RMDGUpstream-v1"
WEEK9A = BIO_ROOT / "newtry/KOST-CTM-Week9A-MinSecureTemplate-v1"
WEEK9B = BIO_ROOT / "newtry/KOST-CTM-Week9B-StableBitStrongECC-v1"
WEEK2 = BIO_ROOT / "newtry/KOST-CTM-Week2FreshValidation-v1"
SELECTED_DIMS = BIO_ROOT / "newtry/KOST-CTM-Week4A-UpstreamRescueAudit-v1/results/selected_dim_sets/top768_calibration_reliability.json"

VARIANTS = ("A2_WALSH_BINARY768", "A2_SIMHASH_RP768")
SECURITY_BITS = (32, 48, 64)
TARGET_FARS = (0.0, 0.001, 0.005, 0.01, "week9a", 0.05, 0.10)
BIT_SEED = 20260523
KEY_SEED = 20260524
WRONG_KEY_SEED = 20260525


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _assert_no_db2(path_or_text: str | Path) -> None:
    text = str(path_or_text).replace("\\", "/").lower()
    forbidden = ("fvc2002/db2", "db2_a", "/db2/", "\\db2\\")
    if any(token in text for token in forbidden):
        raise RuntimeError(f"DB2 access is forbidden: {path_or_text}")


def _assert_write_scope(path: Path) -> None:
    resolved = path.resolve()
    try:
        resolved.relative_to(ROOT.resolve())
    except ValueError as exc:
        raise RuntimeError(f"refusing to write outside Week9C root: {path}") from exc


def _rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(BIO_ROOT.resolve()))
    except ValueError:
        return str(path)


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, Path):
        return _rel(value)
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float):
        return None if not math.isfinite(value) else float(value)
    return value


def _write_json(path: Path, payload: Any) -> None:
    _assert_write_scope(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_json_safe(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _csv_cell(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, float) and not math.isfinite(value):
        return "nan"
    return value


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    _assert_write_scope(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fields: list[str] = []
        seen: set[str] = set()
        for row in rows:
            for key in row:
                if key not in seen:
                    seen.add(key)
                    fields.append(key)
        fieldnames = fields
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: _csv_cell(row.get(k, "")) for k in fieldnames})


def _read_json(path: Path) -> dict[str, Any]:
    _assert_no_db2(path)
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8", errors="ignore"))


def _read_csv(path: Path) -> list[dict[str, str]]:
    _assert_no_db2(path)
    if not path.exists():
        return []
    with path.open(encoding="utf-8", errors="ignore", newline="") as handle:
        return list(csv.DictReader(handle))


def _sha256(path: Path) -> str | None:
    _assert_no_db2(path)
    if not path.exists() or not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _finite_float(value: Any) -> float:
    try:
        x = float(value)
    except (TypeError, ValueError):
        return math.nan
    return x if math.isfinite(x) else math.nan


def _fmt(value: Any, digits: int = 6) -> str:
    x = _finite_float(value)
    return "nan" if not math.isfinite(x) else f"{x:.{digits}f}"


def _normalize_path(path_text: str) -> str:
    text = str(path_text).replace("\\", "/")
    bio = str(BIO_ROOT).replace("\\", "/").rstrip("/")
    if text.startswith(bio + "/"):
        return text[len(bio) + 1 :]
    marker = "/data/processed/"
    if marker in text:
        return "data/processed/" + text.split(marker, 1)[1]
    return text.lstrip("./")


def _load_npz(path: Path) -> dict[str, Any]:
    _assert_no_db2(path)
    data = np.load(path, allow_pickle=True)
    return {
        "z": np.asarray(data["prebinary_z"], dtype=np.float32),
        "paths": np.asarray(data["image_paths"]).astype(str),
        "fingers": np.asarray(data["finger_ids"]).astype(str),
        "split": str(np.asarray(data["split"]).reshape(-1)[0]),
    }


def _selected_dims() -> list[int]:
    data = _read_json(SELECTED_DIMS)
    dims = [int(x) for x in data.get("dims", [])]
    if len(dims) < 768:
        raise RuntimeError(f"selected dims too short: {SELECTED_DIMS}")
    return dims[:768]


def _standardize(z: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return (z.astype(np.float32) - mean) / std


def _fwht(x: np.ndarray) -> np.ndarray:
    y = x.astype(np.float32, copy=True)
    n = y.shape[1]
    h = 1
    while h < n:
        y = y.reshape(y.shape[0], -1, h * 2)
        a = y[:, :, :h].copy()
        b = y[:, :, h : h * 2].copy()
        y[:, :, :h] = a + b
        y[:, :, h : h * 2] = a - b
        y = y.reshape(y.shape[0], n)
        h *= 2
    return y / math.sqrt(n)


def _walsh_bits(z: np.ndarray, mean: np.ndarray, std: np.ndarray, dims: list[int], seed: int) -> np.ndarray:
    zn = _standardize(z, mean, std)
    rng = np.random.default_rng(seed)
    signs = rng.choice(np.asarray([-1.0, 1.0], dtype=np.float32), size=(zn.shape[1],))
    h = _fwht(zn * signs[None, :])
    return (h[:, dims] >= 0.0).astype(np.bool_)


def _simhash_bits(z: np.ndarray, mean: np.ndarray, std: np.ndarray, seed: int) -> np.ndarray:
    zn = _standardize(z, mean, std)
    rng = np.random.default_rng(seed)
    proj = rng.standard_normal((zn.shape[1], 768), dtype=np.float32)
    proj /= np.linalg.norm(proj, axis=0, keepdims=True) + 1e-6
    return (zn @ proj >= 0.0).astype(np.bool_)


def _dynamic_pairs(fingers: np.ndarray, split: str) -> dict[str, np.ndarray]:
    left: list[int] = []
    right: list[int] = []
    labels: list[int] = []
    pair_ids: list[str] = []
    for i in range(len(fingers)):
        for j in range(i + 1, len(fingers)):
            left.append(i)
            right.append(j)
            labels.append(int(fingers[i] == fingers[j]))
            pair_ids.append(f"{split}_{i}_{j}")
    return {
        "pair_id": np.asarray(pair_ids, dtype=object),
        "left": np.asarray(left, dtype=np.int32),
        "right": np.asarray(right, dtype=np.int32),
        "labels": np.asarray(labels, dtype=np.int8),
        "split": split,
    }


def _final_pairs(paths: np.ndarray) -> dict[str, np.ndarray]:
    index = {_normalize_path(str(p)): i for i, p in enumerate(paths)}
    pair_ids: list[str] = []
    left: list[int] = []
    right: list[int] = []
    labels: list[int] = []
    for row in _read_csv(WEEK2 / "pair_tables/pairs_final_test.csv"):
        li = index.get(_normalize_path(row["left_path"]))
        ri = index.get(_normalize_path(row["right_path"]))
        if li is None or ri is None:
            continue
        pair_ids.append(row["pair_id"])
        left.append(li)
        right.append(ri)
        labels.append(int(row["label"]))
    return {
        "pair_id": np.asarray(pair_ids, dtype=object),
        "left": np.asarray(left, dtype=np.int32),
        "right": np.asarray(right, dtype=np.int32),
        "labels": np.asarray(labels, dtype=np.int8),
        "split": "db1_final_diagnostic",
    }


def _keyed_transform(bits: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(bits.shape[1])
    mask = rng.integers(0, 2, size=bits.shape[1], dtype=np.uint8).astype(np.bool_)
    return np.logical_xor(bits[:, perm], mask[None, :])


def _metric(labels: np.ndarray, accept: np.ndarray) -> dict[str, Any]:
    genuine = labels == 1
    impostor = labels == 0
    genuine_n = int(genuine.sum())
    impostor_n = int(impostor.sum())
    gar = float(accept[genuine].mean()) if genuine_n else math.nan
    far = float(accept[impostor].mean()) if impostor_n else math.nan
    frr = 1.0 - gar if math.isfinite(gar) else math.nan
    balanced = (far + frr) / 2.0 if math.isfinite(far) and math.isfinite(frr) else math.nan
    return {
        "pair_count": int(labels.size),
        "genuine_pairs": genuine_n,
        "impostor_pairs": impostor_n,
        "gar": gar,
        "far": far,
        "frr": frr,
        "balanced": balanced,
    }


def _file_record(path: Path, role: str, required: bool = True) -> dict[str, Any]:
    return {
        "role": role,
        "path": _rel(path),
        "found": path.exists(),
        "required": required,
        "sha256": _sha256(path),
        "read_only": True,
    }


def _audit_resources(no_network: bool, no_db2: bool) -> dict[str, Any]:
    files = [
        _file_record(WEEK9B / "results/week9b_decision.json", "week9b_decision"),
        _file_record(WEEK9B / "results/strong_ecc_tradeoff.csv", "week9b_strong_ecc_tradeoff"),
        _file_record(WEEK9A / "results/week9a_decision.json", "week9a_decision"),
        _file_record(WEEK7A / "embeddings/G0_replay_current_inner_val.npz", "a2_current_inner_embedding"),
        _file_record(WEEK7A / "embeddings/G0_replay_db1_inner_val.npz", "a2_db1_inner_embedding"),
        _file_record(WEEK7A / "embeddings/G0_replay_db1_final_diagnostic.npz", "a2_db1_final_diagnostic_embedding"),
        _file_record(WEEK2 / "pair_tables/pairs_final_test.csv", "db1_final_pair_table"),
        _file_record(SELECTED_DIMS, "selected_dims_dev_only_source"),
    ]
    payload = {
        "phase": "week9c_ecc_ceiling_bottleneck",
        "timestamp_utc": _now(),
        "training_run": False,
        "network_access": False if no_network else "not_requested_but_not_used",
        "DB2_accessed": False,
        "DB2_forbidden": bool(no_db2),
        "DB1_final_used_for_training": False,
        "DB1_final_used_for_selection": False,
        "old_directories_modified": False,
        "external_download": False,
        "deploy_ready_claim": False,
        "fresh_validation_claim": False,
        "files": files,
        "blocking_issue": any((not f["found"]) and f["required"] for f in files),
    }
    _write_json(RESULTS / "resource_audit.json", payload)
    return payload


def _build_bits_and_pairs() -> tuple[dict[str, dict[str, np.ndarray]], dict[str, dict[str, np.ndarray]], dict[str, Any]]:
    cur = _load_npz(WEEK7A / "embeddings/G0_replay_current_inner_val.npz")
    db1 = _load_npz(WEEK7A / "embeddings/G0_replay_db1_inner_val.npz")
    final = _load_npz(WEEK7A / "embeddings/G0_replay_db1_final_diagnostic.npz")
    z_fit = np.concatenate([cur["z"], db1["z"]], axis=0)
    mean = z_fit.mean(axis=0, keepdims=True)
    std = z_fit.std(axis=0, keepdims=True) + 1e-6
    dims = _selected_dims()
    data = {"current_inner": cur, "db1_inner": db1, "db1_final_diagnostic": final}
    bits = {variant: {} for variant in VARIANTS}
    for split, item in data.items():
        bits["A2_WALSH_BINARY768"][split] = _walsh_bits(item["z"], mean, std, dims, BIT_SEED)
        bits["A2_SIMHASH_RP768"][split] = _simhash_bits(item["z"], mean, std, BIT_SEED)
    pairs = {
        "current_inner": _dynamic_pairs(cur["fingers"], "current_inner"),
        "db1_inner": _dynamic_pairs(db1["fingers"], "db1_inner"),
        "db1_final_diagnostic": _final_pairs(final["paths"]),
    }
    inventory = {
        "current_inner_images": int(cur["z"].shape[0]),
        "db1_inner_images": int(db1["z"].shape[0]),
        "db1_final_diagnostic_images": int(final["z"].shape[0]),
        "current_inner_pairs": int(pairs["current_inner"]["labels"].size),
        "db1_inner_pairs": int(pairs["db1_inner"]["labels"].size),
        "db1_final_diagnostic_pairs": int(pairs["db1_final_diagnostic"]["labels"].size),
        "selected_dims_count": len(dims),
        "DB1_final_used_for_selection": False,
    }
    _write_json(RESULTS / "bit_source_inventory.json", inventory)
    return bits, pairs, inventory


def _errors_for_pairs(bits_left: np.ndarray, bits_right: np.ndarray, pairs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    diff = np.logical_xor(bits_left[pairs["left"]], bits_right[pairs["right"]])
    total_errors = diff.sum(axis=1).astype(np.int16)
    out = {"total_errors": total_errors}
    for security_bits in SECURITY_BITS:
        rep = bits_left.shape[1] // security_bits
        block = diff[:, : security_bits * rep].reshape(diff.shape[0], security_bits, rep).sum(axis=2).astype(np.int16)
        out[f"max_block_errors_{security_bits}"] = block.max(axis=1)
        out[f"mean_block_errors_{security_bits}"] = block.mean(axis=1)
    return out


def _write_error_distribution(variant_errors: dict[str, dict[str, dict[str, np.ndarray]]], pairs: dict[str, dict[str, np.ndarray]]) -> None:
    rows: list[dict[str, Any]] = []
    for variant, split_map in variant_errors.items():
        for split, err in split_map.items():
            pair = pairs["db1_inner"] if split == "wrong_key_db1" else pairs[split]
            labels = pair["labels"]
            for idx in range(labels.size):
                rows.append(
                    {
                        "variant": variant,
                        "split": split,
                        "pair_id": str(pair["pair_id"][idx]),
                        "label": int(labels[idx]),
                        "bit_errors": int(err["total_errors"][idx]),
                        "bit_error_rate": float(err["total_errors"][idx] / 768.0),
                        "max_block_errors_32": int(err["max_block_errors_32"][idx]),
                        "max_block_errors_48": int(err["max_block_errors_48"][idx]),
                        "max_block_errors_64": int(err["max_block_errors_64"][idx]),
                    }
                )
    _write_csv(RESULTS / "bit_error_distribution.csv", rows)


def _accept_by_block(err: dict[str, np.ndarray], security_bits: int, threshold: int) -> np.ndarray:
    return err[f"max_block_errors_{security_bits}"] <= threshold


def _accept_by_total(err: dict[str, np.ndarray], threshold: int) -> np.ndarray:
    return err["total_errors"] <= threshold


def _combined_dev_metric(current: dict[str, Any], db1: dict[str, Any]) -> dict[str, Any]:
    genuine = int(current["genuine_pairs"] + db1["genuine_pairs"])
    impostor = int(current["impostor_pairs"] + db1["impostor_pairs"])
    gar = (current["gar"] * current["genuine_pairs"] + db1["gar"] * db1["genuine_pairs"]) / max(genuine, 1)
    far = (current["far"] * current["impostor_pairs"] + db1["far"] * db1["impostor_pairs"]) / max(impostor, 1)
    frr = 1.0 - gar
    return {"gar": gar, "far": far, "frr": frr, "balanced": (far + frr) / 2.0, "genuine_pairs": genuine, "impostor_pairs": impostor}


def _evaluate_ceiling(variant_errors: dict[str, dict[str, dict[str, np.ndarray]]], pairs: dict[str, dict[str, np.ndarray]], week9a_far: float) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    summary_rows: list[dict[str, Any]] = []
    oracle_rows: list[dict[str, Any]] = []
    targets = [week9a_far if x == "week9a" else float(x) for x in TARGET_FARS]
    target_names = ["week9a_best_far" if x == "week9a" else str(x) for x in TARGET_FARS]
    for variant in VARIANTS:
        errs = variant_errors[variant]
        labels_cur = pairs["current_inner"]["labels"]
        labels_db1 = pairs["db1_inner"]["labels"]
        labels_diag = pairs["db1_final_diagnostic"]["labels"]
        for security_bits in SECURITY_BITS:
            rep_count = 768 // security_bits
            for decoder_family in ("block_t_error", "total_t_error_oracle"):
                if decoder_family == "block_t_error":
                    thresholds = list(range(rep_count + 1))
                    threshold_name = "max_block_errors"
                else:
                    thresholds = list(range(0, 769, 4))
                    if thresholds[-1] != 768:
                        thresholds.append(768)
                    threshold_name = "total_bit_errors"
                family_rows: list[dict[str, Any]] = []
                for threshold in thresholds:
                    if decoder_family == "block_t_error":
                        acc_cur = _accept_by_block(errs["current_inner"], security_bits, threshold)
                        acc_db1 = _accept_by_block(errs["db1_inner"], security_bits, threshold)
                        acc_diag = _accept_by_block(errs["db1_final_diagnostic"], security_bits, threshold)
                        acc_wrong = _accept_by_block(errs["wrong_key_db1"], security_bits, threshold)
                    else:
                        acc_cur = _accept_by_total(errs["current_inner"], threshold)
                        acc_db1 = _accept_by_total(errs["db1_inner"], threshold)
                        acc_diag = _accept_by_total(errs["db1_final_diagnostic"], threshold)
                        acc_wrong = _accept_by_total(errs["wrong_key_db1"], threshold)
                    cur = _metric(labels_cur, acc_cur)
                    db1 = _metric(labels_db1, acc_db1)
                    diag = _metric(labels_diag, acc_diag)
                    wrong = _metric(labels_db1, acc_wrong)
                    dev = _combined_dev_metric(cur, db1)
                    row = {
                        "variant": variant,
                        "decoder_family": decoder_family,
                        "threshold_name": threshold_name,
                        "threshold": int(threshold),
                        "security_bits": security_bits,
                        "rep_count": rep_count,
                        "helper_bits": 768,
                        "dev_gar": dev["gar"],
                        "dev_far": dev["far"],
                        "dev_frr": dev["frr"],
                        "dev_balanced": dev["balanced"],
                        "current_gar": cur["gar"],
                        "current_far": cur["far"],
                        "db1_inner_gar": db1["gar"],
                        "db1_inner_far": db1["far"],
                        "diagnostic_gar": diag["gar"],
                        "diagnostic_far": diag["far"],
                        "diagnostic_balanced": diag["balanced"],
                        "wrong_key_genuine_accept_rate": wrong["gar"],
                        "wrong_key_impostor_accept_rate": wrong["far"],
                        "DB1_final_used_for_selection": False,
                        "diagnostic_only": True,
                    }
                    family_rows.append(row)
                    summary_rows.append(row)
                for name, target in zip(target_names, targets):
                    eligible = [r for r in family_rows if r["dev_far"] <= target and r["wrong_key_genuine_accept_rate"] == 0.0]
                    if not eligible:
                        best = min(family_rows, key=lambda r: r["dev_far"])
                        feasible = False
                    else:
                        best = max(eligible, key=lambda r: (r["dev_gar"], -r["dev_far"], r["threshold"]))
                        feasible = True
                    oracle_rows.append(
                        {
                            "variant": variant,
                            "decoder_family": decoder_family,
                            "security_bits": security_bits,
                            "rep_count": rep_count,
                            "target_dev_far_name": name,
                            "target_dev_far": target,
                            "feasible_under_target": feasible,
                            "selected_threshold_name": best["threshold_name"],
                            "selected_threshold": best["threshold"],
                            "dev_gar": best["dev_gar"],
                            "dev_far": best["dev_far"],
                            "dev_balanced": best["dev_balanced"],
                            "diagnostic_gar": best["diagnostic_gar"],
                            "diagnostic_far": best["diagnostic_far"],
                            "wrong_key_genuine_accept_rate": best["wrong_key_genuine_accept_rate"],
                            "oracle_only_not_for_deploy": decoder_family.endswith("oracle"),
                        }
                    )
    _write_csv(RESULTS / "ecc_ceiling_summary.csv", summary_rows)
    _write_csv(RESULTS / "oracle_decoder_bound.csv", oracle_rows)
    return summary_rows, oracle_rows


def _percentile_rows(variant_errors: dict[str, dict[str, dict[str, np.ndarray]]], pairs: dict[str, dict[str, np.ndarray]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for variant in VARIANTS:
        for split in ("current_inner", "db1_inner", "db1_final_diagnostic"):
            labels = pairs[split]["labels"]
            err = variant_errors[variant][split]["total_errors"]
            for label, label_name in ((1, "genuine"), (0, "impostor")):
                vals = err[labels == label]
                if vals.size == 0:
                    continue
                rows.append(
                    {
                        "variant": variant,
                        "split": split,
                        "class": label_name,
                        "count": int(vals.size),
                        "mean_bit_errors": float(vals.mean()),
                        "std_bit_errors": float(vals.std()),
                        "p05_bit_errors": float(np.percentile(vals, 5)),
                        "p25_bit_errors": float(np.percentile(vals, 25)),
                        "p50_bit_errors": float(np.percentile(vals, 50)),
                        "p75_bit_errors": float(np.percentile(vals, 75)),
                        "p95_bit_errors": float(np.percentile(vals, 95)),
                    }
                )
    _write_csv(RESULTS / "bit_error_percentiles.csv", rows)
    return rows


def _decision(summary_rows: list[dict[str, Any]], oracle_rows: list[dict[str, Any]], percentile_rows: list[dict[str, Any]]) -> dict[str, Any]:
    week9a = _read_json(WEEK9A / "results/week9a_decision.json")
    week9b = _read_json(WEEK9B / "results/week9b_decision.json")
    week9a_far = _finite_float(week9a.get("best_dev_far"))
    week9b_gar = _finite_float(week9b.get("best_dev_gar"))
    week9b_far = _finite_float(week9b.get("best_dev_far"))
    target_name = "week9a_best_far"
    bound_rows = [r for r in oracle_rows if r["target_dev_far_name"] == target_name and r["feasible_under_target"]]
    best_bound = max(bound_rows, key=lambda r: (r["dev_gar"], -r["dev_far"])) if bound_rows else {}
    block_rows = [r for r in bound_rows if r["decoder_family"] == "block_t_error"]
    total_rows = [r for r in bound_rows if r["decoder_family"] == "total_t_error_oracle"]
    best_block = max(block_rows, key=lambda r: (r["dev_gar"], -r["dev_far"])) if block_rows else {}
    best_total = max(total_rows, key=lambda r: (r["dev_gar"], -r["dev_far"])) if total_rows else {}
    best_bound_gar = _finite_float(best_bound.get("dev_gar"))
    best_total_gar = _finite_float(best_total.get("dev_gar"))
    best_block_gar = _finite_float(best_block.get("dev_gar"))
    representation_bottleneck = bool(math.isfinite(best_total_gar) and best_total_gar < 0.40)
    ecc_bottleneck = bool(math.isfinite(best_total_gar) and math.isfinite(week9b_gar) and best_total_gar - week9b_gar >= 0.15)
    if representation_bottleneck:
        recommendation = "train_or_redesign_binary_representation_for_bit_stability"
    elif ecc_bottleneck:
        recommendation = "implement_real_bch_or_ldpc_style_ecc_before_training"
    else:
        recommendation = "small_ecc_gain_only_revisit_representation_and_protocol"
    payload = {
        "phase": "week9c_ecc_ceiling_bottleneck",
        "training_run": False,
        "DB2_accessed": False,
        "DB1_final_used_for_training": False,
        "DB1_final_used_for_selection": False,
        "candidate_selection_uses_dev_only": True,
        "old_directories_modified": False,
        "deploy_ready_claim": False,
        "fresh_validation_claim": False,
        "week9a_best_dev_far": week9a_far,
        "week9b_best_dev_gar": week9b_gar,
        "week9b_best_dev_far": week9b_far,
        "best_ceiling_variant": best_bound.get("variant", ""),
        "best_ceiling_decoder_family": best_bound.get("decoder_family", ""),
        "best_ceiling_security_bits": best_bound.get("security_bits", ""),
        "best_ceiling_threshold": best_bound.get("selected_threshold", ""),
        "best_ceiling_dev_gar_at_week9a_far": best_bound.get("dev_gar", math.nan),
        "best_ceiling_dev_far_at_week9a_far": best_bound.get("dev_far", math.nan),
        "best_ceiling_diag_gar_diagnostic_only": best_bound.get("diagnostic_gar", math.nan),
        "best_ceiling_diag_far_diagnostic_only": best_bound.get("diagnostic_far", math.nan),
        "best_block_ceiling_dev_gar": best_block.get("dev_gar", math.nan),
        "best_total_oracle_dev_gar": best_total.get("dev_gar", math.nan),
        "ceiling_gain_vs_week9b": best_bound_gar - week9b_gar if math.isfinite(best_bound_gar) and math.isfinite(week9b_gar) else math.nan,
        "total_oracle_gain_vs_week9b": best_total_gar - week9b_gar if math.isfinite(best_total_gar) and math.isfinite(week9b_gar) else math.nan,
        "block_ceiling_gain_vs_week9b": best_block_gar - week9b_gar if math.isfinite(best_block_gar) and math.isfinite(week9b_gar) else math.nan,
        "representation_bottleneck": representation_bottleneck,
        "ecc_bottleneck": ecc_bottleneck,
        "candidate_ready_for_freeze": False,
        "candidate_ready_for_db2": False,
        "continue_secure_template_direction": True,
        "continue_training": bool(representation_bottleneck),
        "recommended_next_step": recommendation,
    }
    _write_json(RESULTS / "representation_bottleneck.json", payload)
    _write_json(RESULTS / "week9c_decision.json", payload)
    return payload


def _write_report(resources: dict[str, Any], oracle_rows: list[dict[str, Any]], percentile_rows: list[dict[str, Any]], decision: dict[str, Any], py_compile_passed: bool | None = None) -> None:
    target_rows = [r for r in oracle_rows if r["target_dev_far_name"] in {"week9a_best_far", "0.05"}]
    target_rows = sorted(target_rows, key=lambda r: (r["target_dev_far_name"], float(r["dev_gar"])), reverse=True)[:16]
    pct_display = [r for r in percentile_rows if r["split"] in {"current_inner", "db1_inner"} and r["class"] == "genuine"][:8]
    lines = [
        "# Week9C ECC Ceiling / Representation Bottleneck Report",
        "",
        "## Scope / Safety",
        f"- training_run: {resources.get('training_run')}",
        f"- DB2_accessed: {resources.get('DB2_accessed')}",
        f"- DB1_final_used_for_training: {resources.get('DB1_final_used_for_training')}",
        f"- DB1_final_used_for_selection: {resources.get('DB1_final_used_for_selection')}",
        f"- old_directories_modified: {resources.get('old_directories_modified')}",
        f"- external_download: {resources.get('external_download')}",
        f"- deploy_ready_claim: {resources.get('deploy_ready_claim')}",
        "",
        "## Bit Error Distribution",
        "| variant | split | class | mean_errors | p50 | p75 | p95 |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for row in pct_display:
        lines.append(
            f"| {row['variant']} | {row['split']} | {row['class']} | {_fmt(row['mean_bit_errors'])} | {_fmt(row['p50_bit_errors'])} | {_fmt(row['p75_bit_errors'])} | {_fmt(row['p95_bit_errors'])} |"
        )
    lines.extend(
        [
            "",
            "## Oracle / Ceiling Bounds",
            "| variant | decoder | sec | target_FAR | threshold | dev_GAR | dev_FAR | diag_GAR | diag_FAR | wrong_key | oracle_only |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for row in target_rows:
        lines.append(
            f"| {row['variant']} | {row['decoder_family']} | {row['security_bits']} | {_fmt(row['target_dev_far'])} | {row['selected_threshold']} | {_fmt(row['dev_gar'])} | {_fmt(row['dev_far'])} | {_fmt(row['diagnostic_gar'])} | {_fmt(row['diagnostic_far'])} | {_fmt(row['wrong_key_genuine_accept_rate'])} | {row['oracle_only_not_for_deploy']} |"
        )
    lines.extend(
        [
            "",
            "## Decision",
            f"- week9b_best_dev_GAR/FAR: {_fmt(decision.get('week9b_best_dev_gar'))} / {_fmt(decision.get('week9b_best_dev_far'))}",
            f"- best_ceiling_variant: {decision.get('best_ceiling_variant')}",
            f"- best_ceiling_decoder_family: {decision.get('best_ceiling_decoder_family')}",
            f"- best_ceiling_security_bits: {decision.get('best_ceiling_security_bits')}",
            f"- best_ceiling_dev_GAR/FAR_at_week9a_far: {_fmt(decision.get('best_ceiling_dev_gar_at_week9a_far'))} / {_fmt(decision.get('best_ceiling_dev_far_at_week9a_far'))}",
            f"- best_block_ceiling_dev_GAR: {_fmt(decision.get('best_block_ceiling_dev_gar'))}",
            f"- best_total_oracle_dev_GAR: {_fmt(decision.get('best_total_oracle_dev_gar'))}",
            f"- ceiling_gain_vs_week9b: {_fmt(decision.get('ceiling_gain_vs_week9b'))}",
            f"- representation_bottleneck: {decision.get('representation_bottleneck')}",
            f"- ecc_bottleneck: {decision.get('ecc_bottleneck')}",
            f"- candidate_ready_for_freeze: {decision.get('candidate_ready_for_freeze')}",
            f"- candidate_ready_for_db2: {decision.get('candidate_ready_for_db2')}",
            f"- recommended_next_step: {decision.get('recommended_next_step')}",
            "",
            "## Verification",
            f"- py_compile_passed: {py_compile_passed}",
        ]
    )
    path = REPORTS / "week9c_ecc_ceiling_report.md"
    _assert_write_scope(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_week9c(no_network: bool = True, no_db2: bool = True) -> dict[str, Any]:
    resources = _audit_resources(no_network=no_network, no_db2=no_db2)
    if resources.get("blocking_issue"):
        _write_json(RESULTS / "week9c_decision.json", {"blocking_issue": True, "resources": resources})
        return {"status": "blocked", "blocking_issue": True}
    bits, pairs, _ = _build_bits_and_pairs()
    variant_errors: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    for variant in VARIANTS:
        variant_errors[variant] = {}
        for split in ("current_inner", "db1_inner", "db1_final_diagnostic"):
            transformed = _keyed_transform(bits[variant][split], KEY_SEED)
            variant_errors[variant][split] = _errors_for_pairs(transformed, transformed, pairs[split])
        correct_db1 = _keyed_transform(bits[variant]["db1_inner"], KEY_SEED)
        wrong_db1 = _keyed_transform(bits[variant]["db1_inner"], WRONG_KEY_SEED)
        variant_errors[variant]["wrong_key_db1"] = _errors_for_pairs(correct_db1, wrong_db1, pairs["db1_inner"])
    _write_error_distribution(variant_errors, pairs)
    percentile_rows = _percentile_rows(variant_errors, pairs)
    week9a_far = _finite_float(_read_json(WEEK9A / "results/week9a_decision.json").get("best_dev_far"))
    summary_rows, oracle_rows = _evaluate_ceiling(variant_errors, pairs, week9a_far)
    decision = _decision(summary_rows, oracle_rows, percentile_rows)
    _write_report(resources, oracle_rows, percentile_rows, decision, py_compile_passed=None)
    return {
        "status": "completed",
        "training_run": False,
        "DB2_accessed": False,
        "best_ceiling_variant": decision.get("best_ceiling_variant"),
        "best_ceiling_decoder_family": decision.get("best_ceiling_decoder_family"),
        "best_ceiling_dev_gar_at_week9a_far": decision.get("best_ceiling_dev_gar_at_week9a_far"),
        "representation_bottleneck": decision.get("representation_bottleneck"),
        "ecc_bottleneck": decision.get("ecc_bottleneck"),
        "report": _rel(REPORTS / "week9c_ecc_ceiling_report.md"),
    }

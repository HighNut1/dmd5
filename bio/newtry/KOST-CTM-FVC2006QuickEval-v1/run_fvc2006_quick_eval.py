#!/usr/bin/env python3
"""Quick FVC2006 diagnostic for frozen baseline vs KOST-style adapters.

This is intentionally a diagnostic runner, not a fresh-validation claim:
FVC2006 is present in DataHub as external supervised data, so results here
should be treated as cross-dataset smoke evidence unless the upstream training
history is separately audited.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parent
BIO_ROOT = ROOT.parents[1]
WEEK2_ROOT = BIO_ROOT / "newtry/KOST-CTM-Week2FreshValidation-v1"
sys.path.insert(0, str(WEEK2_ROOT))

from src.g2_arbitrary_exporter import export_rows as export_g2_rows  # noqa: E402
from src.h1_arbitrary_exporter import export_rows as export_h1_rows  # noqa: E402


DATAHUB_MASTER = BIO_ROOT / "DataHub/v1/manifests/datahub_master_manifest.csv"
SPLIT_SEED = 20260522
TARGET_FAR = 0.010
METHODS = [
    "H1_hard768_baseline",
    "G2_score_baseline",
    "KOST_v1_q8_adapter",
    "KOST_KG_zNorm_T11_adapter",
]


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def rel(path: Path | str) -> str:
    p = Path(path)
    try:
        return p.resolve().relative_to(BIO_ROOT.resolve()).as_posix()
    except ValueError:
        return p.as_posix()


def sha256_file(path: Path) -> str | None:
    if not path.exists() or not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def ensure_dirs() -> None:
    for name in ("results", "embeddings", "pair_tables", "reports", "cache"):
        (ROOT / name).mkdir(parents=True, exist_ok=True)


def _read_datahub_fvc2006() -> list[dict[str, str]]:
    with DATAHUB_MASTER.open("r", encoding="utf-8", newline="") as handle:
        return [row for row in csv.DictReader(handle) if row.get("dataset_name") == "FVC2006"]


def _finger_sort_key(finger: str) -> tuple[str, int | str]:
    tail = finger.rsplit("::", 1)[-1]
    return (finger.rsplit("::", 1)[0], int(tail) if tail.isdigit() else tail)


def build_dedup_manifest() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    raw_rows = _read_datahub_fvc2006()
    grouped: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in raw_rows:
        grouped[(row["global_finger_id"], row["impression_id"])].append(row)

    chosen = []
    duplicates = Counter()
    for key, rows in grouped.items():
        duplicates[len(rows)] += 1
        rows = sorted(rows, key=lambda r: (0 if "/image/" in r["original_image_path"] else 1, r["original_image_path"]))
        chosen.append(rows[0])

    chosen.sort(key=lambda r: (_finger_sort_key(r["global_finger_id"]), int(r["impression_id"])))
    out_rows: list[dict[str, Any]] = []
    for index, row in enumerate(chosen):
        out_rows.append(
            {
                "index": index,
                "dataset_name": row["dataset_name"],
                "db_name": row.get("db_name", ""),
                "path": rel(row["original_image_path"]),
                "original_image_path": row["original_image_path"],
                "standard_image_path": row["standard_image_path"],
                "prior_npz_path": row["prior_npz_path"],
                "finger_id": row["global_finger_id"],
                "local_finger_id": row["local_finger_id"],
                "impression_id": row["impression_id"],
                "global_label_int": row.get("global_label_int", ""),
                "recommended_use": row.get("recommended_use", ""),
                "split_recommendation": row.get("split_recommendation", ""),
            }
        )

    missing_standard = [row["standard_image_path"] for row in out_rows if not Path(row["standard_image_path"]).exists()]
    missing_prior = [row["prior_npz_path"] for row in out_rows if not Path(row["prior_npz_path"]).exists()]
    per_finger = Counter(row["finger_id"] for row in out_rows)
    source_dirs = Counter("image" if "/image/" in row["original_image_path"] else "feature" for row in out_rows)
    report = {
        "dataset": "FVC2006",
        "source_manifest": rel(DATAHUB_MASTER),
        "raw_datahub_rows": len(raw_rows),
        "dedup_policy": "one row per (global_finger_id, impression_id), prefer original /image/ BMP, else /feature/ BMP",
        "dedup_rows": len(out_rows),
        "duplicate_group_size_distribution": dict(sorted(duplicates.items())),
        "source_dir_distribution_after_dedup": dict(sorted(source_dirs.items())),
        "finger_count": len(per_finger),
        "impressions_per_finger_distribution": dict(sorted(Counter(per_finger.values()).items())),
        "missing_standard_image_count": len(missing_standard),
        "missing_prior_npz_count": len(missing_prior),
        "missing_standard_examples": missing_standard[:5],
        "missing_prior_examples": missing_prior[:5],
        "diagnostic_caveat": "FVC2006 is DataHub external supervised data; this run is not a fresh unused-dataset claim unless upstream training history is audited.",
    }
    fields = [
        "index",
        "dataset_name",
        "db_name",
        "path",
        "original_image_path",
        "standard_image_path",
        "prior_npz_path",
        "finger_id",
        "local_finger_id",
        "impression_id",
        "global_label_int",
        "recommended_use",
        "split_recommendation",
    ]
    write_csv(ROOT / "cache/fvc2006_dedup_manifest.csv", out_rows, fields)
    write_json(ROOT / "results/fvc2006_dataset_audit.json", report)
    return out_rows, report


def build_split(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    fingers = sorted({str(row["finger_id"]) for row in rows}, key=_finger_sort_key)
    rng = random.Random(SPLIT_SEED)
    shuffled = fingers[:]
    rng.shuffle(shuffled)
    n_cal = max(1, round(len(shuffled) * 0.30))
    n_val = max(1, round(len(shuffled) * 0.30))
    calibration = set(shuffled[:n_cal])
    validation = set(shuffled[n_cal : n_cal + n_val])
    final = set(shuffled[n_cal + n_val :])

    split_rows = []
    split_counts = Counter()
    for row in rows:
        out = dict(row)
        if out["finger_id"] in calibration:
            split = "calibration"
        elif out["finger_id"] in validation:
            split = "validation"
        else:
            split = "final"
        out["split"] = split
        split_counts[split] += 1
        split_rows.append(out)

    split_text = "\n".join(f"{r['path']},{r['finger_id']},{r['impression_id']},{r['split']}" for r in split_rows)
    split_hash = hashlib.sha256(split_text.encode("utf-8")).hexdigest()
    fields = [
        "index",
        "path",
        "finger_id",
        "local_finger_id",
        "impression_id",
        "split",
        "standard_image_path",
        "prior_npz_path",
    ]
    write_csv(ROOT / "results/fvc2006_split_manifest.csv", split_rows, fields)
    payload = {
        "split_id": "fvc2006_dedup_seed20260522_30_30_40",
        "split_seed": SPLIT_SEED,
        "split_policy": "finger-disjoint calibration/validation/final",
        "calibration_fingers": len(calibration),
        "validation_fingers": len(validation),
        "final_fingers": len(final),
        "num_images_calibration": split_counts["calibration"],
        "num_images_validation": split_counts["validation"],
        "num_images_final": split_counts["final"],
        "split_hash": split_hash,
        "final_split_used_for_threshold": False,
    }
    write_json(ROOT / "results/fvc2006_split_manifest.json", payload)
    return split_rows, payload


def _pairs_for(rows: list[dict[str, Any]], split_name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    split_rows = [row for row in rows if row["split"] == split_name]
    left: list[int] = []
    right: list[int] = []
    labels: list[int] = []
    for i, lhs in enumerate(split_rows):
        for rhs in split_rows[i + 1 :]:
            if lhs["finger_id"] == rhs["finger_id"] and lhs["impression_id"] == rhs["impression_id"]:
                continue
            left.append(int(lhs["index"]))
            right.append(int(rhs["index"]))
            labels.append(1 if lhs["finger_id"] == rhs["finger_id"] else 0)
    return np.asarray(left, dtype=np.int32), np.asarray(right, dtype=np.int32), np.asarray(labels, dtype=np.int8)


def build_pair_tables(rows: list[dict[str, Any]]) -> dict[str, Any]:
    report = {}
    for split_name in ("calibration", "validation", "final"):
        left, right, labels = _pairs_for(rows, split_name)
        npz_path = ROOT / f"pair_tables/fvc2006_pairs_{split_name}.npz"
        np.savez_compressed(npz_path, left=left, right=right, labels=labels)
        report[split_name] = {
            "path": rel(npz_path),
            "sha256": sha256_file(npz_path),
            "num_pairs": int(labels.size),
            "num_genuine": int(np.sum(labels == 1)),
            "num_impostor": int(np.sum(labels == 0)),
        }
    payload = {
        "pair_tables": report,
        "pair_policy": "all unordered pairs within each finger-disjoint split",
        "final_test_used_for_threshold": False,
    }
    write_json(ROOT / "results/fvc2006_pair_table_report.json", payload)
    return payload


def load_pairs(split_name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with np.load(ROOT / f"pair_tables/fvc2006_pairs_{split_name}.npz", allow_pickle=False) as data:
        return data["left"], data["right"], data["labels"]


def load_embedding(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        z = data["prebinary_z"] if "prebinary_z" in data.files else data["embeddings"]
        hard = data["hard_binary"] if "hard_binary" in data.files else (z >= 0).astype(np.int8)
        return {"z": z.astype(np.float32), "hard": hard.astype(np.int8)}


def normalize_features(features: np.ndarray) -> np.ndarray:
    features = features.astype(np.float32, copy=False)
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    return features / np.maximum(norms, 1e-12)


def score_pairs(features: np.ndarray, left: np.ndarray, right: np.ndarray, chunk_size: int = 100_000) -> np.ndarray:
    normed = normalize_features(features)
    scores = np.empty(left.shape[0], dtype=np.float32)
    for start in range(0, left.shape[0], chunk_size):
        end = min(start + chunk_size, left.shape[0])
        scores[start:end] = np.sum(normed[left[start:end]] * normed[right[start:end]], axis=1)
    return scores


def eer(scores: np.ndarray, labels: np.ndarray) -> tuple[float | None, float | None]:
    if scores.size == 0 or not np.any(labels == 1) or not np.any(labels == 0):
        return None, None
    order = np.argsort(-scores, kind="mergesort")
    sorted_scores = scores[order]
    sorted_labels = labels[order]
    pos = float(np.sum(sorted_labels == 1))
    neg = float(np.sum(sorted_labels == 0))
    tp = np.cumsum(sorted_labels == 1)
    fp = np.cumsum(sorted_labels == 0)
    change = np.r_[np.nonzero(sorted_scores[:-1] != sorted_scores[1:])[0], scores.size - 1]
    far = fp[change] / max(neg, 1.0)
    frr = 1.0 - (tp[change] / max(pos, 1.0))
    best = int(np.argmin(np.abs(far - frr)))
    return float((far[best] + frr[best]) / 2.0), float(sorted_scores[change[best]])


def far_frr_at(scores: np.ndarray, labels: np.ndarray, threshold: float) -> tuple[float | None, float | None, float | None]:
    if scores.size == 0 or not np.any(labels == 1) or not np.any(labels == 0):
        return None, None, None
    far = float(np.mean(scores[labels == 0] >= threshold))
    frr = float(np.mean(scores[labels == 1] < threshold))
    return far, frr, (far + frr) / 2.0


def t11_threshold(dev_scores: np.ndarray, dev_labels: np.ndarray) -> dict[str, Any]:
    impostor = dev_scores[dev_labels == 0]
    genuine = dev_scores[dev_labels == 1]
    threshold = float(np.quantile(impostor, 1.0 - TARGET_FAR, method="higher"))
    return {
        "fresh_T11_threshold": threshold,
        "target_far": TARGET_FAR,
        "fresh_dev_FAR": float(np.mean(impostor >= threshold)),
        "fresh_dev_FRR": float(np.mean(genuine < threshold)) if genuine.size else None,
        "threshold_protocol": "T11_znorm_imp_far_0p010",
        "final_test_used_for_threshold": False,
    }


def g2_features(z: np.ndarray, m: int = 768) -> np.ndarray:
    selected = z[:, :m]
    soft = np.tanh(10.0 * selected)
    active = (np.abs(selected) >= 0.02).astype(np.float32)
    ternary = np.sign(selected) * active
    return 0.05 * soft + 0.95 * ternary


def kost_q8(features: np.ndarray) -> np.ndarray:
    transformed = features.copy()
    signs = np.where((np.arange(transformed.shape[1]) % 2) == 0, 1.0, -1.0).astype(np.float32)
    transformed *= signs
    return np.round(np.clip(transformed, -1, 1) * 127.0) / 127.0


def kost_key_gated(features: np.ndarray) -> np.ndarray:
    rng = np.random.default_rng(SPLIT_SEED)
    perm = rng.permutation(features.shape[1])
    signs = rng.choice(np.asarray([-1.0, 1.0], dtype=np.float32), size=features.shape[1])
    return features[:, perm] * signs


def apply_znorm(features: np.ndarray, rows: list[dict[str, Any]]) -> tuple[np.ndarray, dict[str, Any]]:
    cohort_indices = np.asarray([int(row["index"]) for row in rows if row["split"] in {"calibration", "validation"}], dtype=np.int32)
    cohort = features[cohort_indices]
    mean = cohort.mean(axis=0)
    std = cohort.std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    return (features - mean) / std, {
        "cohort_source": "calibration+validation only",
        "cohort_size": int(cohort.shape[0]),
        "mean_shape": list(mean.shape),
        "std_shape": list(std.shape),
        "final_test_used_for_znorm": False,
    }


def evaluate_method(method: str, features: np.ndarray, threshold_mode: str) -> dict[str, Any]:
    c_left, c_right, c_labels = load_pairs("calibration")
    v_left, v_right, v_labels = load_pairs("validation")
    f_left, f_right, f_labels = load_pairs("final")
    cal_scores = score_pairs(features, c_left, c_right)
    val_scores = score_pairs(features, v_left, v_right)
    final_scores = score_pairs(features, f_left, f_right)
    dev_scores = np.concatenate([cal_scores, val_scores])
    dev_labels = np.concatenate([c_labels, v_labels])
    final_eer, final_eer_threshold = eer(final_scores, f_labels)
    dev_eer, dev_eer_threshold = eer(dev_scores, dev_labels)
    if threshold_mode == "t11":
        threshold = t11_threshold(dev_scores, dev_labels)
        threshold_value = float(threshold["fresh_T11_threshold"])
    else:
        threshold = {
            "threshold_protocol": "dev_EER_threshold",
            "dev_EER": dev_eer,
            "dev_EER_threshold": dev_eer_threshold,
            "final_test_used_for_threshold": False,
        }
        threshold_value = float(dev_eer_threshold if dev_eer_threshold is not None else 0.0)
    far, frr, balanced = far_frr_at(final_scores, f_labels, threshold_value)
    payload = {
        "method": method,
        "fresh_reference_EER": final_eer,
        "dev_EER": dev_eer,
        "threshold": threshold_value,
        "threshold_mode": threshold_mode,
        "FAR_at_threshold": far,
        "FRR_at_threshold": frr,
        "balanced": balanced,
        "num_final_pairs": int(f_labels.size),
        "num_final_genuine": int(np.sum(f_labels == 1)),
        "num_final_impostor": int(np.sum(f_labels == 0)),
        "threshold_detail": threshold,
    }
    write_json(ROOT / "results" / method / "fvc2006_eval.json", payload)
    return payload


def export_embeddings(rows: list[dict[str, Any]], args: argparse.Namespace) -> dict[str, Any]:
    g2_path = ROOT / "embeddings/fvc2006_g2_embeddings.npz"
    h1_path = ROOT / "embeddings/fvc2006_h1_embeddings.npz"
    reports: dict[str, Any] = {}

    if g2_path.exists() and not args.force_rebuild:
        reports["g2"] = {
            "status": "reused_existing",
            "npz_path": rel(g2_path),
            "npz_sha256": sha256_file(g2_path),
            "image_count": len(rows),
        }
    else:
        reports["g2"] = export_g2_rows(
            rows,
            g2_path,
            ROOT / "results/G2_export_report.json",
            allow_cpu=args.allow_cpu,
            batch_size=args.g2_batch_size,
            export_name="fvc2006_quick_dedup",
        )

    if args.skip_h1:
        reports["h1"] = {"status": "skipped", "reason": "--skip-h1 requested"}
    elif h1_path.exists() and not args.force_rebuild:
        reports["h1"] = {
            "status": "reused_existing",
            "npz_path": rel(h1_path),
            "npz_sha256": sha256_file(h1_path),
            "image_count": len(rows),
        }
    else:
        try:
            reports["h1"] = export_h1_rows(
                rows,
                h1_path,
                ROOT / "results/H1_export_report.json",
                allow_cpu=args.allow_cpu,
                batch_size=args.h1_batch_size,
                export_name="fvc2006_quick_dedup",
            )
        except Exception as exc:
            reports["h1"] = {"status": "failed", "reason": str(exc), "npz_path": rel(h1_path)}
            write_json(ROOT / "results/H1_export_report.json", reports["h1"])

    payload = {
        "status": "completed" if reports["g2"].get("status") in {"completed", "reused_existing"} else "failed",
        "generated_at": now_iso(),
        "reports": reports,
        "training_run": False,
        "diagnostic_caveat": "FVC2006 may have been used by DataHub-trained models; do not call this fresh validation without upstream audit.",
    }
    write_json(ROOT / "results/fvc2006_embedding_export_summary.json", payload)
    return payload


def summarize(evals: list[dict[str, Any]], dataset: dict[str, Any], split: dict[str, Any], pairs: dict[str, Any], export: dict[str, Any]) -> dict[str, Any]:
    rows = []
    for item in evals:
        rows.append(
            {
                "method": item.get("method"),
                "EER": item.get("fresh_reference_EER"),
                "dev_EER": item.get("dev_EER"),
                "threshold_mode": item.get("threshold_mode"),
                "FAR_at_threshold": item.get("FAR_at_threshold"),
                "FRR_at_threshold": item.get("FRR_at_threshold"),
                "balanced": item.get("balanced"),
            }
        )
    write_csv(
        ROOT / "results/fvc2006_eval_summary.csv",
        rows,
        ["method", "EER", "dev_EER", "threshold_mode", "FAR_at_threshold", "FRR_at_threshold", "balanced"],
    )
    by_method = {row["method"]: row for row in rows}
    baseline = by_method.get("G2_score_baseline", {}).get("EER")
    kost = by_method.get("KOST_KG_zNorm_T11_adapter", {}).get("EER")
    delta = None if baseline is None or kost is None else float(kost) - float(baseline)
    rel_reduction = None if baseline in (None, 0) or kost is None else (float(baseline) - float(kost)) / float(baseline)
    payload = {
        "status": "completed",
        "generated_at": now_iso(),
        "dataset": dataset,
        "split": split,
        "pairs": pairs,
        "embedding_export": export,
        "summary_rows": rows,
        "primary_comparison": {
            "baseline": "G2_score_baseline",
            "kost": "KOST_KG_zNorm_T11_adapter",
            "baseline_EER": baseline,
            "kost_EER": kost,
            "absolute_delta_EER": delta,
            "relative_reduction": rel_reduction,
            "interpretation": "negative absolute_delta_EER means KOST adapter has lower EER than the G2 score baseline",
        },
        "publication_caveat": "This is quick diagnostic evidence only because FVC2006 is part of the DataHub external supervised pool.",
    }
    write_json(ROOT / "results/fvc2006_quick_eval_summary.json", payload)

    table_lines = [
        "| method | EER | FAR@threshold | FRR@threshold | balanced |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        table_lines.append(
            f"| {row['method']} | {row['EER']} | {row['FAR_at_threshold']} | {row['FRR_at_threshold']} | {row['balanced']} |"
        )
    report = f"""# FVC2006 Quick Diagnostic

- generated_at: {payload["generated_at"]}
- dedup rows: {dataset.get("dedup_rows")}
- fingers: {dataset.get("finger_count")}
- split: calibration {split.get("num_images_calibration")}, validation {split.get("num_images_validation")}, final {split.get("num_images_final")}
- G2 baseline EER: {baseline}
- KOST zNorm/T11 adapter EER: {kost}
- absolute delta EER: {delta}
- relative reduction: {rel_reduction}

{chr(10).join(table_lines)}

## Caveat

FVC2006 is listed in DataHub as external supervised data. Treat this as a quick cross-dataset diagnostic, not as a clean fresh-dataset paper result unless upstream training and tuning history prove FVC2006 was unused.
"""
    (ROOT / "reports").mkdir(parents=True, exist_ok=True)
    (ROOT / "reports/fvc2006_quick_diagnostic_report.md").write_text(report.rstrip() + "\n", encoding="utf-8")
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run quick FVC2006 baseline/KOST diagnostic")
    parser.add_argument("--allow-cpu", action="store_true")
    parser.add_argument("--force-rebuild", action="store_true")
    parser.add_argument("--skip-h1", action="store_true")
    parser.add_argument("--g2-batch-size", type=int, default=64)
    parser.add_argument("--h1-batch-size", type=int, default=96)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    ensure_dirs()
    rows, dataset = build_dedup_manifest()
    if dataset["missing_standard_image_count"] or dataset["missing_prior_npz_count"]:
        raise RuntimeError("FVC2006 DataHub mapping is incomplete; see fvc2006_dataset_audit.json")
    split_rows, split = build_split(rows)
    pairs = build_pair_tables(split_rows)
    export = export_embeddings(split_rows, args)
    if export["reports"]["g2"].get("status") not in {"completed", "reused_existing"}:
        raise RuntimeError("G2 export failed; cannot run KOST diagnostic")

    evals: list[dict[str, Any]] = []
    h1_path = ROOT / "embeddings/fvc2006_h1_embeddings.npz"
    if h1_path.exists() and export["reports"].get("h1", {}).get("status") in {"completed", "reused_existing"}:
        h1 = load_embedding(h1_path)
        evals.append(evaluate_method("H1_hard768_baseline", h1["hard"][:, :768].astype(np.float32), "dev_eer"))
    else:
        skipped = {
            "method": "H1_hard768_baseline",
            "fresh_reference_EER": None,
            "dev_EER": None,
            "threshold_mode": "skipped",
            "FAR_at_threshold": None,
            "FRR_at_threshold": None,
            "balanced": None,
            "reason": export["reports"].get("h1", {}).get("reason", "H1 embedding unavailable"),
        }
        write_json(ROOT / "results/H1_hard768_baseline/fvc2006_eval.json", skipped)
        evals.append(skipped)

    g2 = load_embedding(ROOT / "embeddings/fvc2006_g2_embeddings.npz")
    base = g2_features(g2["z"])
    evals.append(evaluate_method("G2_score_baseline", base, "dev_eer"))
    evals.append(evaluate_method("KOST_v1_q8_adapter", kost_q8(base), "dev_eer"))
    kg_features, znorm = apply_znorm(kost_key_gated(base), split_rows)
    write_json(ROOT / "results/KOST_KG_zNorm_T11_adapter/fvc2006_znorm_manifest.json", znorm)
    evals.append(evaluate_method("KOST_KG_zNorm_T11_adapter", kg_features, "t11"))

    summary = summarize(evals, dataset, split, pairs, export)
    print(json.dumps(summary["primary_comparison"], indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

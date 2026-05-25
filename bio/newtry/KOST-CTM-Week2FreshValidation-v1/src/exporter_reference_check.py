"""Reference alignment check for Week2B arbitrary exporters."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from . import ROOT, markdown_table, rel_path, write_json, write_text
from . import h1_arbitrary_exporter, g2_arbitrary_exporter
from .model_resource_resolver import H1_REF_TEST, G2_REF_TEST


MAX_SUBSET = 32
MAE_TOL = 1e-6
COS_TOL = 0.999999


def _cosine_mean(a: np.ndarray, b: np.ndarray) -> float | None:
    if a.shape != b.shape or a.size == 0:
        return None
    denom = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    denom = np.maximum(denom, 1e-12)
    return float(np.mean(np.sum(a * b, axis=1) / denom))


def _pearson(a: np.ndarray, b: np.ndarray) -> float | None:
    if a.shape != b.shape or a.size == 0:
        return None
    av = a.reshape(-1).astype(np.float64)
    bv = b.reshape(-1).astype(np.float64)
    if float(np.std(av)) == 0.0 or float(np.std(bv)) == 0.0:
        return None
    return float(np.corrcoef(av, bv)[0, 1])


def _subset_indices(paths: np.ndarray) -> np.ndarray:
    return np.asarray(sorted(range(len(paths)), key=lambda i: str(paths[i]))[:MAX_SUBSET], dtype=np.int64)


def _metrics(reference: np.ndarray, exported: np.ndarray, path_order_match: bool) -> dict[str, Any]:
    shape_match = tuple(reference.shape) == tuple(exported.shape)
    if shape_match and reference.size:
        diff = exported.astype(np.float64) - reference.astype(np.float64)
        mae = float(np.mean(np.abs(diff)))
        max_abs = float(np.max(np.abs(diff)))
        cosine = _cosine_mean(exported.astype(np.float64), reference.astype(np.float64))
        pearson = _pearson(exported, reference)
    else:
        mae = None
        max_abs = None
        cosine = None
        pearson = None
    return {
        "shape_match": shape_match,
        "path_order_match": path_order_match,
        "MAE": mae,
        "max_abs_diff": max_abs,
        "cosine_mean": cosine,
        "pearson_correlation": pearson,
        "pass": bool(shape_match and path_order_match and mae is not None and mae <= MAE_TOL and cosine is not None and cosine >= COS_TOL),
    }


def _h1_rows(data: np.lib.npyio.NpzFile, indices: np.ndarray) -> list[dict[str, Any]]:
    paths = np.asarray(data["image_paths"]).astype(str)
    users = np.asarray(data["user_ids"]).astype(str) if "user_ids" in data.files else np.asarray([""] * len(paths))
    impressions = np.asarray(data["impression_ids"]).astype(str) if "impression_ids" in data.files else np.asarray(["1"] * len(paths))
    return [
        {
            "path": str(paths[i]),
            "standard_image_path": str(paths[i]),
            "finger_id": str(users[i]),
            "impression_id": str(impressions[i]),
            "split": "reference_check",
        }
        for i in indices
    ]


def _g2_rows(data: np.lib.npyio.NpzFile, indices: np.ndarray) -> tuple[list[dict[str, Any]], bool]:
    paths = np.asarray(data["image_paths"]).astype(str)
    users = np.asarray(data["user_ids"]).astype(str) if "user_ids" in data.files else np.asarray([""] * len(paths))
    impressions = np.asarray(data["impression_ids"]).astype(str) if "impression_ids" in data.files else np.asarray(["1"] * len(paths))
    rows = []
    complete = "metadata_json" in data.files
    for i in indices:
        meta = {}
        if "metadata_json" in data.files:
            try:
                meta = json.loads(str(data["metadata_json"][i]))
            except Exception:
                meta = {}
        standard = meta.get("standard_image_path", str(paths[i]))
        prior = meta.get("prior_npz_path", "")
        if not standard or not prior:
            complete = False
        rows.append(
            {
                "path": str(paths[i]),
                "standard_image_path": standard,
                "prior_npz_path": prior,
                "finger_id": str(users[i]),
                "impression_id": str(impressions[i]),
                "split": "reference_check",
            }
        )
    return rows, complete


def _run_h1(allow_cpu: bool) -> dict[str, Any]:
    if not H1_REF_TEST.exists():
        return {"reference_subset_available": False, "h1_reference_alignment_pass": False, "reason": "missing H1 reference NPZ"}
    with np.load(H1_REF_TEST, allow_pickle=False) as data:
        if "prebinary_z" not in data.files or "image_paths" not in data.files:
            return {"reference_subset_available": False, "h1_reference_alignment_pass": False, "reason": "H1 reference lacks prebinary_z/image_paths"}
        paths = np.asarray(data["image_paths"]).astype(str)
        indices = _subset_indices(paths)
        rows = _h1_rows(data, indices)
        out = ROOT / "cache/reference_check/h1_subset_embeddings.npz"
        h1_arbitrary_exporter.export_rows(rows, out, None, allow_cpu=allow_cpu, batch_size=32, export_name="reference_check")
        with np.load(out, allow_pickle=False) as exported:
            result = _metrics(data["prebinary_z"][indices].astype(np.float32), exported["prebinary_z"].astype(np.float32), list(paths[indices].astype(str)) == list(exported["image_paths"].astype(str)))
    result.update(
        {
            "reference_subset_available": True,
            "subset_size": int(len(indices)),
            "reference_npz": rel_path(H1_REF_TEST),
            "exported_subset_npz": rel_path(out),
            "h1_reference_alignment_pass": result["pass"],
        }
    )
    return result


def _run_g2(allow_cpu: bool) -> dict[str, Any]:
    if not G2_REF_TEST.exists():
        return {"reference_subset_available": False, "g2_reference_alignment_pass": False, "reference_alignment_unavailable": True, "reason": "missing G2 reference NPZ"}
    with np.load(G2_REF_TEST, allow_pickle=False) as data:
        if "prebinary_z" not in data.files or "image_paths" not in data.files:
            return {"reference_subset_available": False, "g2_reference_alignment_pass": False, "reference_alignment_unavailable": True, "reason": "G2 reference lacks prebinary_z/image_paths"}
        paths = np.asarray(data["image_paths"]).astype(str)
        indices = _subset_indices(paths)
        rows, complete = _g2_rows(data, indices)
        if not complete:
            return {
                "reference_subset_available": False,
                "g2_reference_alignment_pass": False,
                "reference_alignment_unavailable": True,
                "reason": "G2 reference subset lacks prior_npz_path metadata",
            }
        out = ROOT / "cache/reference_check/g2_subset_embeddings.npz"
        g2_arbitrary_exporter.export_rows(rows, out, None, allow_cpu=allow_cpu, batch_size=16, export_name="reference_check")
        with np.load(out, allow_pickle=False) as exported:
            result = _metrics(data["prebinary_z"][indices].astype(np.float32), exported["prebinary_z"].astype(np.float32), list(paths[indices].astype(str)) == list(exported["image_paths"].astype(str)))
    result.update(
        {
            "reference_subset_available": True,
            "reference_alignment_unavailable": False,
            "subset_size": int(len(indices)),
            "reference_npz": rel_path(G2_REF_TEST),
            "exported_subset_npz": rel_path(out),
            "g2_reference_alignment_pass": result["pass"],
        }
    )
    return result


def run(resource_audit: dict[str, Any], dataset_report: dict[str, Any] | None = None, *, allow_cpu: bool = True, allow_lower_confidence_export: bool = False) -> dict[str, Any]:
    dataset_report = dataset_report or {}
    h1 = _run_h1(allow_cpu=allow_cpu)
    try:
        g2 = _run_g2(allow_cpu=allow_cpu)
    except Exception as exc:
        g2 = {
            "reference_subset_available": False,
            "reference_alignment_unavailable": True,
            "g2_reference_alignment_pass": False,
            "reason": f"G2 reference export failed: {exc}",
        }
    full_allowed = bool(
        g2.get("g2_reference_alignment_pass")
        and dataset_report.get("frozen_image_dataset_pass")
        and not resource_audit.get("blocking_issues")
    )
    if allow_lower_confidence_export and not g2.get("g2_reference_alignment_pass"):
        full_allowed = False
    payload = {
        "h1": h1,
        "g2": g2,
        "g2_reference_subset_available": bool(g2.get("reference_subset_available")),
        "g2_shape_match": bool(g2.get("shape_match")),
        "g2_path_order_match": bool(g2.get("path_order_match")),
        "g2_MAE": g2.get("MAE"),
        "g2_max_abs_diff": g2.get("max_abs_diff"),
        "g2_cosine_mean": g2.get("cosine_mean"),
        "g2_reference_alignment_pass": bool(g2.get("g2_reference_alignment_pass")),
        "h1_reference_alignment_pass": bool(h1.get("h1_reference_alignment_pass")),
        "full_validation_allowed": full_allowed,
        "allow_lower_confidence_export": bool(allow_lower_confidence_export),
        "no_h1_substitution_for_g2": True,
        "training_run": False,
        "fresh_embedding_export_run": False,
    }
    write_json(ROOT / "results/exporter_reference_check.json", payload)
    if not full_allowed:
        reason = "fresh embedding export not run because G2 reference alignment did not pass under the default high-confidence gate"
        write_json(
            ROOT / "results/H1_export_report.json",
            {
                "status": "not_run",
                "reason": reason,
                "fresh_embedding_export": False,
                "training_run": False,
                "old_embeddings_overwritten": False,
            },
        )
        write_json(
            ROOT / "results/G2_export_report.json",
            {
                "status": "not_run",
                "reason": reason,
                "fresh_embedding_export": False,
                "training_run": False,
                "old_embeddings_overwritten": False,
                "no_h1_substitution_for_g2": True,
            },
        )
        write_json(
            ROOT / "results/fresh_embedding_export_summary.json",
            {
                "status": "not_run",
                "reason": reason,
                "manual_gate_pass": None,
                "split_hash_match": dataset_report.get("split_hash_match"),
                "h1_export_ok": False,
                "g2_export_ok": False,
                "g2_reference_alignment_pass": bool(g2.get("g2_reference_alignment_pass")),
                "h1_npz_path": "not run",
                "g2_npz_path": "not run",
                "no_h1_substitution_for_g2": True,
                "training_run": False,
            },
        )
    rows = [
        ["G2 subset available", payload["g2_reference_subset_available"]],
        ["G2 shape match", payload["g2_shape_match"]],
        ["G2 path order match", payload["g2_path_order_match"]],
        ["G2 MAE", payload["g2_MAE"]],
        ["G2 max abs diff", payload["g2_max_abs_diff"]],
        ["G2 cosine mean", payload["g2_cosine_mean"]],
        ["G2 alignment pass", payload["g2_reference_alignment_pass"]],
        ["H1 alignment pass", payload["h1_reference_alignment_pass"]],
        ["Full validation allowed", payload["full_validation_allowed"]],
    ]
    write_text(
        ROOT / "reports/exporter_reference_check.md",
        "# Exporter Reference Alignment Check\n\n"
        + markdown_table(["check", "value"], rows)
        + "\n\nNo fresh final split was used for tuning. No H1 substitution for G2 was allowed.",
    )
    return payload

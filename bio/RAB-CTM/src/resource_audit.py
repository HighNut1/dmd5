from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from .pair_protocol import load_embedding_set
from .reporting import BIO_ROOT, RAB_ROOT, read_csv, read_json, write_json


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str | None:
    if not path.exists() or not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def path_status(path: Path) -> dict[str, Any]:
    return {
        "path": str(path),
        "found": path.exists(),
        "type": "dir" if path.is_dir() else "file" if path.is_file() else "missing",
        "sha256": sha256_file(path) if path.is_file() and path.stat().st_size < 1024 * 1024 * 256 else None,
    }


def count_images(path: Path) -> dict[str, Any]:
    patterns = ["*.bmp", "*.png", "*.jpg", "*.jpeg", "*.tif", "*.tiff"]
    files: list[Path] = []
    for pattern in patterns:
        files.extend(path.glob(pattern))
    user_counts: dict[str, int] = {}
    for file in files:
        user = file.name.split("_")[0]
        user_counts[user] = user_counts.get(user, 0) + 1
    return {
        "path": str(path),
        "found": path.exists(),
        "image_count": int(len(files)),
        "user_or_finger_count": int(len(user_counts)),
        "samples_per_user_min": int(min(user_counts.values())) if user_counts else 0,
        "samples_per_user_max": int(max(user_counts.values())) if user_counts else 0,
        "samples_per_user_mean": float(np.mean(list(user_counts.values()))) if user_counts else 0.0,
    }


def find_files(root: Path, names: list[str], max_results: int = 100) -> list[str]:
    found: list[str] = []
    for name in names:
        found.extend(str(path) for path in root.rglob(name))
    return sorted(set(found))[:max_results]


def load_selected_bits() -> dict[str, Any]:
    final_dir = BIO_ROOT / "CTM-chaotic" / "Final-D4-Freeze"
    explicit_candidates = [
        final_dir / "selected_bits.json",
        final_dir / "final_d4_selected_bits.json",
        BIO_ROOT / "Quality-Aware-MultiMask-CTM" / "v1" / "masks" / "B0_FinalD4_single.json",
    ]
    for candidate in explicit_candidates:
        if candidate.exists():
            try:
                payload = json.loads(candidate.read_text(encoding="utf-8"))
                masks = payload.get("masks") if isinstance(payload, dict) else None
                if masks:
                    selected = [int(x) for x in masks[0]]
                    return {
                        "found": True,
                        "path": str(candidate),
                        "selected_count": len(selected),
                        "selected_bits": selected,
                        "source": "explicit_or_reconstructed_mask_file",
                        "fallback": False,
                    }
            except Exception as exc:
                return {"found": False, "path": str(candidate), "error": repr(exc), "fallback": True}
    quality_table = BIO_ROOT / "Quality-Aware-MultiMask-CTM" / "v1" / "results" / "bit_quality_table.csv"
    rows = read_csv(quality_table)
    if rows:
        scored = sorted(rows, key=lambda row: float(row.get("quality_score") or 0.0), reverse=True)
        selected = sorted(int(row["bit_idx"]) for row in scored[:768])
        return {
            "found": False,
            "path": str(quality_table),
            "selected_count": len(selected),
            "selected_bits": selected,
            "source": "fallback_rebuilt_top768_from_bit_quality_table",
            "fallback": True,
            "fallback_reason": "Final-D4 explicit selected bits were not found; rebuilt top 768 by quality_score.",
        }
    return {
        "found": False,
        "selected_count": 0,
        "selected_bits": [],
        "source": "missing",
        "fallback": True,
        "fallback_reason": "No selected-bit file or bit-quality table found.",
    }


def audit_embeddings(paths: list[Path]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for path in paths:
        item = path_status(path)
        if path.exists():
            try:
                emb = load_embedding_set(path, path.stem)
                item.update({"load_status": "ok", "embedding_audit": emb.audit})
            except Exception as exc:
                item.update({"load_status": "failed", "error": repr(exc)})
        out.append(item)
    return out


def collect_historical_results() -> dict[str, Any]:
    files = {
        "Final-D4 summary": BIO_ROOT / "CTM-chaotic" / "Final-D4-Freeze" / "final_d4_results.json",
        "Final-D4 paper summary": BIO_ROOT / "CTM-chaotic" / "Final-D4-Freeze" / "frozen_d4_summary_for_paper.json",
        "SEC-QEC best": BIO_ROOT / "Auto-Innovation-Search" / "v1" / "results" / "best_auto_candidate.json",
        "SEC-QEC decision": BIO_ROOT / "Auto-Innovation-Search" / "v1" / "results" / "auto_innovation_decision_report.json",
        "RawBinary StageA full1024": BIO_ROOT / "RawBinary-Backbone-TailImprove" / "stageA" / "results" / "full1024_eval.csv",
        "RawBinary StageA allpairs": BIO_ROOT / "RawBinary-Backbone-TailImprove" / "stageA" / "results" / "allpairs_tail_eval.csv",
        "RawBinary StageB": BIO_ROOT / "RawBinary-Backbone-TailImprove" / "stageB" / "results" / "stageB_decision_report.json",
        "KC-NCT retest": BIO_ROOT / "KC-NCT_effect_retest" / "results" / "kcnct_effect_retest_summary.json",
        "Quality multimask": BIO_ROOT / "Quality-Aware-MultiMask-CTM" / "v1" / "results" / "multimask_decision_report.json",
        "BQCT-v3": BIO_ROOT / "BQCT-Guided-Margin-Retrain-v3" / "results" / "v3_decision_report.json",
    }
    out: dict[str, Any] = {}
    for label, path in files.items():
        entry = path_status(path)
        if path.suffix == ".json" and path.exists():
            entry["content"] = read_json(path, default={})
        elif path.suffix == ".csv" and path.exists():
            rows = read_csv(path)
            entry["row_count"] = len(rows)
            entry["first_rows"] = rows[:5]
        out[label] = entry
    return out


def run_resource_audit(config: dict[str, Any]) -> dict[str, Any]:
    final_dir = BIO_ROOT / "CTM-chaotic" / "Final-D4-Freeze"
    manifest = read_json(final_dir / "final_d4_manifest.json", default={}) or {}
    train_embedding = Path(config.get("train_embeddings") or manifest.get("embedding", {}).get("train_embedding_path", ""))
    test_embedding = Path(config.get("test_embeddings") or manifest.get("embedding", {}).get("test_embedding_path", ""))
    raw_ckpt = Path(config.get("raw_checkpoint") or manifest.get("source_files", {}).get("raw_checkpoint", "")) if config.get("raw_checkpoint") else BIO_ROOT / "checkpoints" / "best_hashing_model.pth"
    final_ckpt = Path(config.get("final_checkpoint") or (BIO_ROOT / "chaotic_system_cui_3_v2_KC-NCT-improve" / "checkpoints" / "v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6" / "v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6_best.pth"))

    data_paths = {
        "FVC2004 raw": BIO_ROOT / "data" / "raw" / "FVC2004",
        "FVC2004 merge raw": BIO_ROOT / "data" / "raw" / "FVC2004merge",
        "FVC2004 train core": BIO_ROOT / "data" / "processed" / "FVC2004core" / "train",
        "FVC2004 test core": BIO_ROOT / "data" / "processed" / "FVC2004core" / "test",
        "FVC2004 enhance train": BIO_ROOT / "data" / "processed" / "FVC2004enhance" / "train",
        "processed train": BIO_ROOT / "data" / "processed" / "train",
        "processed test": BIO_ROOT / "data" / "processed" / "test",
    }
    selected = load_selected_bits()
    critical_missing = []
    for key, path in {
        "train_embedding": train_embedding,
        "test_embedding": test_embedding,
        "raw_checkpoint": raw_ckpt,
        "final_checkpoint": final_ckpt,
        "model_definition": BIO_ROOT / "models" / "backbone" / "resnet34" / "model.py",
        "dataset_definition": BIO_ROOT / "dataProject" / "dataset.py",
    }.items():
        if not path.exists():
            critical_missing.append(key)

    audit = {
        "mode": "RAB-CTM input resource audit",
        "rab_root": str(RAB_ROOT),
        "bio_root": str(BIO_ROOT),
        "evaluation_valid": len([m for m in critical_missing if m in {"train_embedding", "test_embedding"}]) == 0,
        "critical_missing": critical_missing,
        "model": {
            "FingerprintHashNet_definition": path_status(BIO_ROOT / "models" / "backbone" / "resnet34" / "model.py"),
            "dataset_definition": path_status(BIO_ROOT / "dataProject" / "dataset.py"),
            "best_hashing_model": path_status(raw_ckpt),
            "Final-D4_raw_checkpoint_candidate": path_status(final_ckpt),
            "model_py_candidates": find_files(BIO_ROOT, ["model.py"], max_results=40),
            "dataset_py_candidates": find_files(BIO_ROOT, ["dataset.py"], max_results=40),
        },
        "data": {name: count_images(path) for name, path in data_paths.items()},
        "embeddings": audit_embeddings([train_embedding, test_embedding]),
        "final_d4": {
            "directory": path_status(final_dir),
            "config": path_status(final_dir / "final_d4_config.json"),
            "manifest": path_status(final_dir / "final_d4_manifest.json"),
            "results_json": path_status(final_dir / "final_d4_results.json"),
            "results_csv": path_status(final_dir / "final_d4_results.csv"),
            "selected_bits": {k: v for k, v in selected.items() if k != "selected_bits"},
            "selected_bits_preview": selected.get("selected_bits", [])[:20],
            "evaluation_scripts": {
                "freeze": path_status(final_dir / "freeze_d4_candidate.py"),
                "verify": path_status(final_dir / "verify_frozen_d4.py"),
            },
            "baseline_values": read_json(final_dir / "final_d4_results.json", default={}),
        },
        "historical_results": collect_historical_results(),
        "fallbacks": {
            "selected_bits_rebuilt": bool(selected.get("fallback")),
            "selected_bits_source": selected.get("source"),
            "selected_bits_reason": selected.get("fallback_reason", ""),
        },
        "write_policy": {
            "allowed_write_root": str(RAB_ROOT),
            "old_directories_modified": False,
        },
    }
    write_json(RAB_ROOT / "results" / "input_resource_audit.json", audit)
    return audit


if __name__ == "__main__":
    cfg_path = RAB_ROOT / "configs" / "rab_default.json"
    cfg = read_json(cfg_path, default={}) or {}
    run_resource_audit(cfg)


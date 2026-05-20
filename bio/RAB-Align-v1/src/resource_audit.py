from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from .load_pair_scores import PAIR_SCORE_PATH, load_pair_scores, unique_sample_paths
from .reporting import BASELINE_EER, BIO_ROOT, PREVIOUS_V06_MEAN, PREVIOUS_V06_STD, RAB_ROOT, ROOT, V05_ROOT, V06_ROOT, read_json, write_json


def sha256(path: Path) -> str | None:
    if not path.exists() or not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def run_resource_audit(config: dict[str, Any]) -> dict[str, Any]:
    required = [
        V05_ROOT / "results" / "pair_level_scores.csv",
        V06_ROOT / "results" / "stable_region_scores.csv",
        V06_ROOT / "results" / "nested_cv_fold_results.csv",
        V06_ROOT / "results" / "nested_cv_summary.json",
        V06_ROOT / "results" / "block7_stability_report.json",
        V06_ROOT / "results" / "region_error_overlap_matrix.csv",
        V06_ROOT / "results" / "bootstrap_summary.json",
        RAB_ROOT / "results" / "rab_v0_block_eer.csv",
    ]
    found = [str(p) for p in required if p.exists()]
    missing = [str(p) for p in required if not p.exists()]
    pair_scores_available = PAIR_SCORE_PATH.exists()
    rows: list[dict[str, Any]] = []
    sample_paths: list[str] = []
    if pair_scores_available:
        rows = load_pair_scores()
        sample_paths = unique_sample_paths(rows)
    sample_paths_available = bool(sample_paths) and all(Path(p).exists() for p in sample_paths)
    ckpt = BIO_ROOT / "chaotic_system_cui_3_v2_KC-NCT-improve" / "checkpoints" / "v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6" / "v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6_best.pth"
    model_py = BIO_ROOT / "models" / "backbone" / "resnet34" / "model.py"
    embedding_npz = BIO_ROOT / "chaotic_system_cui_3_v2_KC-NCT-improve" / "results" / "embeddings" / "v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6" / "test_embeddings.npz"
    can_rebuild = bool(sample_paths_available and ckpt.exists() and model_py.exists())
    v06_summary = read_json(V06_ROOT / "results" / "nested_cv_summary.json", default={}) or {}
    block7 = read_json(V06_ROOT / "results" / "block7_stability_report.json", default={}) or {}
    num_genuine = sum(1 for r in rows if int(r["is_genuine"]) == 1)
    num_impostor = sum(1 for r in rows if int(r["is_genuine"]) == 0)
    audit = {
        "pair_scores_available": pair_scores_available,
        "sample_paths_available": sample_paths_available,
        "can_rebuild_region_scores": can_rebuild,
        "num_pairs": len(rows),
        "num_genuine": num_genuine,
        "num_impostor": num_impostor,
        "baseline_eer": BASELINE_EER,
        "previous_nested_cv_mean": float(v06_summary.get("cv_mean_eer", PREVIOUS_V06_MEAN)),
        "previous_nested_cv_std": float(v06_summary.get("cv_std_eer", PREVIOUS_V06_STD)),
        "previous_best_regions": block7.get("best_stable_regions", [7, 9, 10]),
        "evaluation_valid": bool(pair_scores_available and len(rows) > 0 and num_genuine > 0 and num_impostor > 0),
        "found_files": found,
        "missing_files": missing,
        "resources": {
            "pair_level_scores": {"path": str(PAIR_SCORE_PATH), "found": pair_scores_available, "sha256": sha256(PAIR_SCORE_PATH)},
            "checkpoint": {"path": str(ckpt), "found": ckpt.exists(), "sha256": sha256(ckpt)},
            "model_py": {"path": str(model_py), "found": model_py.exists(), "sha256": sha256(model_py)},
            "source_embedding_npz": {"path": str(embedding_npz), "found": embedding_npz.exists(), "sha256": sha256(embedding_npz)},
            "num_unique_sample_paths": len(sample_paths),
            "missing_sample_paths_preview": [p for p in sample_paths if not Path(p).exists()][:20],
        },
        "config_path": config.get("config_path"),
        "write_root": str(ROOT),
    }
    write_json(ROOT / "results" / "input_resource_audit.json", audit)
    return audit


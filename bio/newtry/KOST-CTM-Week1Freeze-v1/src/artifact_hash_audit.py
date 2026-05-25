"""Hash audit proving that Week1 freeze is based on fixed artifacts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from . import BIO_ROOT, ROOT, file_record, now_iso, rel_path, sha256_file, write_json
from .resource_audit import resource_specs


EXTRA_ARTIFACTS = [
    ("Phase2D artifact hash audit", "newtry/KeyedOrthogonalScoreTemplate-CTM-v2-Phase2D/results/artifact_hash_audit.json"),
    ("Phase2D bootstrap stability", "newtry/KeyedOrthogonalScoreTemplate-CTM-v2-Phase2D/results/bootstrap_stability.json"),
    ("Phase2D subgroup stability", "newtry/KeyedOrthogonalScoreTemplate-CTM-v2-Phase2D/results/subgroup_stability.csv"),
    ("Phase2C impostor tail thresholds", "newtry/KeyedOrthogonalScoreTemplate-CTM-v2-Phase2C/results/impostor_tail_thresholds.csv"),
    ("Phase2C security recheck", "newtry/KeyedOrthogonalScoreTemplate-CTM-v2-Phase2C/results/security_recheck_summary.csv"),
    ("Phase2B H2 KG unknown", "newtry/KeyedOrthogonalScoreTemplate-CTM-v2-Phase2B/results/H2_KG_shuffle_q8/unknown_key_eval.json"),
    ("Phase2B H2 KG leakage", "newtry/KeyedOrthogonalScoreTemplate-CTM-v2-Phase2B/results/H2_KG_shuffle_q8/leakage_eval.json"),
    ("KOST v1 eval summary", "newtry/KeyedOrthogonalScoreTemplate-CTM-v1/results/kost_eval_summary.json"),
    ("H1 Final-D4 manifest", "CTM-chaotic/Final-D4-Freeze/final_d4_manifest.json"),
]


def _week1_sources() -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in sorted((ROOT / "src").glob("*.py")) + sorted((ROOT / "configs").glob("*.json")) + [ROOT / "run_week1_freeze.py"]:
        if path.exists():
            records.append(
                {
                    "role": "Week1 source/config",
                    "found": True,
                    "path": rel_path(path),
                    "sha256": sha256_file(path),
                    "read_only": False,
                }
            )
    return records


def run() -> dict[str, Any]:
    base_records = [
        file_record(BIO_ROOT / spec["path"], spec["role"], spec["required"])
        for spec in resource_specs()
    ]
    extra_records = [file_record(BIO_ROOT / rel, role, False) for role, rel in EXTRA_ARTIFACTS]
    payload = {
        "package": "KOST-CTM Week1Freeze-v1",
        "generated_at": now_iso(),
        "purpose": "Show that the freeze used existing artifacts and did not recompute results.",
        "old_artifact_hashes": base_records + extra_records,
        "week1_source_hashes": _week1_sources(),
        "experiments_run": False,
        "matching_or_eval_run": False,
        "model_training_run": False,
    }
    write_json(ROOT / "results/artifact_hash_audit.json", payload)
    return payload

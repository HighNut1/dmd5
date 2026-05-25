"""Audit whether the historical absolute anchor is trainably recoverable."""

from __future__ import annotations

from typing import Any

from . import AUX, ROOT, WEEK2, WEEK7B, file_record, write_json


def run(config: dict[str, Any], resource_audit: dict[str, Any]) -> dict[str, Any]:
    p1_score_files = [
        WEEK2 / "results/KOST_KG_H2_zNorm_T11_final/fresh_scores_calibration.csv",
        WEEK2 / "results/KOST_KG_H2_zNorm_T11_final/fresh_scores_validation.csv",
        WEEK2 / "results/KOST_KG_H2_zNorm_T11_final/fresh_scores_final_test.csv",
    ]
    p1_embedding = WEEK2 / "embeddings/fvc2002_db1_g2_embeddings.npz"
    # P1 is a historical score/export anchor; no direct training checkpoint is referenced by Week7B.
    anchor_checkpoint_candidates = [
        WEEK2 / "checkpoints/G2.pth",
        WEEK2 / "checkpoints/KOST_KG_H2_zNorm_T11_final.pth",
    ]
    found_ckpt = next((p for p in anchor_checkpoint_candidates if p.exists()), None)
    aux_a2 = AUX / "checkpoints/A2_local_guided_global_epoch1.5.pth"
    p0 = WEEK7B / "checkpoints/P0_week7a_g1_replay/best.pth"
    anchor_export_only = bool(found_ckpt is None and all(p.exists() for p in p1_score_files))
    if found_ckpt:
        status = "exact_anchor_checkpoint_found"
        closest = str(found_ckpt)
        notes = "Exact historical anchor checkpoint appears present."
    elif aux_a2.exists():
        status = "export_only_anchor_unrecoverable"
        closest = str(aux_a2)
        notes = "P1 absolute anchor is score/embedding-only; A2 auxiliary checkpoint is the closest local global-ish trainable baseline but is not anchor-equivalent."
    elif p0.exists():
        status = "export_only_anchor_unrecoverable"
        closest = str(p0)
        notes = "P1 absolute anchor is score/embedding-only; Week7B P0 is recoverable but much weaker than P1."
    else:
        status = "unrecoverable"
        closest = ""
        notes = "No direct anchor checkpoint or close trainable baseline found."
    payload = {
        "anchor_checkpoint_found": bool(found_ckpt),
        "anchor_checkpoint": str(found_ckpt) if found_ckpt else "",
        "anchor_export_only": anchor_export_only,
        "score_sources": [file_record(p, "P1 score source", False) for p in p1_score_files],
        "embedding_source": file_record(p1_embedding, "P1/G2 DB1 embedding export", False),
        "closest_recoverable_baseline": closest,
        "closest_recoverable_baseline_is_anchor_equivalent": bool(found_ckpt),
        "recoverable_baseline_exists": bool(found_ckpt),
        "recoverability_status": status,
        "notes": notes,
        "DB2_accessed": False,
    }
    write_json(ROOT / "results/legacy_anchor_recoverability_audit.json", payload)
    return payload

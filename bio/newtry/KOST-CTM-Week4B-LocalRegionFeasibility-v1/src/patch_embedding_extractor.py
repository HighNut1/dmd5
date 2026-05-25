"""Patch embedding extractor audit placeholder."""

from __future__ import annotations

from typing import Any

from . import ROOT, read_json, write_json


def run(skip_patch_forward: bool = False, max_patch_images: int | None = None) -> dict[str, Any]:
    model_audit = read_json(ROOT / "results/model_featuremap_audit.json")
    feasible = False
    reason = "No trusted frozen arbitrary-patch G2/H1 exporter contract is configured; patch forwards are not run in this audit."
    payload: dict[str, Any] = {
        "patch_token_feasible": feasible,
        "skip_patch_forward": skip_patch_forward,
        "max_patch_images": max_patch_images,
        "g2_patch_tokens_4x4": None,
        "g2_patch_tokens_5x5": None,
        "token_files": [],
        "reason": reason,
        "model_featuremap_audit": model_audit,
        "training": False,
        "DB2_accessed": False,
    }
    write_json(ROOT / "results/patch_embedding_extractor_report.json", payload)
    return payload

"""Audit Fingerprint-MultiView-Feature-Fusion branch."""

from __future__ import annotations

from typing import Any

from . import BIO_ROOT, ROOT, read_json, write_json, write_text


def run() -> dict[str, Any]:
    base = BIO_ROOT / "Fingerprint-MultiView-Feature-Fusion/v1"
    patch_audit = read_json(base / "results/patch_generation_audit.json")
    payload: dict[str, Any] = {
        "branch_path": str(base.relative_to(BIO_ROOT)) if base.exists() else None,
        "patch_generator_available": bool(patch_audit.get("patch_generator_available") or (base / "multiview_patch_generator.py").exists()),
        "default_num_patches": patch_audit.get("default_num_patches"),
        "actual_num_patches": patch_audit.get("actual_num_patches"),
        "local_branch_wrapper": (base / "local_branch_wrapper.py").exists(),
        "fusion_head_or_train_script": (base / "train_multiview_feature_fusion.py").exists(),
        "checkpoint_count": len(list((base / "checkpoints").glob("*"))) if (base / "checkpoints").exists() else 0,
        "reports_or_metrics": (base / "results").exists(),
        "can_generate_patch_views": bool(patch_audit.get("patch_generator_available")),
        "can_be_upstream_source_for_db1": "maybe: patch generator exists, but no trusted DB1 patch embedding/export result yet",
        "recommendation": "Use as patch view/data pipeline reference, not as selected architecture until exporter and metrics are rebuilt.",
        "DB2_accessed": False,
    }
    write_json(ROOT / "results/multiview_patch_audit.json", payload)
    text = "# Multiview Patch Audit\n\n"
    for k in ["patch_generator_available", "actual_num_patches", "local_branch_wrapper", "fusion_head_or_train_script", "checkpoint_count", "can_be_upstream_source_for_db1", "recommendation"]:
        text += f"- {k}: `{payload.get(k)}`\n"
    write_text(ROOT / "reports/multiview_patch_audit.md", text)
    return payload

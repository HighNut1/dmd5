"""Audit Auxiliary-Enhanced-Global-Representation."""

from __future__ import annotations

from typing import Any

from . import BIO_ROOT, ROOT, as_float, read_csv_dicts, write_json, write_text


def run() -> dict[str, Any]:
    base = BIO_ROOT / "Auxiliary-Enhanced-Global-Representation/v1"
    rows = read_csv_dicts(base / "results/local_aux_diagnostic.csv")
    valid = [r for r in rows if as_float(r.get("local_gate_eer")) is not None]
    best = min(valid, key=lambda r: as_float(r.get("local_gate_eer"), 999.0)) if valid else {}
    payload: dict[str, Any] = {
        "branch_path": str(base.relative_to(BIO_ROOT)) if base.exists() else None,
        "aux_local_branch": (base / "local_auxiliary_branch.py").exists(),
        "patch_generator": (base / "multiview_patch_generator_aux.py").exists(),
        "train_script": (base / "train_auxiliary_enhanced_global.py").exists(),
        "eval_script": (base / "evaluate_auxiliary_diagnostics.py").exists(),
        "checkpoints": len(list((base / "checkpoints").glob("*.pth"))) if (base / "checkpoints").exists() else 0,
        "feature_token_outputs": len(list((base / "embeddings").glob("*"))) if (base / "embeddings").exists() else 0,
        "best_local_gate_eer": as_float(best.get("local_gate_eer")),
        "best_local_ctm_eer": as_float(best.get("local_ctm_eer")),
        "best_checkpoint_tag": best.get("checkpoint_tag"),
        "tested_on_db1": False,
        "KOST_minimal_path": "reuse aux local branch/exporter, produce global+local continuous vectors, then KOST-KG per pooled token or pooled protected vector",
        "recommendation": "Most practical Week5B prototype path if smoke forward/export can be made deterministic; prior local EER is weak but code/checkpoints exist.",
        "DB2_accessed": False,
    }
    write_json(ROOT / "results/auxiliary_global_audit.json", payload)
    text = "# Auxiliary Global Audit\n\n"
    for k in ["aux_local_branch", "patch_generator", "checkpoints", "feature_token_outputs", "best_local_gate_eer", "best_local_ctm_eer", "KOST_minimal_path", "recommendation"]:
        text += f"- {k}: `{payload.get(k)}`\n"
    write_text(ROOT / "reports/auxiliary_global_audit.md", text)
    return payload

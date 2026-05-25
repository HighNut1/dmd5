"""Build P1 frozen historical anchor policy."""

from __future__ import annotations

from typing import Any

from . import ROOT, WEEK2, WEEK7B, file_record, fmt_float, read_json, write_json, write_text


def run(resources: dict[str, Any]) -> dict[str, Any]:
    anchor = read_json(WEEK7B / "results/absolute_anchor_replay_report.json")
    p1_checkpoint_found = bool(resources.get("p1_checkpoint_found"))
    payload = {
        "anchor_name": "P1_legacy_absolute_anchor_replay",
        "retained": True,
        "role": "frozen historical absolute anchor",
        "not_trainable": True,
        "not_overwritten": True,
        "not_deleted": True,
        "not_used_as_checkpoint_initialization": True,
        "comparison_target_only": True,
        "future_checkpoint_recovery_policy": "if direct P1 checkpoint is later recovered, create a new branch; do not overwrite P1 or A2 policy",
        "future_methods_must_compare_against_p1_where_metrics_available": True,
        "P1_dev_metric": anchor.get("anchor_dev_metric"),
        "P1_DB1_diagnostic_metric": anchor.get("anchor_db1_diag_metric"),
        "P1_DB1_diagnostic_eer": anchor.get("anchor_db1_diag_eer"),
        "checkpoint_found": p1_checkpoint_found,
        "checkpoint_found_status": "found" if p1_checkpoint_found else "not_found_export_only_anchor",
        "source_artifacts": [
            file_record(WEEK7B / "results/absolute_anchor_replay_report.json", "Week7B absolute anchor replay report", True),
            file_record(WEEK2 / "results/KOST_KG_H2_zNorm_T11_final/fresh_scores_calibration.csv", "P1 calibration score source", True),
            file_record(WEEK2 / "results/KOST_KG_H2_zNorm_T11_final/fresh_scores_validation.csv", "P1 validation score source", True),
            file_record(WEEK2 / "results/KOST_KG_H2_zNorm_T11_final/fresh_scores_final_test.csv", "P1 DB1 diagnostic score source", True),
            file_record(WEEK2 / "embeddings/fvc2002_db1_g2_embeddings.npz", "P1/G2 embedding export", False),
        ],
        "DB2_accessed": False,
        "training_run": False,
    }
    write_json(ROOT / "policies/p1_frozen_anchor_policy.json", payload)
    lines = [
        "# P1 Frozen Anchor Policy",
        "",
        "- P1_legacy_absolute_anchor_replay is retained.",
        "- role: frozen historical absolute anchor",
        "- trainable: false",
        "- overwritten/deleted: false",
        "- checkpoint initialization use: forbidden",
        "- future use: comparison target only where metrics are available",
        "- if a direct P1 checkpoint is later recovered, a new branch is required",
        f"- P1 dev metric: {fmt_float(payload.get('P1_dev_metric'))}",
        f"- P1 DB1 diagnostic metric: {fmt_float(payload.get('P1_DB1_diagnostic_metric'))}",
        f"- P1 checkpoint found: {str(p1_checkpoint_found).lower()}",
    ]
    write_text(ROOT / "reports/p1_frozen_anchor_policy.md", "\n".join(lines) + "\n")
    return payload

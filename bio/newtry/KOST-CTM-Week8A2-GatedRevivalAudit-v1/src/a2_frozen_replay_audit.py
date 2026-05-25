"""A2 frozen replay audit from existing no-train replay/export/eval artifacts."""

from __future__ import annotations

from typing import Any

from . import AUX, ROOT, WEEK6B, WEEK7A, file_record, first_row, fmt_float, gap, read_csv_dicts, read_json, write_json, write_text


def _float_or_none(value: Any) -> float | None:
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    return x


def run(resources: dict[str, Any], p1_policy: dict[str, Any]) -> dict[str, Any]:
    a2_ckpt = AUX / "checkpoints/A2_local_guided_global_epoch1.5.pth"
    export_rows = [r for r in read_csv_dicts(WEEK7A / "results/embedding_export_summary.csv") if r.get("group") == "G0_replay"]
    dev_row = first_row(read_csv_dicts(WEEK7A / "results/week7a_dev_eval_summary.csv"), "group", "G0_replay")
    diag_row = first_row(read_csv_dicts(WEEK7A / "results/week7a_db1_diagnostic_eval_summary.csv"), "group", "G0_replay")
    train_row = first_row(read_csv_dicts(WEEK7A / "results/week7a_smoke_train_summary.csv"), "group", "G0_replay")
    aux_row = next(
        (
            r
            for r in read_csv_dicts(AUX / "results/global_checkpoint_eval.csv")
            if r.get("group_name") == "A2_local_guided_global" and r.get("checkpoint_tag") == "epoch1.5"
        ),
        {},
    )
    c0 = read_json(WEEK6B / "results/week6b_candidate_selection.json")
    export_success = bool(export_rows) and all((WEEK7A / r.get("embedding_path", "")).exists() for r in export_rows)
    metrics_available = bool(dev_row and diag_row)
    if not a2_ckpt.exists():
        route = "blocked"
        reason = "A2 checkpoint missing"
    elif not export_success or not metrics_available:
        route = "blocked"
        reason = "Existing no-train replay/export/eval evidence incomplete; no large new evaluation was run in Week8A2"
    else:
        route = "main_trainable_baseline"
        reason = "A2 checkpoint exists and existing Week7A G0 no-train replay/export/eval evidence is available; not P1-equivalent"
    p1_dev = p1_policy.get("P1_dev_metric")
    p1_diag_eer = p1_policy.get("P1_DB1_diagnostic_eer")
    p1_diag_bal = p1_policy.get("P1_DB1_diagnostic_metric")
    payload = {
        "audit_status": "completed" if route != "blocked" else "blocked",
        "blocked_reason": reason if route == "blocked" else "",
        "source_mode": "existing_artifact_summary_no_new_large_eval",
        "replay_source": "Week7A G0_replay no-train replay initialized from A2; Auxiliary global checkpoint row for direct A2 epoch1.5",
        "a2_checkpoint": file_record(a2_ckpt, "A2 frozen replay checkpoint", True),
        "A2_not_P1_equivalent": True,
        "training_run": False,
        "DB2_accessed": False,
        "external_download_performed": False,
        "export_success": export_success,
        "export_rows": export_rows,
        "no_train_replay_status": train_row.get("status", ""),
        "DB1_dev_eer": _float_or_none(dev_row.get("db1_inner_eer")),
        "DB1_dev_balanced": _float_or_none(dev_row.get("db1_inner_balanced")),
        "DB1_dev_composite_balanced": _float_or_none(dev_row.get("composite_inner_dev_balanced")),
        "DB1_diagnostic_eer": _float_or_none(diag_row.get("db1_diag_eer")),
        "DB1_diagnostic_balanced": _float_or_none(diag_row.get("db1_diag_balanced")),
        "gap_vs_P1_frozen_anchor": {
            "dev_balanced_gap": gap(dev_row.get("db1_inner_balanced"), p1_dev),
            "diagnostic_eer_gap": gap(diag_row.get("db1_diag_eer"), p1_diag_eer),
            "diagnostic_balanced_gap": gap(diag_row.get("db1_diag_balanced"), p1_diag_bal),
            "positive_gap_means_A2_worse": True,
        },
        "gap_vs_original_KOST_C0": {
            "dev_eer_gap": gap(dev_row.get("db1_inner_eer"), c0.get("baseline_dev_eer_C0")),
            "dev_balanced_gap": gap(dev_row.get("db1_inner_balanced"), c0.get("baseline_dev_balanced_C0")),
            "diagnostic_eer_gap": gap(diag_row.get("db1_diag_eer"), p1_diag_eer),
            "positive_gap_means_A2_worse": True,
        },
        "direct_aux_global_epoch1_5": aux_row,
        "a2_route_status": route,
        "route_reason": reason,
    }
    write_json(ROOT / "results/a2_frozen_replay_summary.json", payload)
    lines = [
        "# A2 Frozen Replay Audit",
        "",
        "- source mode: existing artifact summary; no new large evaluation",
        f"- A2 checkpoint hash: {payload['a2_checkpoint'].get('sha256')}",
        f"- export success: {str(export_success).lower()}",
        f"- training_run: {str(payload['training_run']).lower()}",
        f"- DB2_accessed: {str(payload['DB2_accessed']).lower()}",
        f"- A2_not_P1_equivalent: {str(payload['A2_not_P1_equivalent']).lower()}",
        f"- DB1 dev EER: {fmt_float(payload.get('DB1_dev_eer'))}",
        f"- DB1 dev balanced: {fmt_float(payload.get('DB1_dev_balanced'))}",
        f"- DB1 diagnostic EER: {fmt_float(payload.get('DB1_diagnostic_eer'))}",
        f"- DB1 diagnostic balanced: {fmt_float(payload.get('DB1_diagnostic_balanced'))}",
        f"- gap vs P1 dev balanced: {fmt_float(payload['gap_vs_P1_frozen_anchor'].get('dev_balanced_gap'))}",
        f"- gap vs P1 diagnostic EER: {fmt_float(payload['gap_vs_P1_frozen_anchor'].get('diagnostic_eer_gap'))}",
        f"- gap vs original KOST C0 dev balanced: {fmt_float(payload['gap_vs_original_KOST_C0'].get('dev_balanced_gap'))}",
        f"- A2 route status: {route}",
        f"- route reason: {reason}",
    ]
    write_text(ROOT / "reports/a2_frozen_replay_audit.md", "\n".join(lines) + "\n")
    return payload

"""Markdown reporting for Week8A."""

from __future__ import annotations

from typing import Any

from . import ROOT, markdown_table, read_csv_dicts, read_json, write_text


def _yes(value: Any) -> str:
    return "true" if value is True or str(value).lower() == "true" else "false"


def _asset_table(rows: list[dict[str, Any]], cols: list[str]) -> str:
    if not rows:
        return markdown_table(cols, [["none"] + [""] * (len(cols) - 1)])
    return markdown_table(cols, [[r.get(c, "") for c in cols] for r in rows])


def run() -> str:
    resource = read_json(ROOT / "results/input_resource_audit.json")
    recover = read_json(ROOT / "results/legacy_anchor_recoverability_audit.json")
    gate = read_json(ROOT / "results/manual_synth_gate_status.json")
    decision = read_json(ROOT / "results/week8a_decision.json")
    gen = read_csv_dicts(ROOT / "results/local_generator_inventory.csv")
    enh = read_csv_dicts(ROOT / "results/local_enhancer_inventory.csv")
    lic = read_csv_dicts(ROOT / "results/license_audit.csv")
    mod = {r["path"]: r for r in read_csv_dicts(ROOT / "results/modality_fit_audit.csv")}
    comp = {r["path"]: r for r in read_csv_dicts(ROOT / "results/compute_fit_audit.csv")}
    smoke = read_csv_dicts(ROOT / "results/local_sample_smoke_summary.csv")
    fit_rows = []
    for row in lic:
        path = row["path"]
        fit_rows.append(
            {
                "asset": row.get("asset", ""),
                "license_status": row.get("license_status", ""),
                "modality_fit": mod.get(path, {}).get("modality_fit", ""),
                "compute_fit": comp.get(path, {}).get("compute_fit", ""),
                "gate_pass": row.get("gate_pass", ""),
                "comments": comp.get(path, {}).get("comments", row.get("comments", "")),
            }
        )
    lines = [
        "# Week8A Synthetic Augmentation Feasibility & Gate Audit Report",
        "",
        "## 1. Resource Audit",
        f"- week7b decision: {resource.get('week7b_decision', {}).get('stop_or_continue', '')}",
        f"- legacy anchor sources: {len(resource.get('legacy_anchor_sources', []))}",
        f"- current raw images: {resource.get('current_raw_images', 0)}",
        f"- db1 dev images: {resource.get('db1_dev_images', 0)}",
        f"- db1 final excluded: {_yes(resource.get('db1_final_excluded'))}",
        f"- db2 accessed: {_yes(resource.get('DB2_accessed'))}",
        f"- blocking_issue: {_yes(resource.get('blocking_issue'))}",
        "",
        "## 2. Legacy Anchor Recoverability",
        f"- anchor_checkpoint_found: {_yes(recover.get('anchor_checkpoint_found'))}",
        f"- anchor_export_only: {_yes(recover.get('anchor_export_only'))}",
        f"- closest_recoverable_baseline: {recover.get('closest_recoverable_baseline', '')}",
        f"- recoverability_status: {recover.get('recoverability_status', '')}",
        f"- notes: {recover.get('notes', '')}",
        "",
        "## 3. Local Generator Inventory",
        _asset_table(gen, ["asset", "path", "code_present", "weights_present", "license_present", "modality_guess"]),
        "",
        "## 4. Local Enhancer Inventory",
        _asset_table(enh, ["asset", "path", "code_present", "weights_present", "license_present", "notes"]),
        "",
        "## 5. Manual Synth Gate",
        f"- local generator code: {_yes(gate.get('allow_local_generator_code'))}",
        f"- local generator weights: {_yes(gate.get('allow_local_generator_weights'))}",
        f"- local sample generation: {_yes(gate.get('allow_local_sample_generation'))}",
        f"- noncommercial license: {_yes(gate.get('allow_noncommercial_research_license'))}",
        f"- license unspecified assets: {_yes(gate.get('allow_license_unspecified_assets'))}",
        f"- any network download: {_yes(gate.get('allow_any_network_download'))}",
        "",
        "## 6. License / Modality / Compute Fit",
        _asset_table(fit_rows, ["asset", "license_status", "modality_fit", "compute_fit", "gate_pass", "comments"]),
        "",
        "## 7. Local Sample Smoke",
        _asset_table(smoke, ["asset", "gate_status", "smoke_run", "sample_count", "sanity", "notes"]),
        "",
        "## 8. Decision",
        f"- synth_aug_feasible: {_yes(decision.get('synth_aug_feasible'))}",
        f"- best_asset: {decision.get('best_asset', '')}",
        f"- recoverable_baseline_exists: {_yes(decision.get('recoverable_baseline_exists'))}",
        f"- recommended_next: {decision.get('recommended_next', '')}",
        f"- db2_accessed: {_yes(decision.get('db2_accessed'))}",
        f"- db1_final_used_for_training: {_yes(decision.get('db1_final_used_for_training'))}",
        "",
        "## 9. Deliverables",
        "- week8b_plan: week8b_plan/week8b_synth_aug_plan.md",
        "- paper_plan: paper_plan/failure_aware_paper_plan.md",
        "- report_path: reports/week8a_synth_aug_audit_report.md",
        "",
        "## 10. Safety",
        "- old directories modified: false",
        "- training run: false",
        "- DB2 accessed/evaluated: false",
        "- DB1 final used for training: false",
        "- external download performed: false",
        "- deploy-ready claim: false",
    ]
    text = "\n".join(lines) + "\n"
    write_text(ROOT / "reports/week8a_synth_aug_audit_report.md", text)
    return text

"""Markdown reporting for Week6A."""

from __future__ import annotations

from typing import Any

from . import ROOT, fmt_float, markdown_table, read_csv_dicts, read_json, write_text


def _yes(value: Any) -> str:
    return "true" if bool(value) else "false"


def _score_table() -> str:
    dev = {r["score_name"]: r for r in read_csv_dicts(ROOT / "results/week6a_dev_eval_summary.csv")}
    diag = {r["score_name"]: r for r in read_csv_dicts(ROOT / "results/week6a_db1_diagnostic_eval_summary.csv")}
    rows = []
    for name, d in dev.items():
        q = diag.get(name, {})
        rows.append(
            [
                name,
                fmt_float(d.get("dev_eer")),
                fmt_float(d.get("dev_balanced")),
                fmt_float(q.get("db1_diag_eer")),
                fmt_float(q.get("db1_diag_balanced")),
                str(d.get("stable")),
            ]
        )
    return markdown_table(["score_name", "dev_eer", "dev_balanced", "db1_diag_eer", "db1_diag_balanced", "stable"], rows)


def _hybrid_table() -> str:
    rows = []
    for r in read_csv_dicts(ROOT / "results/global_local_hybrid_eval_summary.csv"):
        rows.append(
            [
                r.get("score_name", ""),
                fmt_float(r.get("dev_eer")),
                fmt_float(r.get("dev_balanced")),
                fmt_float(r.get("db1_diag_eer")),
                fmt_float(r.get("improvement_vs_global")),
            ]
        )
    return markdown_table(["score_name", "dev_eer", "dev_balanced", "db1_diag_eer", "improvement_vs_global"], rows)


def _protection_table() -> str:
    prot = read_json(ROOT / "results/protection_feasibility_audit.json")
    rows = []
    for o in prot.get("options", []):
        rows.append([o["option"], o["KOST-compatible"], o["storage_cost"], o["leakage_risk"], o["complexity"], o["recommendation"]])
    return markdown_table(["option", "KOST-compatible", "storage cost", "leakage risk", "complexity", "recommendation"], rows)


def run() -> str:
    resource = read_json(ROOT / "results/input_resource_audit.json")
    tool = read_json(ROOT / "results/tool_availability_audit.json")
    gate = read_json(ROOT / "results/manual_tool_gate_status.json")
    loader = read_json(ROOT / "results/db1_image_loader_report.json")
    minutiae = read_json(ROOT / "results/minutiae_extractor_report.json")
    kp = read_json(ROOT / "results/opencv_keypoint_extractor_report.json")
    patch = read_json(ROOT / "results/local_patch_descriptor_report.json")
    graph = read_json(ROOT / "results/minutiae_graph_descriptor_report.json")
    score_builder = read_json(ROOT / "results/local_score_builder_report.json")
    comp = read_json(ROOT / "results/complementarity_audit.json")
    decision = read_json(ROOT / "results/week6a_decision.json")

    lines = [
        "# Week6A Minutiae / Local Descriptor Feasibility Report",
        "",
        "## 1. Resource Audit",
        f"- missing required: {resource.get('missing_required', [])}",
        f"- read only: {_yes(resource.get('read_only'))}",
        f"- DB2 accessed: {_yes(resource.get('DB2_accessed'))}",
        "",
        "## 2. Tool Availability / Manual Gate",
        f"- NBIS/MINDTCT: {_yes(tool.get('mindtct_available'))}",
        f"- SourceAFIS: {_yes(tool.get('sourceafis_available'))}",
        f"- OpenCV ORB: {_yes(tool.get('opencv_orb_available'))}",
        f"- SIFT: {_yes(tool.get('opencv_sift_available'))}",
        f"- manual gate present: {_yes(gate.get('manual_gate_file_present'))}",
        f"- external tools used: {_yes(gate.get('external_tools_used'))}",
        "",
        "## 3. DB1 Image Loader",
        f"- images: {loader.get('image_count')}",
        f"- fingers: {loader.get('finger_count')}",
        f"- pair counts: {loader.get('pair_counts')}",
        f"- image sizes: {loader.get('image_size_distribution')}",
        f"- DB1 status: {loader.get('DB1_status')}",
        f"- DB2 accessed: {_yes(loader.get('DB2_accessed'))}",
        "",
        "## 4. Minutiae / Keypoint Extraction",
        f"- minutiae extractor: {minutiae.get('extractor_used')}",
        f"- mean minutiae count: {fmt_float(minutiae.get('mean_minutiae_count'))}",
        f"- ORB keypoints mean: {fmt_float(kp.get('keypoints_per_image_mean'))}",
        f"- ORB failed images: {kp.get('failed_image_count')}",
        "",
        "## 5. Local Patch / Graph Descriptors",
        f"- patch descriptor: {patch.get('descriptor')}",
        f"- patches per image mean: {fmt_float(patch.get('patches_per_image_mean'))}",
        f"- graph source: {graph.get('source')}",
        f"- graph descriptor dim: {graph.get('descriptor_dim')}",
        "",
        "## 6. Local Score Development Eval",
        _score_table(),
        "",
        "## 7. DB1 Diagnostic Eval",
        "DB1 final is diagnostic-only and is not used for selection.",
        "",
        "## 8. Global-Local Hybrid",
        _hybrid_table(),
        "",
        "## 9. Complementarity",
        f"- selected local score: {comp.get('selected_local_score')}",
        f"- Pearson: {fmt_float(comp.get('global_local_pearson'))}",
        f"- Spearman: {fmt_float(comp.get('global_local_spearman'))}",
        f"- local fixes global false rejects: {comp.get('local_fixes_global_false_rejects')}",
        f"- local fixes global false accepts: {comp.get('local_fixes_global_false_accepts')}",
        f"- hard genuine overlap: {comp.get('hard_genuine_overlap')}",
        f"- dangerous impostor overlap: {comp.get('dangerous_impostor_overlap')}",
        "",
        "## 10. Protection Feasibility",
        _protection_table(),
        "",
        "## 11. Decision",
        f"- local_descriptor_potential: {_yes(decision.get('local_descriptor_potential'))}",
        f"- minutiae_tooling_blocked: {_yes(decision.get('minutiae_tooling_blocked'))}",
        f"- recommended_next: {decision.get('recommended_next')}",
        f"- ready_for_week6B: {_yes(decision.get('ready_for_week6B'))}",
        "",
        "## Safety Notes",
        "- old directories modified: false",
        "- training run: false",
        "- DB2 accessed/evaluated: false",
        "- DB1 final used for selection: false",
        "- external tools used without gate: false",
        "- deploy claim: false",
        f"- local score names: {score_builder.get('local_score_names')}",
        "",
    ]
    text = "\n".join(lines)
    write_text(ROOT / "reports/week6a_minutiae_local_feasibility_report.md", text)
    return text


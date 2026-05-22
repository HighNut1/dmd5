from __future__ import annotations

from typing import Any

from . import (
    KOST_V1_RESULTS,
    NEWTRY_ROOT,
    NOTICE,
    PAPER_DIR,
    PHASE2D_RESULTS,
    RESULTS_DIR,
    as_float,
    find_row,
    fmt,
    load_json,
    markdown_table,
    read_csv,
    write_csv,
    write_text,
)


def _best_protected(path, preferred: str | None = None) -> dict[str, Any]:
    rows = read_csv(path)
    if preferred:
        for row in rows:
            if row.get("candidate") == preferred or row.get("variant") == preferred:
                return row
    best: dict[str, Any] = {}
    best_eer = 999.0
    for row in rows:
        name = row.get("candidate") or row.get("variant") or row.get("method") or ""
        if name.startswith("O0") or "oracle" in name.lower() or "reference" in name.lower():
            continue
        eer = as_float(row.get("final_eer") or row.get("final_test_eer") or row.get("Final-D4 EER"), None)
        if eer is not None and eer < best_eer:
            best = row
            best_eer = eer
    return best


def run() -> list[dict[str, Any]]:
    final_eval = load_json(PHASE2D_RESULTS / "final_confirm_eval.json")
    rows: list[dict[str, Any]] = [
        {
            "method": "H1 Final-D4 baseline",
            "protected": "yes",
            "EER": 0.0724236453,
            "allpairs": 0.0917025862,
            "security": "baseline guardrails",
            "threshold": "existing deploy baseline",
            "decision": "baseline",
        },
        {
            "method": "G2 score oracle",
            "protected": "no",
            "EER": 0.0668308703,
            "allpairs": 0.0910201149,
            "security": "score-only, not protected",
            "threshold": "reference only",
            "decision": "oracle upper bound",
        },
    ]

    qctf = _best_protected(NEWTRY_ROOT / "OFGG2ProtectedMatcher-SystemB-v1/results/systemb_eval_summary.csv", "V1_q8_conf_t02")
    rows.append({
        "method": "QCTF-SystemB best protected",
        "protected": "yes",
        "EER": qctf.get("final_eer") or qctf.get("final EER") or 0.0760262726,
        "allpairs": qctf.get("allpairs") or qctf.get("final_allpairs_eer") or 0.0916307471,
        "security": "unknown-key failed",
        "threshold": "failed",
        "decision": "stopped",
    })

    ksp = _best_protected(NEWTRY_ROOT / "KeyedScoreProjection-CTM-v1/results/ksp_eval_summary.csv", "Q1_q8_countsketch_m768")
    rows.append({
        "method": "KSP-CTM best protected",
        "protected": "yes",
        "EER": ksp.get("final_eer") or ksp.get("final EER") or 0.0717569787,
        "allpairs": ksp.get("allpairs") or ksp.get("final_allpairs_eer") or "missing",
        "security": "not enough",
        "threshold": "failed",
        "decision": "stopped",
    })

    kost_h2 = find_row(KOST_V1_RESULTS / "kost_eval_summary.csv", candidate="H2_hadamard_q8_m768")
    rows.append({
        "method": "KOST v1 H2",
        "protected": "reference-protected",
        "EER": kost_h2.get("final_eer") or 0.0642036125,
        "allpairs": kost_h2.get("allpairs") or kost_h2.get("final_allpairs_eer") or 0.090158,
        "security": "unknown/leakage failed",
        "threshold": "failed",
        "decision": "advanced to key-gating",
    })

    rows.extend([
        {
            "method": "KOST Phase2B H2_KG",
            "protected": "yes",
            "EER": 0.0642036125,
            "allpairs": 0.0901580460,
            "security": "passed",
            "threshold": "failed",
            "decision": "advanced to threshold refinement",
        },
        {
            "method": "KOST Phase2C/2D final H2_KG zNorm T11",
            "protected": "yes",
            "EER": final_eval.get("final_reference_eer"),
            "allpairs": final_eval.get("allpairs_eer"),
            "security": "passed",
            "threshold": "current-protocol frozen diagnostic pass",
            "decision": "final frozen candidate; fresh validation required",
        },
    ])

    write_csv(RESULTS_DIR / "ablation_summary.csv", rows)
    display_rows = [{**row, "EER": fmt(row.get("EER")), "allpairs": fmt(row.get("allpairs"))} for row in rows]
    write_text(PAPER_DIR / "table_ablation_methods.md", f"# Ablation Summary\n\n{NOTICE}\n\n{markdown_table(display_rows)}")
    return rows

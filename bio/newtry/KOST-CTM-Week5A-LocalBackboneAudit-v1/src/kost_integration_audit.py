"""Audit how architecture options could integrate with KOST-KG."""

from __future__ import annotations

from typing import Any

from . import ROOT, markdown_table, write_json, write_text


OPTIONS = [
    ("AuxLocal-KOST", True, "medium: token leakage/storage multiplier", "medium-high", "medium", "Use aux local branch/global+local outputs; KOST per pooled token or pooled vector."),
    ("RAB-KOST-v2", True, "high: region quorum and storage surface", "high", "medium-high", "Reuse RAB tokens but address variance/security first."),
    ("Backbone-DG-KOST", True, "medium: same wrapper after better upstream vector", "low-medium", "high", "Train/fine-tune new upstream feature, then apply KOST-KG unchanged."),
    ("FeatureMap-KOST", True, "medium-high: hook/projection uncertainty", "medium-high", "high", "Requires trusted feature-map hook and region pooling."),
    ("Minutiae/LocalDescriptor-KOST", True, "medium: descriptor privacy and matching metadata", "medium-high", "high", "Future local descriptor route; likely strongest conceptual pivot."),
    ("FailureAwarePaper", False, "low", "none", "low", "Stop technical development and write honest failure-aware paper."),
]


def run() -> dict[str, Any]:
    rows = []
    for option, compat, risk, storage, complexity, path in OPTIONS:
        rows.append(
            {
                "option": option,
                "KOST_compatible": compat,
                "security_risk": risk,
                "storage_cost": storage,
                "implementation_complexity": complexity,
                "minimal_path": path,
            }
        )
    write_json(ROOT / "results/kost_integration_audit.json", {"options": rows, "DB2_accessed": False})
    text = "# KOST Integration Audit\n\n"
    text += markdown_table(["option", "KOST-compatible", "security risk", "storage cost", "complexity"], [[r["option"], r["KOST_compatible"], r["security_risk"], r["storage_cost"], r["implementation_complexity"]] for r in rows])
    text += "\n"
    write_text(ROOT / "reports/kost_integration_audit.md", text)
    return {"options": rows}

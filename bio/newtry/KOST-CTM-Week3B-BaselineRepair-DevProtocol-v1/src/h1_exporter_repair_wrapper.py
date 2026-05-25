"""Week3B H1 repair wrapper decision.

No historical exporter files are modified here. A repair wrapper is only
declared if the gap audit finds a concrete, evidence-backed fix.
"""

from __future__ import annotations

from typing import Any

from . import ROOT, write_json


def run(gap: dict[str, Any], preprocess: dict[str, Any]) -> dict[str, Any]:
    repair_applied = False
    repair_type = "none"
    reason = (
        "No wrapper repair applied: H1 embedding/full1024 replay already matches, and the remaining "
        "gap is an unresolved Final-D4 selected-dim/evaluator adapter issue."
    )
    payload = {
        "repair_applied": repair_applied,
        "repair_type": repair_type,
        "old_behavior": "Week2D H1 arbitrary export produced exact embedding/full1024 replay but failed Final-D4 EER/allpairs tolerance.",
        "repaired_behavior": "not generated",
        "uses_only_old_protocol_evidence": True,
        "db1_final_used_for_repair": False,
        "checkpoint_modified": False,
        "training_run": False,
        "reason": reason,
        "blocked_by": gap.get("likely_gap_sources", []),
        "preprocess_mismatch_found": preprocess.get("obvious_preprocess_mismatch_found") is True,
    }
    write_json(ROOT / "results/h1_exporter_repair_wrapper_report.json", payload)
    return payload


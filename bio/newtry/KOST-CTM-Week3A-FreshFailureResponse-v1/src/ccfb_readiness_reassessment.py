"""CCF-B readiness reassessment after Week2E/Week2F."""

from __future__ import annotations

from typing import Any

from . import ROOT, markdown_table, write_json, write_text


def run() -> dict[str, Any]:
    rows = [
        {
            "venue": "Computers & Security",
            "readiness_before_fresh_failure": "medium if fresh validation pending",
            "readiness_after_fresh_failure": "low-medium",
            "blocker": "first fresh validation failed; security diagnostics incomplete",
            "required_repair": "failure-aware framing or new passing fresh confirm plus trusted baseline",
            "whether_current_manuscript_can_be_submitted": False,
            "recommended_action": "possible only as failure-aware protected matcher study, not cross-dataset success paper",
        },
        {
            "venue": "Pattern Recognition",
            "readiness_before_fresh_failure": "medium-risk",
            "readiness_after_fresh_failure": "low",
            "blocker": "recognition generalization failed on FVC2002_DB1_A",
            "required_repair": "new domain-robust method and multi/fresh dataset validation",
            "whether_current_manuscript_can_be_submitted": False,
            "recommended_action": "delay until new confirm passes",
        },
        {
            "venue": "ACSAC",
            "readiness_before_fresh_failure": "backup",
            "readiness_after_fresh_failure": "low-medium",
            "blocker": "needs stronger threat model and honest fresh failure framing",
            "required_repair": "security threat model, trusted baselines, fresh/failure framing",
            "whether_current_manuscript_can_be_submitted": False,
            "recommended_action": "reframe as security failure-aware design if pursuing",
        },
        {
            "venue": "ESORICS",
            "readiness_before_fresh_failure": "backup",
            "readiness_after_fresh_failure": "low",
            "blocker": "formal/security contribution not strong enough with failed fresh validation",
            "required_repair": "stronger threat model, broader validation, clearer security claims",
            "whether_current_manuscript_can_be_submitted": False,
            "recommended_action": "delay or pivot substantially",
        },
        {
            "venue": "IEEE TIFS stretch",
            "readiness_before_fresh_failure": "stretch",
            "readiness_after_fresh_failure": "very low",
            "blocker": "fresh generalization and security validation not established",
            "required_repair": "new passing confirm, stronger baselines, broader threat/security analysis",
            "whether_current_manuscript_can_be_submitted": False,
            "recommended_action": "do not submit current state",
        },
    ]
    payload = {
        "current_manuscript_cross_dataset_success_submission_ready": False,
        "no_new_passing_fresh_validation": True,
        "venues": rows,
    }
    write_json(ROOT / "results/ccfb_readiness_reassessment.json", payload)
    table = markdown_table(
        ["venue", "readiness_after_failure", "blocker", "required_repair", "recommendation"],
        [[r["venue"], r["readiness_after_fresh_failure"], r["blocker"], r["required_repair"], r["recommended_action"]] for r in rows],
    )
    md = f"# CCF-B Readiness Reassessment\n\n{table}\n\nCurrent manuscript cannot be submitted as a cross-dataset validated success paper.\n"
    write_text(ROOT / "reports/ccfb_readiness_reassessment.md", md)
    return payload


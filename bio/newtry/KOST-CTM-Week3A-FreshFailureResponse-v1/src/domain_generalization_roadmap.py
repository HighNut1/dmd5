"""Domain-generalization roadmap without running experiments."""

from __future__ import annotations

from typing import Any

from . import ROOT, write_json, write_text


def run() -> dict[str, Any]:
    options = [
        {
            "id": "A",
            "name": "Upstream feature robustness",
            "priority": 1,
            "expected_benefit": "address root source-feature/domain shift",
            "risk": "requires new training and new candidate version",
            "data_needed": "development data only; new held-out confirm required",
            "can_use_DB1_diagnostic_information": True,
            "confirm_requirement": "reserved fresh dataset not observed during development",
        },
        {
            "id": "B",
            "name": "Preprocessing harmonization",
            "priority": 3,
            "expected_benefit": "reduce avoidable domain/preprocessing drift",
            "risk": "may not solve source separability",
            "data_needed": "preprocessing audits and development data",
            "can_use_DB1_diagnostic_information": True,
            "confirm_requirement": "confirm on reserved dataset",
        },
        {
            "id": "C",
            "name": "Active-overlap-aware KOST score",
            "priority": 2,
            "expected_benefit": "stabilize active-mask and low-overlap pair behavior",
            "risk": "new score/candidate must be pre-registered",
            "data_needed": "diagnostic/development scores only",
            "can_use_DB1_diagnostic_information": True,
            "confirm_requirement": "new held-out confirm after freeze",
        },
        {
            "id": "D",
            "name": "Threshold calibration robustness",
            "priority": 2,
            "expected_benefit": "reduce T11 over-conservative FRR under domain shift",
            "risk": "threshold work can easily become post-hoc tuning",
            "data_needed": "harder dev protocol; no DB1 final tuning for final claim",
            "can_use_DB1_diagnostic_information": True,
            "confirm_requirement": "pre-registered threshold policy and reserved confirm",
        },
        {
            "id": "E",
            "name": "Multi-dataset protocol",
            "priority": 1,
            "expected_benefit": "separate diagnostic development from confirm evidence",
            "risk": "data availability and protocol complexity",
            "data_needed": "observed diagnostic set plus reserved confirm set",
            "can_use_DB1_diagnostic_information": True,
            "confirm_requirement": "reserved fresh dataset before evaluation",
        },
        {
            "id": "F",
            "name": "Alternative protected matcher / backbone",
            "priority": 4,
            "expected_benefit": "fallback if upstream G2/OFG remains weak",
            "risk": "larger scope and new method identity",
            "data_needed": "new backbone training and full audit",
            "can_use_DB1_diagnostic_information": True,
            "confirm_requirement": "new frozen candidate plus new fresh confirm",
        },
    ]
    payload = {"options": options, "no_experiments_run": True, "recommended_priority_order": ["A", "E", "C", "D", "B", "F"]}
    write_json(ROOT / "results/domain_generalization_options.json", payload)
    md = "# Domain Generalization Roadmap\n\n"
    for opt in options:
        md += f"## {opt['id']}. {opt['name']}\n\n"
        md += f"- priority: {opt['priority']}\n"
        md += f"- expected benefit: {opt['expected_benefit']}\n"
        md += f"- risk: {opt['risk']}\n"
        md += f"- data needed: {opt['data_needed']}\n"
        md += f"- can use DB1 diagnostic information: {opt['can_use_DB1_diagnostic_information']}\n"
        md += f"- confirm requirement: {opt['confirm_requirement']}\n\n"
    write_text(ROOT / "roadmaps/domain_generalization_roadmap.md", md)
    return payload


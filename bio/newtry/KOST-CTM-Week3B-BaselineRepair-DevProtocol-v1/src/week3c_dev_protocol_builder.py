"""Prepare Week3C domain-generalization development protocol."""

from __future__ import annotations

from typing import Any

from . import ROOT, write_json, write_text


def run() -> dict[str, Any]:
    payload: dict[str, Any] = {
        "development_data_allowed": [
            "current-protocol data",
            "FVC2002_DB1_A diagnostic data",
        ],
        "excluded_data": ["FVC2002_DB2_A confirm set"],
        "candidate_development_themes": {
            "A": "upstream feature robustness",
            "B": "preprocessing harmonization",
            "C": "active-overlap-aware KOST scoring",
            "D": "threshold calibration robustness",
            "E": "multi-domain calibration",
            "F": "alternative backbone/local-region method",
        },
        "development_rules": [
            "DB1 final may be used only as diagnostic/development, not confirm.",
            "Any new candidate must be versioned separately.",
            "Any new threshold protocol must be pre-registered before DB2.",
            "DB2 must remain untouched.",
            "Success on DB1 is not a fresh success.",
        ],
        "output_requirements_for_week3c": [
            "candidate registry before dev eval",
            "DB1 dev metrics",
            "ablation",
            "security",
            "decision whether to freeze for DB2 confirm",
        ],
        "week3c_dev_protocol_ready": True,
        "db2_excluded": True,
        "no_experiment_run": True,
    }
    write_json(ROOT / "protocol_dev/week3c_domain_generalization_dev_protocol.json", payload)
    md = "# Week3C Domain-Generalization Development Protocol\n\n"
    md += "## Development Data Allowed\n\n" + "\n".join(f"- {x}" for x in payload["development_data_allowed"])
    md += "\n\n## Excluded\n\n- FVC2002_DB2_A\n\n## Candidate Themes\n\n"
    md += "\n".join(f"- {k}: {v}" for k, v in payload["candidate_development_themes"].items())
    md += "\n\n## Rules\n\n" + "\n".join(f"- {x}" for x in payload["development_rules"]) + "\n"
    write_text(ROOT / "reports/week3c_domain_generalization_dev_protocol.md", md)
    return payload


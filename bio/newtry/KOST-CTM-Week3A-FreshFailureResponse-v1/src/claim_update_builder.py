"""Claim updates after the first fresh validation failure."""

from __future__ import annotations

from typing import Any

from . import ROOT, write_json, write_text

RECOMMENDED = (
    "KOST-KG-H2-zNorm-T11 achieves current-protocol frozen diagnostic success, but the first "
    "pre-registered fresh validation on FVC2002_DB1_A did not meet the success criteria. We "
    "therefore treat FVC2002_DB1_A as diagnostic failure evidence and require a new externally "
    "frozen validation protocol before stronger generalization claims."
)


def run() -> dict[str, Any]:
    allowed = [
        "current-protocol frozen diagnostic success",
        "FVC2002_DB1_A fresh validation attempted under pre-registered protocol",
        "FVC2002_DB1_A fresh validation failed",
        "failure attributed to source-feature/domain shift plus threshold transfer",
        "KOST conversion preserves G2/KOST score geometry under current protocol",
        "key-gated storage contribution remains valid under current protocol",
        "fresh external validation remains required",
    ]
    forbidden = [
        "fresh validation pending",
        "fresh validation passed",
        "cross-dataset validation success",
        "deploy-ready",
        "production-ready",
        "formal security proof",
        "generalized across FVC2002",
        "FVC2002_DB1_A supports generalization",
    ]
    payload = {
        "allowed_claims": allowed,
        "forbidden_claims": forbidden,
        "recommended_wording": RECOMMENDED,
        "claim_status": {
            "current_protocol_claim": "allowed_with_diagnostic_caveat",
            "fresh_validation_claim": "failed_on_FVC2002_DB1_A",
            "deploy_claim_ready": False,
            "cross_dataset_generalization_claim_ready": False,
        },
    }
    write_json(ROOT / "results/claim_update_matrix.json", payload)
    md = "# Claim Update After Fresh Failure\n\n"
    md += "## Allowed\n\n" + "\n".join(f"- {x}" for x in allowed)
    md += "\n\n## Forbidden\n\n" + "\n".join(f"- {x}" for x in forbidden)
    md += f"\n\n## Recommended Wording\n\n{RECOMMENDED}\n"
    write_text(ROOT / "manuscript_updates/claim_update_after_fresh_failure.md", md)
    return payload


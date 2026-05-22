from __future__ import annotations

from typing import Any

from . import RESULTS_DIR, write_csv, write_json


def run() -> dict[str, Any]:
    rows = [
        {"claim": "achieves EER < 7% under current protocol", "allowed": True, "evidence": "reference EER 0.0642036125", "required caveat": "current protocol only", "wording recommendation": "KOST-KG-H2-zNorm-T11 achieves sub-7 reference EER under the current frozen protocol."},
        {"claim": "improves over H1 baseline", "allowed": True, "evidence": "0.064204 vs H1 0.072424", "required caveat": "current-protocol comparison", "wording recommendation": "Improves over the H1 baseline in current-protocol reference EER."},
        {"claim": "protected matcher", "allowed": True, "evidence": "key-gated storage, unknown/revocation/leakage checks", "required caveat": "not a formal security proof", "wording recommendation": "A protected matcher candidate with diagnostic security checks passed."},
        {"claim": "unknown-key pass", "allowed": True, "evidence": "strict reject FAR 0 and unknown_pass true", "required caveat": "strict reject relies on key/tag validation", "wording recommendation": "Unknown-key check passes under strict reject mode."},
        {"claim": "stolen-key sub7", "allowed": True, "evidence": "stolen EER 0.064204", "required caveat": "correct-key attacker model remains upper-bound risk", "wording recommendation": "Stolen-key reference EER remains sub-7."},
        {"claim": "revocation pass", "allowed": True, "evidence": "revocation 0.584914", "required caveat": "metric-based revocation audit", "wording recommendation": "Revocation audit passes under the project guardrail."},
        {"claim": "leakage improved", "allowed": True, "evidence": "no-key NN top1 0.033333 vs v1 1.0", "required caveat": "does not mean zero leakage; with-key invertibility remains", "wording recommendation": "No-key leakage is substantially improved."},
        {"claim": "threshold-transfer diagnostic pass", "allowed": True, "evidence": "FAR 0.072578, FRR 0.071429, balanced 0.072003", "required caveat": "diagnostic/frozen after observed final-reference results", "wording recommendation": "Frozen z-norm T11 threshold transfer passes diagnostically."},
        {"claim": "deploy-ready", "allowed": False, "evidence": "fresh protocol unavailable", "required caveat": "formal deploy claim not allowed", "wording recommendation": "Do not use; say fresh validation is required."},
        {"claim": "formal security proof", "allowed": False, "evidence": "audits only", "required caveat": "no formal proof", "wording recommendation": "Use diagnostic security audit, not proof."},
        {"claim": "validated on fresh held-out data", "allowed": False, "evidence": "fresh_protocol_available=false", "required caveat": "not yet available", "wording recommendation": "Future fresh held-out validation is required."},
        {"claim": "production-ready", "allowed": False, "evidence": "formal_deploy_claim_allowed=false", "required caveat": "no production claim", "wording recommendation": "Do not use."},
    ]
    payload = {
        "allowed_claims": [row for row in rows if row["allowed"]],
        "forbidden_claims": [row for row in rows if not row["allowed"]],
        "rows": rows,
    }
    write_csv(RESULTS_DIR / "final_claim_matrix.csv", rows)
    write_json(RESULTS_DIR / "final_claim_matrix.json", payload)
    return payload

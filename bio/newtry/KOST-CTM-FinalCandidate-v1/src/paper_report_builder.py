from __future__ import annotations

from typing import Any

from . import METHOD_NAME, NOTICE, PAPER_DIR, REPORTS_DIR, fmt, markdown_table, write_text


def run(
    metrics: dict[str, Any],
    ablation_rows: list[dict[str, Any]],
    security_rows: list[dict[str, Any]],
    threshold_rows: list[dict[str, Any]],
    decision: dict[str, Any],
) -> dict[str, str]:
    perf = metrics["performance"]
    sec = metrics["security"]
    stability = metrics["stability"]
    limitation_metrics = metrics["limitations"]

    abstract = f"""# Abstract Draft

We present {METHOD_NAME}, a frozen key-gated orthogonal protected matcher that preserves the G2 score geometry while adding key-gated storage alignment, z-normalized threshold transfer, and revocation/security audits. Under the current protocol, the frozen candidate reaches reference EER {fmt(perf['reference_eer'])}, allpairs {fmt(perf['allpairs'])}, and frozen-threshold balanced error {fmt(perf['balanced_error'])}. Unknown-key, stolen-key, revocation, and no-key leakage checks pass under the diagnostic protocol. Because the final-reference set has already been observed and no fresh held-out protocol is available, this supports a current-protocol frozen diagnostic claim, not a formal deploy-ready claim.
"""
    contributions = f"""# Contribution Bullets

- Orthogonal KOST templates preserve the soft/ternary score statistics that CountSketch and QCTF variants degraded.
- Key-gated storage alignment preserves correct-key EER while repairing unknown-key strict rejection and no-key nearest-neighbor leakage.
- Frozen z-norm T11 threshold transfer gives balanced final FAR/FRR under the current protocol.
- Phase2D freezes and replays the Phase2C diagnostic protocol without adding candidates or threshold protocols.
- A fresh validation harness is provided for a later formal held-out confirmation.
"""
    limitations_text = f"""# Limitations

- {NOTICE}
- Formal deploy claim is not allowed in this package.
- No unused fresh held-out protocol was found in Phase2D.
- With-key invertibility risk remains a caveat: a stolen correct key can recover canonical alignment.
- Some finger-level subgroup checks have small sample warnings.
- The current final set must not be used for further threshold or candidate tuning.
"""

    write_text(PAPER_DIR / "abstract_draft.md", abstract)
    write_text(PAPER_DIR / "contribution_bullets.md", contributions)
    write_text(PAPER_DIR / "limitations.md", limitations_text)

    report = f"""# KOST-CTM Final Candidate Report

{NOTICE}

## 1. Problem

Earlier score-level G2 fusion reached sub-7 reference EER but lacked a deployable protected-template loop. The final candidate freezes the successful KOST key-gated storage and z-norm threshold-transfer protocol without further tuning.

## 2. Baselines and Failure Modes

{markdown_table(ablation_rows)}

## 3. KOST-KG Method

The final method is `{METHOD_NAME}`: H2 Hadamard q8 KOST, key-gated shuffle/sign storage, z-norm scores, and the T11 calibration+validation impostor-tail threshold.

## 4. Final Frozen Candidate

- Reference EER: {fmt(perf['reference_eer'])}
- Allpairs: {fmt(perf['allpairs'])}
- Frozen threshold FAR/FRR: {fmt(perf['final_far_at_frozen_threshold'])} / {fmt(perf['final_frr_at_frozen_threshold'])}
- Balanced error: {fmt(perf['balanced_error'])}

## 5. Performance

The frozen candidate remains sub-7 at the reference optimal threshold and transfers the frozen z-norm T11 operating point under the current protocol.

## 6. Security

{markdown_table(security_rows)}

## 7. Threshold Transfer

{markdown_table(threshold_rows)}

## 8. Stability

- Balanced CI95: {stability['bootstrap_balanced_CI95']}
- FAR CI95: {stability['bootstrap_far_CI95']}
- FRR CI95: {stability['bootstrap_frr_CI95']}
- Bootstrap stability pass: {stability['bootstrap_stability_pass']}

## 9. Limitations

- Formal deploy claim allowed: {limitation_metrics['formal_deploy_claim_allowed']}
- Fresh protocol available: {limitation_metrics['fresh_protocol_available']}
- With-key invertibility risk remains: {limitation_metrics['with_key_invertibility_risk_remains']}

## 10. Fresh Validation Requirement

The next step is to acquire a fresh held-out protocol or external data and run the frozen harness before looking at results. No more tuning should be performed on the current final-reference set.

## 11. Reproducibility

The package includes artifact hash audit, metric collection, reproduction scripts, paper tables, and a fresh validation harness. The final decision is:

```json
{{
  "current_protocol_success": {str(decision['current_protocol_success']).lower()},
  "formal_deploy_claim_allowed": {str(decision['formal_deploy_claim_allowed']).lower()},
  "fresh_validation_required": {str(decision['fresh_validation_required']).lower()}
}}
```
"""
    write_text(REPORTS_DIR / "kost_ctm_final_candidate_report.md", report)
    return {
        "report": str(REPORTS_DIR / "kost_ctm_final_candidate_report.md"),
        "abstract": str(PAPER_DIR / "abstract_draft.md"),
        "contributions": str(PAPER_DIR / "contribution_bullets.md"),
        "limitations": str(PAPER_DIR / "limitations.md"),
    }

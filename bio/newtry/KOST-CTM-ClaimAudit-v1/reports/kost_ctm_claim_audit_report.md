# KOST-CTM ClaimAudit-v1 Report

## 1. Overall Readiness

- paper_ready: True
- deploy_claim_ready: false
- fresh_validation_required: true

## 2. Metric Consistency

- status: pass
- warnings: []
- failures: []

## 3. Claim Language Risks

- deploy-ready overclaim: False
- risky wording hits: 9

## 4. Security Claim Caveats

| caveat | present |
| --- | --- |
| with_key_invertibility_risk_remains | True |
| no_key_leakage_not_zero_leakage | True |
| strict_reject_key_tag_validation | True |
| formal_security_proof_not_provided | True |

## 5. Threshold Claim Caveats

| check | present |
| --- | --- |
| raw_dev_eer_failed | True |
| raw_t4_primary_failed_far_cap | True |
| znorm_t11_diagnostic_passed | True |
| phase2d_frozen_confirm | True |
| fresh_validation_caveat | True |

## 6. Reproduction Package

- scripts_exist: True
- write_safety: True
- no_retraining: True
- no_retuning: True

## 7. Paper Assets

- complete: True
- missing: []
- ready_for_manuscript_draft: True

## 8. Final Allowed Wording

| claim | wording |
| --- | --- |
| achieves EER < 7% under current protocol | KOST-KG-H2-zNorm-T11 achieves sub-7 reference EER under the current frozen protocol. |
| improves over H1 baseline | Improves over the H1 baseline in current-protocol reference EER. |
| protected matcher | A protected matcher candidate with diagnostic security checks passed. |
| unknown-key pass | Unknown-key check passes under strict reject mode. |
| stolen-key sub7 | Stolen-key reference EER remains sub-7. |
| revocation pass | Revocation audit passes under the project guardrail. |
| leakage improved | No-key leakage is substantially improved. |
| threshold-transfer diagnostic pass | Frozen z-norm T11 threshold transfer passes diagnostically. |

## 9. Final Forbidden Wording

| claim | replacement |
| --- | --- |
| deploy-ready | Do not use; say fresh validation is required. |
| formal security proof | Use diagnostic security audit, not proof. |
| validated on fresh held-out data | Future fresh held-out validation is required. |
| production-ready | Do not use. |

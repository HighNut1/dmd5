# Numbered Tables

## Table 1. Main performance

**Caption.** Table 1. Main current-protocol performance for the frozen KOST-KG-H2-zNorm-T11 candidate. The table reports copied final-candidate metrics only; no deployment-readiness claim is made, and fresh held-out validation remains required.

# Main Performance

| method | reference EER | allpairs | FAR@T11 | FRR@T11 | balanced | threshold |
| --- | --- | --- | --- | --- | --- | --- |
| KOST-KG-H2-zNorm-T11 | 0.0642036125 | 0.0901580460 | 0.0725779967 | 0.0714285714 | 0.0720032841 | -2.097459635896624 |

## Table 2. Security diagnostics

**Caption.** Table 2. Diagnostic security and leakage checks under the current protocol. Unknown-key success depends on strict key/tag rejection; leakage improvement is not zero leakage, and fresh validation remains required.

# Security Summary

| metric | H1 baseline | KOST v1 H2 | KOST-KG Phase2B | Final candidate | pass |
| --- | --- | --- | --- | --- | --- |
| unknown-key | 0.000008 | 0.438095 | pass=True, FAR=0.000000 | pass=True, FAR=0.000000 | True |
| stolen-key EER | 0.072424 reference baseline | 0.064204 | 0.064204 | 0.064204 | True |
| revocation | 0.409233 | 0.584914 | 0.584914 | 0.584914 | True |
| no-key NN top1 | not comparable | 1.000000 | 0.033333 | 0.033333 | True |
| allpairs | 0.091703 | 0.090158 | 0.090158 | 0.090158 | True |
| leakage flag | baseline protected-template guardrail | severe_leakage_warning | no_key_leakage_improved_with_key_invertibility_risk | no-key leakage improved; with-key invertibility caveat remains | True |

## Table 3. Threshold transfer

**Caption.** Table 3. Frozen diagnostic threshold-transfer history. zNorm/T11 is reported as a current-protocol frozen diagnostic pass, not as external validation; fresh held-out validation remains required.

# Threshold Transfer Summary

| protocol | score_variant | threshold_source | final FAR | final FRR | balanced | pass | primary/diagnostic/frozen |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Phase2B raw dev EER threshold | raw | dev EER | 0.000328 | 0.961905 | 0.316420 | false | baseline failure |
| Phase2C raw T4 primary | raw | dev impostor FAR=0.010 | 0.096880 | 0.052381 | 0.074631 | False | primary failed: FAR cap exceeded |
| Phase2C z_norm T11 diagnostic | z_norm | z_norm dev impostor FAR=0.010 | 0.072578 | 0.071429 | 0.072003 | True | diagnostic success, then frozen |
| Phase2D frozen z_norm T11 confirm | z_norm | unchanged Phase2C T11 | 0.072578 | 0.071429 | 0.072003 | True | frozen reproducibility confirm; no formal deploy claim |

## Table 4. Failure history / ablation

**Caption.** Table 4. Failure-driven ablation history. The table motivates the final orthogonal score-preserving and key-gated design under the current protocol; no deployment-readiness claim is made.

# Ablation and Failure History

| method | protected | EER | allpairs | security | threshold | decision |
| --- | --- | --- | --- | --- | --- | --- |
| H1 Final-D4 baseline | yes | 0.0724236453 | 0.0917025862 | baseline guardrails | existing deploy baseline | baseline |
| G2 score oracle | no | 0.0668308703 | 0.0910201149 | score-only, not protected | reference only | oracle upper bound |
| QCTF-SystemB best protected | yes | 0.0760262726 | 0.09163074712643678 | unknown-key failed | failed | stopped |
| KSP-CTM best protected | yes | 0.0717569787 | 0.09612068965517241 | not enough | failed | stopped |
| KOST v1 H2 | reference-protected | 0.0642036125 | 0.09015804597701149 | unknown/leakage failed | failed | advanced to key-gating |
| KOST Phase2B H2_KG | yes | 0.0642036125 | 0.090158046 | passed | failed | advanced to threshold refinement |
| KOST Phase2C/2D final H2_KG zNorm T11 | yes | 0.06420361247947455 | 0.09015804597701149 | passed | current-protocol frozen diagnostic pass | final frozen candidate; fresh validation required |

## Table 5. Claim matrix

**Caption.** Table 5. Claim-audit matrix used to keep manuscript language within the supported evidence. Rows marked false identify claims that require future evidence or should be avoided.

# Claim Matrix

| allowed | claim | evidence | required caveat | wording recommendation |
| --- | --- | --- | --- | --- |
| True | achieves EER < 7% under current protocol | reference EER 0.0642036125 | current protocol only | KOST-KG-H2-zNorm-T11 achieves sub-7 reference EER under the current frozen protocol. |
| True | improves over H1 baseline | 0.064204 vs H1 0.072424 | current-protocol comparison | Improves over the H1 baseline in current-protocol reference EER. |
| True | protected matcher | key-gated storage, unknown/revocation/leakage checks | not a formal security proof | A protected matcher candidate with diagnostic security checks passed. |
| True | unknown-key pass | strict reject FAR 0 and unknown_pass true | strict reject relies on key/tag validation | Unknown-key check passes under strict reject mode. |
| True | stolen-key sub7 | stolen EER 0.064204 | correct-key attacker model remains upper-bound risk | Stolen-key reference EER remains sub-7. |
| True | revocation pass | revocation 0.584914 | metric-based revocation audit | Revocation audit passes under the project guardrail. |
| True | leakage improved | no-key NN top1 0.033333 vs v1 1.0 | does not mean zero leakage; with-key invertibility remains | No-key leakage is substantially improved. |
| True | threshold-transfer diagnostic pass | FAR 0.072578, FRR 0.071429, balanced 0.072003 | diagnostic/frozen after observed final-reference results | Frozen z-norm T11 threshold transfer passes diagnostically. |
| False | deploy-ready | fresh protocol unavailable | formal deploy claim not allowed | Do not use; say fresh validation is required. |
| False | formal security proof | audits only | no formal proof | Use diagnostic security audit, not proof. |
| False | validated on fresh held-out data | fresh_protocol_available=false | not yet available | Future fresh held-out validation is required. |
| False | production-ready | formal_deploy_claim_allowed=false | no production claim | Do not use. |

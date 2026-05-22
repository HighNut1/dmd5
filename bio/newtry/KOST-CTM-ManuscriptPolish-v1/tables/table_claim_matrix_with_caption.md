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

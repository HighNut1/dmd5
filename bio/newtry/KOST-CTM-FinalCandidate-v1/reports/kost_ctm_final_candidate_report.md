# KOST-CTM Final Candidate Report

KOST-KG-H2-zNorm-T11 is the final frozen candidate under the current protocol. Because the final-reference set has already been observed and no fresh held-out protocol is available, this package supports a current-protocol frozen diagnostic claim, not a formal deploy-ready claim.

## 1. Problem

Earlier score-level G2 fusion reached sub-7 reference EER but lacked a deployable protected-template loop. The final candidate freezes the successful KOST key-gated storage and z-norm threshold-transfer protocol without further tuning.

## 2. Baselines and Failure Modes

| method | protected | EER | allpairs | security | threshold | decision |
| --- | --- | --- | --- | --- | --- | --- |
| H1 Final-D4 baseline | yes | 0.0724236453 | 0.0917025862 | baseline guardrails | existing deploy baseline | baseline |
| G2 score oracle | no | 0.0668308703 | 0.0910201149 | score-only, not protected | reference only | oracle upper bound |
| QCTF-SystemB best protected | yes | 0.0760262726 | 0.09163074712643678 | unknown-key failed | failed | stopped |
| KSP-CTM best protected | yes | 0.0717569787 | 0.09612068965517241 | not enough | failed | stopped |
| KOST v1 H2 | reference-protected | 0.0642036125 | 0.09015804597701149 | unknown/leakage failed | failed | advanced to key-gating |
| KOST Phase2B H2_KG | yes | 0.0642036125 | 0.090158046 | passed | failed | advanced to threshold refinement |
| KOST Phase2C/2D final H2_KG zNorm T11 | yes | 0.06420361247947455 | 0.09015804597701149 | passed | current-protocol frozen diagnostic pass | final frozen candidate; fresh validation required |

## 3. KOST-KG Method

The final method is `KOST-KG-H2-zNorm-T11`: H2 Hadamard q8 KOST, key-gated shuffle/sign storage, z-norm scores, and the T11 calibration+validation impostor-tail threshold.

## 4. Final Frozen Candidate

- Reference EER: 0.064204
- Allpairs: 0.090158
- Frozen threshold FAR/FRR: 0.072578 / 0.071429
- Balanced error: 0.072003

## 5. Performance

The frozen candidate remains sub-7 at the reference optimal threshold and transfers the frozen z-norm T11 operating point under the current protocol.

## 6. Security

| metric | H1 baseline | KOST v1 H2 | KOST-KG Phase2B | Final candidate | pass |
| --- | --- | --- | --- | --- | --- |
| unknown-key | 0.000008 | 0.438095 | pass=True, FAR=0.000000 | pass=True, FAR=0.000000 | True |
| stolen-key EER | 0.072424 reference baseline | 0.064204 | 0.064204 | 0.064204 | True |
| revocation | 0.409233 | 0.584914 | 0.584914 | 0.584914 | True |
| no-key NN top1 | not comparable | 1.000000 | 0.033333 | 0.033333 | True |
| allpairs | 0.091703 | 0.090158 | 0.090158 | 0.090158 | True |
| leakage flag | baseline protected-template guardrail | severe_leakage_warning | no_key_leakage_improved_with_key_invertibility_risk | no-key leakage improved; with-key invertibility caveat remains | True |

## 7. Threshold Transfer

| protocol | score_variant | threshold_source | final FAR | final FRR | balanced | pass | primary/diagnostic/frozen |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Phase2B raw dev EER threshold | raw | dev EER | 0.000328 | 0.961905 | 0.316420 | false | baseline failure |
| Phase2C raw T4 primary | raw | dev impostor FAR=0.010 | 0.096880 | 0.052381 | 0.074631 | False | primary failed: FAR cap exceeded |
| Phase2C z_norm T11 diagnostic | z_norm | z_norm dev impostor FAR=0.010 | 0.072578 | 0.071429 | 0.072003 | True | diagnostic success, then frozen |
| Phase2D frozen z_norm T11 confirm | z_norm | unchanged Phase2C T11 | 0.072578 | 0.071429 | 0.072003 | True | frozen reproducibility confirm; no formal deploy claim |

## 8. Stability

- Balanced CI95: [0.05478235859060806, 0.08991127681841966]
- FAR CI95: [0.06604219207241968, 0.07901661745575067]
- FRR CI95: [0.03754947037597486, 0.10715825123152707]
- Bootstrap stability pass: True

## 9. Limitations

- Formal deploy claim allowed: False
- Fresh protocol available: False
- With-key invertibility risk remains: True

## 10. Fresh Validation Requirement

The next step is to acquire a fresh held-out protocol or external data and run the frozen harness before looking at results. No more tuning should be performed on the current final-reference set.

## 11. Reproducibility

The package includes artifact hash audit, metric collection, reproduction scripts, paper tables, and a fresh validation harness. The final decision is:

```json
{
  "current_protocol_success": true,
  "formal_deploy_claim_allowed": false,
  "fresh_validation_required": true
}
```

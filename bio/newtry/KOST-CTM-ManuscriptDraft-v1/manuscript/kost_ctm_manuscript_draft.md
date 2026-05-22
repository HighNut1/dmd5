# KOST-KG: Key-Gated Orthogonal Score-Preserving Templates for Cancelable Fingerprint Authentication

## Abstract

We present KOST-KG-H2-zNorm-T11, a frozen key-gated orthogonal protected matcher that preserves the G2 score geometry while adding key-gated storage alignment, z-normalized threshold transfer, and revocation/security audits. Under the current protocol, the frozen candidate reaches reference EER 0.064204, allpairs 0.090158, and frozen-threshold balanced error 0.072003. Unknown-key, stolen-key, revocation, and no-key leakage checks pass under the diagnostic protocol. Because the final-reference set has already been observed and no fresh held-out protocol is available, this supports a current-protocol frozen diagnostic claim, not a formal deploy-ready claim.

This is a current-protocol frozen diagnostic success, not a formal deploy-ready claim; fresh held-out or externally frozen validation is required before deployment-oriented claims.

## 1. Introduction

Cancelable fingerprint authentication aims to preserve the utility of biometric matching while reducing the risk of exposing reusable biometric templates. Conventional accuracy-centered evaluation is insufficient: a system can improve equal-error rate (EER) while failing unknown-key behavior, revocation, leakage, or threshold transfer. This work therefore treats protected matching as a joint performance, security-diagnostic, and calibration problem.

We develop KOST-KG, a keyed orthogonal score-preserving template that retains the score geometry of a strong G2 score oracle while adding key-gated storage alignment, revocation support, leakage diagnostics, and a frozen threshold-transfer protocol. The final frozen candidate is KOST-KG-H2-zNorm-T11. Under the current protocol it achieves reference EER 0.0642036125, allpairs 0.0901580460, and a frozen-threshold balanced error of 0.0720032841.

The contributions are:

1. A score-preserving orthogonal template construction for the G2 soft/ternary sufficient statistics.
2. A key-gated storage wrapper that preserves correct-key scores while repairing unknown-key strict rejection and no-key nearest-neighbor leakage.
3. A frozen z-norm T11 impostor-tail threshold protocol that transfers under the current final-reference protocol.
4. A claim-hygiene package that explicitly separates current-protocol diagnostic success from formal deployment readiness.

## 2. Background and Problem Setting

The project starts from a 1024-dimensional prebinary fingerprint representation. Earlier Final-D4 / CTM baselines used selected dimensions and protected-template evaluation protocols, including unknown-key, stolen-key, revocation, leakage, and allpairs checks. A G2 score oracle later combined selected-dimension soft and ternary scores:

```text
score = 0.05 * g2_soft_b10_sel + 0.95 * g2_ternary_t02_sel
```

This oracle achieved sub-7 reference EER but was score-level only. The goal of KOST-KG is to package comparable score geometry into a cancelable protected matcher with explicit evaluation on:

- Reference EER and allpairs EER.
- Unknown-key behavior.
- Stolen-key behavior.
- Revocation and unlinkability diagnostics.
- No-key leakage and nearest-neighbor identification.
- Frozen threshold transfer from development data to the final-reference protocol.

The final-reference set is used only for reporting the frozen protocol result in this manuscript draft. It is not used for new candidate or threshold selection.

## 3. Failure-driven Development

The final method emerged from a sequence of controlled failures:

- H1-start threshold-aware distillation was stopped because improvements were tiny, paired-delta evidence failed, and score-distribution gains were not meaningful.
- QCTF-SystemB reproduced the G2 score oracle but protected quantization lost the score geometry; the best protected variant stayed around EER 0.076.
- KSP-CTM with CountSketch partially preserved scores but even float sketching damaged tail ranking enough to miss sub-7.
- KOST v1 used orthogonal transforms to preserve inner products and reached sub-7, but unknown-key, leakage, and threshold transfer failed.
- Phase2B added key-gated storage alignment, preserving correct-key scores and repairing unknown-key strict rejection and no-key leakage.
- Phase2C/2D froze the H2/z-norm/T11 protocol and confirmed threshold transfer diagnostically under the current protocol.

## 4. Method

### 4.1 G2 Score Sufficient Statistics

For each selected prebinary vector `z`, KOST-KG uses the same sufficient statistics as the G2 oracle:

```text
u = tanh(10z)
active = I(|z| >= 0.02)
t = sign(z) * active
a = active
```

The soft component depends on the inner product of `u`; the ternary component depends on the active signed vector `t` normalized by active overlap `a`.

### 4.2 Orthogonal Score-preserving Template

The H2 candidate applies a keyed Hadamard orthogonal transform to the selected vectors and stores q8 transformed components. Orthogonality preserves the correct-key inner products used by the soft and ternary score.

### 4.3 Key-gated Storage

The canonical KOST vector `y` is stored through a salt/key-conditioned alignment:

```text
stored = P_salt,key D_salt,key y
```

The permutation and sign mask are not stored in plaintext. Correct-key access reconstructs canonical alignment; wrong-key or no-key access is either rejected or left unaligned.

### 4.4 Correct-key Matcher

With correct key/tag validation, the matcher unwraps enrollment and probe templates and computes:

```text
soft_dist = (1 - <y_u^e, y_u^p> / G) / 2
ternary_dist = (1 - <y_t^e, y_t^p> / <y_a^e, y_a^p>) / 2
score = 0.05 * soft_dist + 0.95 * ternary_dist
```

Lower scores indicate more genuine pairs.

### 4.5 zNorm Cohort Normalization

The final score variant is enrollment-side z-norm using the frozen calibration+validation cohort. The normalized score is:

```text
score_norm = (score - median_enroll_cohort) / IQR_enroll_cohort
```

No final-reference labels are used to fit the cohort.

### 4.6 T11 Impostor-tail Threshold

T11 sets the z-norm threshold from the development impostor tail at target FAR 0.010. The frozen threshold is:

```text
threshold = -2.097459635896624
```

## 5. Evaluation Protocol

All numbers in this draft are copied from the frozen FinalCandidate-v1 and ClaimAudit-v1 packages. No new experiment, candidate, score variant, or threshold protocol is introduced here.

The evaluation separates:

- Reference optimal-threshold EER.
- Allpairs EER guardrail.
- Frozen-threshold FAR, FRR, balanced error, and FAR/FRR gap.
- Unknown-key strict reject diagnostics.
- Stolen-key EER.
- Revocation and linkability diagnostics.
- No-key leakage and nearest-neighbor identification.
- Bootstrap and subgroup stability.

The final-reference protocol has already been observed during method development. Therefore the result is a current-protocol frozen diagnostic success and must not be presented as validation on fresh held-out data.

## 6. Results

The final frozen candidate, KOST-KG-H2-zNorm-T11, achieves reference EER 0.0642036125 and allpairs 0.0901580460. At the frozen T11 z-norm threshold, it reports final FAR 0.0725779967, final FRR 0.0714285714, and balanced error 0.0720032841.

### Main Performance

| method | reference EER | allpairs | FAR@T11 | FRR@T11 | balanced | threshold |
| --- | --- | --- | --- | --- | --- | --- |
| KOST-KG-H2-zNorm-T11 | 0.0642036125 | 0.0901580460 | 0.0725779967 | 0.0714285714 | 0.0720032841 | -2.097459635896624 |

### Security and Threshold Summaries

| metric | H1 baseline | KOST v1 H2 | KOST-KG Phase2B | Final candidate | pass |
| --- | --- | --- | --- | --- | --- |
| unknown-key | 0.000008 | 0.438095 | pass=True, FAR=0.000000 | pass=True, FAR=0.000000 | True |
| stolen-key EER | 0.072424 reference baseline | 0.064204 | 0.064204 | 0.064204 | True |
| revocation | 0.409233 | 0.584914 | 0.584914 | 0.584914 | True |
| no-key NN top1 | not comparable | 1.000000 | 0.033333 | 0.033333 | True |
| allpairs | 0.091703 | 0.090158 | 0.090158 | 0.090158 | True |
| leakage flag | baseline protected-template guardrail | severe_leakage_warning | no_key_leakage_improved_with_key_invertibility_risk | no-key leakage improved; with-key invertibility caveat remains | True |

| protocol | score_variant | threshold_source | final FAR | final FRR | balanced | pass | primary/diagnostic/frozen |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Phase2B raw dev EER threshold | raw | dev EER | 0.000328 | 0.961905 | 0.316420 | false | baseline failure |
| Phase2C raw T4 primary | raw | dev impostor FAR=0.010 | 0.096880 | 0.052381 | 0.074631 | False | primary failed: FAR cap exceeded |
| Phase2C z_norm T11 diagnostic | z_norm | z_norm dev impostor FAR=0.010 | 0.072578 | 0.071429 | 0.072003 | True | diagnostic success, then frozen |
| Phase2D frozen z_norm T11 confirm | z_norm | unchanged Phase2C T11 | 0.072578 | 0.071429 | 0.072003 | True | frozen reproducibility confirm; no formal deploy claim |

### Ablation History

| method | protected | EER | allpairs | security | threshold | decision |
| --- | --- | --- | --- | --- | --- | --- |
| H1 Final-D4 baseline | yes | 0.0724236453 | 0.0917025862 | baseline guardrails | existing deploy baseline | baseline |
| G2 score oracle | no | 0.0668308703 | 0.0910201149 | score-only, not protected | reference only | oracle upper bound |
| QCTF-SystemB best protected | yes | 0.0760262726 | 0.09163074712643678 | unknown-key failed | failed | stopped |
| KSP-CTM best protected | yes | 0.0717569787 | 0.09612068965517241 | not enough | failed | stopped |
| KOST v1 H2 | reference-protected | 0.0642036125 | 0.09015804597701149 | unknown/leakage failed | failed | advanced to key-gating |
| KOST Phase2B H2_KG | yes | 0.0642036125 | 0.090158046 | passed | failed | advanced to threshold refinement |
| KOST Phase2C/2D final H2_KG zNorm T11 | yes | 0.06420361247947455 | 0.09015804597701149 | passed | current-protocol frozen diagnostic pass | final frozen candidate; fresh validation required |

The ablation trajectory shows that direct protected quantization and CountSketch-style projection were insufficient, while orthogonal score preservation plus key-gated storage and z-norm thresholding produced the final current-protocol result.

### Stability

Phase2D reports bootstrap balanced CI95 [0.054782, 0.089911], FAR CI95 [0.066042, 0.079017], and FRR CI95 [0.037549, 0.107158]. Bootstrap stability passed. Subgroup results include small-sample warnings for finger-level groups.

## 7. Security and Leakage Analysis

The final candidate passes the project diagnostic security checks:

- unknown-key pass: true
- stolen-key sub7: true
- revocation pass: true
- leakage improved: true
- no-key NN top1: 0.033333

These claims require careful caveats. The unknown-key result is evaluated under strict key/tag validation; it depends on rejecting templates when validation fails. It should not be read as a proof that arbitrary numeric wrong-key scores are always safe without key/tag validation.

No-key leakage is substantially improved, but this does not mean zero leakage. With-key invertibility risk remains: a stolen correct key can recover canonical alignment. Revocation is a diagnostic metric and not a formal security proof.

## 8. Threshold Transfer

Threshold transfer was the final blocker after key-gated storage repaired unknown-key and leakage behavior.

The raw development EER threshold failed badly, producing final FAR 0.000328 and FRR 0.961905. The Phase2C primary raw T4 impostor-tail protocol improved balance but failed the FAR cap: FAR 0.096880, FRR 0.052381, balanced error 0.074631.

The diagnostic z-norm T11 protocol passed and was frozen for Phase2D. In the frozen confirm run, T11 produced final FAR 0.0725779967, FRR 0.0714285714, balanced error 0.0720032841, and FAR/FRR gap 0.001149.

Because this protocol was frozen after an observed diagnostic success, the result is a current-protocol diagnostic transfer result. A formal threshold claim requires fresh held-out or externally frozen validation before viewing results.

## 9. Limitations

- KOST-KG-H2-zNorm-T11 is the final frozen candidate under the current protocol. Because the final-reference set has already been observed and no fresh held-out protocol is available, this package supports a current-protocol frozen diagnostic claim, not a formal deploy-ready claim.
- Formal deploy claim is not allowed in this package.
- No unused fresh held-out protocol was found in Phase2D.
- With-key invertibility risk remains a caveat: a stolen correct key can recover canonical alignment.
- Some finger-level subgroup checks have small sample warnings.
- The current final set must not be used for further threshold or candidate tuning.

## Additional validation and security caveats

1. The unknown-key pass is evaluated under a strict key/tag validation mode. This result depends on the key-gated matcher rejecting templates when key/tag validation fails; it should not be interpreted as a proof that arbitrary numeric wrong-key scores are always safe without key/tag validation.

2. Fresh external validation is required before any formal deployment claim. The current result is a current-protocol frozen diagnostic success, and the final-reference protocol has already been observed during method development. A formal deployment claim requires a fresh held-out dataset or an externally frozen validation protocol before viewing results.

Additional manuscript interpretation:

- The final-reference protocol has already been observed.
- No fresh held-out protocol is currently available.
- Formal deployment claims are not allowed from this package.
- Fresh external validation is required.
- Strict reject depends on key/tag validation.
- With-key invertibility risk remains.
- Subgroup stability contains small-sample warnings.
- The current result should be described as current-protocol frozen diagnostic success only.

## 10. Conclusion

KOST-KG-H2-zNorm-T11 is the final paper-ready current-protocol candidate. It reaches sub-7 reference EER, preserves allpairs guardrails, passes diagnostic unknown-key, stolen-key, revocation, leakage, and threshold-transfer checks, and has passed ClaimAudit after explicit caveat repair.

The correct next step is not further tuning on the current final-reference protocol. The next step is fresh held-out or externally frozen validation using the provided frozen harness. Only after such validation could a formal deployment-oriented claim be considered.

## Citation Placeholders

- [Template protection / cancelable biometrics]
- [Fingerprint template security and revocation]
- [Orthogonal transforms and score-preserving embeddings]
- [Cohort normalization and score calibration]
- [Biometric system security evaluation protocols]

These placeholders should be replaced manually with domain-appropriate references before submission.

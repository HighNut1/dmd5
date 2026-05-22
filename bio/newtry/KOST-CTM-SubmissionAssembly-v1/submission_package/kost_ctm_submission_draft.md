# KOST-KG: Key-Gated Orthogonal Score-Preserving Templates for Cancelable Fingerprint Authentication

## Abstract

We present KOST-KG-H2-zNorm-T11, a key-gated orthogonal score-preserving template for cancelable fingerprint authentication. The method converts a 1024-dimensional FingerprintHashNet prebinary representation into G2 soft and ternary sufficient statistics, applies a keyed Hadamard orthogonal transform to preserve correct-key score geometry, and stores the transformed template behind salt/key-conditioned permutation and sign alignment. Under the current frozen protocol, the candidate reports reference EER 0.0642036125, allpairs EER 0.0901580460, final FAR 0.0725779967, final FRR 0.0714285714, and balanced error 0.0720032841 at the frozen T11 threshold -2.097459635896624. Diagnostic security checks report unknown-key success under strict key/tag rejection, stolen-key sub-7 reference EER, revocation pass, improved no-key leakage, and no-key NN top1 0.033333. These findings support a current-protocol frozen diagnostic success only. Fresh held-out validation required before any deployment-oriented or externally validated claim.

## 1. Introduction

Fingerprint authentication systems must balance recognition accuracy with template protection. A raw biometric representation is not safely replaceable after disclosure, so a protected matcher should support cancelability, revocation, unlinkability diagnostics, and bounded leakage while preserving enough discriminative structure for accurate matching. Optimizing only reference EER is therefore incomplete: a method can improve accuracy while failing unknown-key behavior, no-key leakage, revocation, or threshold transfer.

This work studies that joint problem through a failure-driven template-protection pipeline. The final candidate, KOST-KG-H2-zNorm-T11, is a key-gated orthogonal score-preserving template. It is designed to keep the G2 score geometry available to the correct-key matcher while preventing no-key or wrong-key access from inheriting the same canonical alignment. The current package is deliberately claim-safe: it treats the result as a current-protocol frozen diagnostic success and keeps fresh held-out validation as a required next step.

The main contributions are:

1. A score-preserving protected-template construction that applies a keyed Hadamard orthogonal map to G2 soft and ternary sufficient statistics.
2. A key-gated storage wrapper that uses salt/key-conditioned permutation and sign alignment to support strict key/tag rejection and revocation diagnostics.
3. A frozen zNorm/T11 threshold-transfer setting that balances current-protocol final FAR and FRR without using the final-reference labels for new tuning.
4. A claim-audited reporting package that separates current-protocol diagnostic evidence from future fresh-validation evidence.

## 2. Background and Problem Setting

The system begins with a FingerprintHashNet 1024-dimensional prebinary vector. Earlier Final-D4 / CTM baselines and later G2 oracle experiments showed that selected soft and ternary statistics can support strong fingerprint matching. The G2 score oracle combined selected-dimension soft and ternary distances:

```text
score = 0.05 * g2_soft_b10_sel + 0.95 * g2_ternary_t02_sel
```

The protection objective is to convert this score-level behavior into a cancelable matcher. The required diagnostic surface includes reference EER, allpairs EER, unknown-key behavior, stolen-key behavior, revocation, no-key leakage, nearest-neighbor identification, and frozen threshold transfer. The final-reference results are reported only for the frozen protocol; they are not used here to introduce a new candidate, a new score variant, or a new threshold protocol.

## 3. Failure-driven Development

The final method is motivated by a sequence of negative results. H1-start threshold-aware distillation was stopped because paired-delta and distribution evidence did not justify further development. QCTF protected quantization reproduced useful score-level signals but lost too much protected-template geometry. KSP CountSketch variants partially preserved score behavior but damaged tail ranking and allpairs behavior. KOST v1 then used orthogonal transforms to preserve inner products and achieved sub-7 reference EER, but it still failed unknown-key, no-key leakage, and threshold-transfer diagnostics.

The final candidate adds the key-gated wrapper and frozen score normalization. Phase2B key-gated storage repaired the unknown-key strict-rejection and no-key leakage diagnostics while preserving correct-key score geometry. Phase2C/2D then fixed the diagnostic threshold-transfer failure by freezing enrollment-side zNorm and the T11 impostor-tail threshold.

## 4. Method

### 4.1 G2 Score Sufficient Statistics

Given a selected prebinary vector `z`, the matcher computes:

```text
u = tanh(10z)
active = I(|z| >= 0.02)
t = sign(z) * active
a = active
```

The continuous component `u` supports the soft distance, while the active signed vector `t` and active mask `a` support the ternary distance. These are the score-sufficient components that KOST-KG protects.

### 4.2 Orthogonal Score-preserving Template

The H2 candidate applies a keyed Hadamard orthogonal transform to the G2 sufficient statistics and stores q8 transformed components:

```text
y_u = R_key u
y_t = R_key t
y_a = R_key a
```

Because orthogonal transforms preserve inner products under correct-key alignment, the protected matcher retains the score geometry needed by the soft and ternary distances.

### 4.3 Key-gated Storage

The canonical KOST vector `y` is stored through salt/key-conditioned alignment:

```text
stored = P_salt,key D_salt,key y
```

The permutation and sign mask are not stored in plaintext. Correct key/tag validation is required before unwrapping enrollment and probe templates into common canonical alignment. Wrong-key or no-key access is handled as a strict key/tag rejection diagnostic or remains unaligned.

### 4.4 Correct-key Matcher

After correct-key unwrap, the matcher computes:

```text
soft_dist = (1 - <y_u^e, y_u^p> / G) / 2
ternary_dist = (1 - <y_t^e, y_t^p> / <y_a^e, y_a^p>) / 2
score = 0.05 * soft_dist + 0.95 * ternary_dist
```

Lower scores indicate stronger genuine-pair evidence.

### 4.5 zNorm Cohort Normalization

The final score variant uses enrollment-side zNorm with the frozen calibration+validation cohort:

```text
score_norm = (score - median_enroll_cohort) / IQR_enroll_cohort
```

No final-reference labels are used to fit this cohort in the manuscript-polish package.

### 4.6 T11 Impostor-tail Threshold

T11 uses the development impostor tail at target FAR 0.010. The frozen threshold is:

```text
threshold = -2.097459635896624
```

The threshold result is a frozen diagnostic threshold-transfer pass under the current protocol; fresh held-out validation required before broader threshold-generalization claims.

# Figure Placeholders

## [Figure 1: Pipeline overview]

Caption draft: KOST-KG pipeline: image -> prebinary z -> u/t/a -> Hadamard q8 KOST -> key-gated storage -> correct-key unwrap -> zNorm/T11.

Claim caveat: current-protocol frozen diagnostic evidence only; fresh held-out validation remains required.

## [Figure 2: Failure-driven development]

Caption draft: Timeline from H1 and G2 oracle through QCTF, KSP, KOST v1, Phase2B, and final KOST-KG-H2-zNorm-T11.

Claim caveat: current-protocol frozen diagnostic evidence only; fresh held-out validation remains required.

## [Figure 3: Score geometry preservation]

Caption draft: Conceptual comparison showing QCTF signal loss, KSP geometry loss, and KOST orthogonal score preservation.

Claim caveat: current-protocol frozen diagnostic evidence only; fresh held-out validation remains required.

## [Figure 4: Key-gated security transition]

Caption draft: Transition from KOST v1 unknown/leakage failure to key-gated strict key/tag rejection and leakage-improvement diagnostics.

Claim caveat: current-protocol frozen diagnostic evidence only; fresh held-out validation remains required.

## [Figure 5: Threshold transfer]

Caption draft: Raw dev EER failure, raw T4 near miss, and zNorm T11 frozen current-protocol confirmation.

Claim caveat: current-protocol frozen diagnostic evidence only; fresh held-out validation remains required.


## 5. Evaluation Protocol

All values in this polished manuscript are copied from ManuscriptDraft-v1, FinalCandidate-v1, and ClaimAudit-v1. This package does not run experiments, train models, add candidates, or introduce threshold protocols. The final-reference set is not used for new tuning or selection in this package.

The reported metrics include reference EER, allpairs EER, final FAR, final FRR, balanced error, FAR/FRR gap, unknown-key strict key/tag rejection diagnostics, stolen-key EER, revocation diagnostics, no-key leakage, nearest-neighbor identification, bootstrap stability, and subgroup warnings. The results should be read as current-protocol frozen diagnostics because the final-reference protocol has already been observed.

## 6. Results

The frozen candidate KOST-KG-H2-zNorm-T11 reports reference EER 0.0642036125 and allpairs EER 0.0901580460. At the frozen T11 zNorm threshold, it reports final FAR 0.0725779967, final FRR 0.0714285714, and balanced error 0.0720032841. The no-key NN top1 leakage diagnostic is 0.033333. These values are unchanged from the final candidate package.

### Main Performance

The main table should report reference EER, allpairs EER, final FAR, final FRR, balanced error, and the frozen threshold under the current protocol.

### Security Diagnostics

The security table should be interpreted diagnostically. Unknown-key success depends on strict key/tag rejection; leakage improvement does not imply zero leakage; stolen-key and with-key cases remain important caveats because correct-key access can recover canonical alignment.

### Threshold Transfer

Raw thresholding failed to transfer cleanly. The zNorm/T11 setting gives the frozen diagnostic threshold-transfer pass under the current protocol. Fresh held-out validation required before presenting threshold transfer as externally validated.

### Ablation and Failure History

The ablation history supports the central design claim: direct protected quantization and CountSketch-style sketches lost too much score geometry, while orthogonal score preservation plus key-gated storage and frozen zNorm/T11 thresholding produced the final current-protocol diagnostic result.

### Table References For Final Layout

- Table 1: Main performance.
- Table 2: Security diagnostics.
- Table 3: Threshold transfer.
- Table 4: Failure history / ablation.
- Table 5: Claim matrix.


## 7. Security and Leakage Analysis

The diagnostic security surface is intentionally limited. Unknown-key success is evaluated under strict key/tag rejection. No-key leakage is improved, with no-key NN top1 0.033333, but this is not zero leakage. With-key invertibility risk remains because a stolen correct key can recover canonical alignment. Revocation is measured as a project diagnostic rather than a cryptographic proof.

## 8. Threshold Transfer

Threshold transfer was the last major blocker. The raw development EER threshold produced an imbalanced final result, and the raw T4 impostor-tail setting still exceeded the desired FAR behavior. The frozen zNorm/T11 setting reports final FAR 0.0725779967, final FRR 0.0714285714, balanced error 0.0720032841, and threshold -2.097459635896624 in the Phase2D confirmation. This is a frozen current-protocol diagnostic threshold-transfer result, not an external validation result.

## 9. Limitations

The final-reference protocol has already been observed, and no fresh held-out protocol is available in the current package. Fresh held-out validation required before deployment-oriented or externally validated claims. Strict key/tag rejection is required for the unknown-key diagnostic. With-key invertibility risk remains. Revocation and unlinkability are diagnostic metrics, not cryptographic guarantees. Some subgroup analyses have small-sample warnings. The current final set must not be used for further candidate or threshold tuning.

## 10. Conclusion

KOST-KG-H2-zNorm-T11 is a paper-ready current-protocol candidate for a key-gated orthogonal score-preserving template. It achieves sub-7 reference EER under the current protocol, preserves the allpairs guardrail, and passes diagnostic unknown-key, stolen-key, revocation, leakage-improvement, and frozen threshold-transfer checks with explicit caveats. The recommended next step is fresh held-out or externally frozen validation using the frozen harness, followed by venue-specific editing and real citation insertion.

### Citation TODO Markers

No real citation is fabricated here. Replace these markers manually before submission.

- Introduction: [CITATION TODO] Cancelable biometrics; biometric template protection; template leakage risk.
- Background and Problem Setting: [CITATION TODO] Fingerprint benchmarks/FVC; EER, FAR, FRR evaluation; biometric threat models.
- Failure-driven Development: [CITATION TODO] Prior random projection, BioHashing, protected quantization, and sketching/template-protection work.
- Method: [CITATION TODO] Orthogonal transforms, score-preserving embeddings, cohort normalization / z-norm.
- Evaluation Protocol: [CITATION TODO] Biometric verification metrics and threshold-transfer practice.
- Security and Leakage Analysis: [CITATION TODO] Unlinkability metrics, template inversion/leakage risk, unknown-key/stolen-key threat models.
- Limitations: [CITATION TODO] Deployment and validation caveats in biometric security evaluation.

## Submission Notes

- Fresh held-out validation required before deployment-oriented claims.
- Unknown-key diagnostics assume strict key/tag rejection.
- Do not claim deploy-ready status.

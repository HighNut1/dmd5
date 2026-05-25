# Manuscript Fresh-Failure Update

## Required Update

Fresh validation on FVC2002_DB1_A was attempted under the pre-registered frozen Week2 protocol. The protocol used a finger-disjoint calibration / validation / final split and did not use the final split for zNorm fitting, threshold selection, candidate selection, or any post-hoc tuning.

The frozen KOST-KG-H2-zNorm-T11 method did not meet the primary fresh-validation success criteria. Its fresh reference EER was 0.12410285027472528, and the T11 operating point produced FAR=0.017007211538461537 and FRR=0.5142857142857142 with balanced error=0.2656464629120879.

The H1 fresh baseline is unavailable because the H1 old-protocol replay gate failed. The G2 score-oracle row should be reported only as diagnostic because raw G2 oracle exact replay remains caveated. The current-protocol result remains valid as a current-protocol diagnostic result, but it is not cross-dataset validated by this fresh run.

## Claim-Safe Wording

Use: "Under the pre-registered FVC2002_DB1_A fresh validation protocol, the frozen method failed the primary success criteria, mainly due to source-score overlap and threshold-transfer failure."

Use: "The previous 6.42% EER result should be interpreted as a current-protocol frozen diagnostic result."

## Forbidden Wording

- fresh validation supports generalization
- deploy-ready
- production-ready
- external validation passed
- formal security proof
- no further validation needed

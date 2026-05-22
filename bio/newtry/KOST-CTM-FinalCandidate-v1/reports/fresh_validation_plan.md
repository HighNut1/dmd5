# Fresh Validation Plan

KOST-KG-H2-zNorm-T11 is the final frozen candidate under the current protocol. Because the final-reference set has already been observed and no fresh held-out protocol is available, this package supports a current-protocol frozen diagnostic claim, not a formal deploy-ready claim.

Formal deployment needs fresh held-out evidence. The current final-reference set has already been observed during Phase2C/2D, so it must not be used for additional tuning.

## Required Inputs

- Fresh train/calibration/validation/final split definitions.
- G2/H2 prebinary embeddings compatible with the frozen H2 KOST transform.
- Pair tables for the fresh protocol.
- Key files and selected dimensions.

## Frozen Procedure

1. Build `H2_KG_shuffle_q8` templates.
2. Fit z-norm cohort statistics on fresh train/calibration/validation only.
3. Set T11 threshold from fresh calibration+validation impostor FAR=0.010.
4. Evaluate the untouched fresh final split once.
5. Report threshold transfer, unknown-key, stolen-key, revocation, leakage, allpairs, bootstrap, and subgroup metrics.

No candidate/protocol search is allowed in this harness.

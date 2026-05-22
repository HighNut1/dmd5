# Limitations

- KOST-KG-H2-zNorm-T11 is the final frozen candidate under the current protocol. Because the final-reference set has already been observed and no fresh held-out protocol is available, this package supports a current-protocol frozen diagnostic claim, not a formal deploy-ready claim.
- Formal deploy claim is not allowed in this package.
- No unused fresh held-out protocol was found in Phase2D.
- With-key invertibility risk remains a caveat: a stolen correct key can recover canonical alignment.
- Some finger-level subgroup checks have small sample warnings.
- The current final set must not be used for further threshold or candidate tuning.

## Additional validation and security caveats

1. The unknown-key pass is evaluated under a strict key/tag validation mode. This result depends on the key-gated matcher rejecting templates when key/tag validation fails; it should not be interpreted as a proof that arbitrary numeric wrong-key scores are always safe without key/tag validation.

2. Fresh external validation is required before any formal deployment claim. The current result is a current-protocol frozen diagnostic success, and the final-reference protocol has already been observed during method development. A formal deployment claim requires a fresh held-out dataset or an externally frozen validation protocol before viewing results.

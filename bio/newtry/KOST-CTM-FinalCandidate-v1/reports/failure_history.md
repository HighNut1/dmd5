# Failure History

KOST-KG-H2-zNorm-T11 is the final frozen candidate under the current protocol. Because the final-reference set has already been observed and no fresh held-out protocol is available, this package supports a current-protocol frozen diagnostic claim, not a formal deploy-ready claim.

| stage | finding | decision |
| --- | --- | --- |
| H1 distill | Improvement was tiny; paired_delta_pass=false; score_distribution_pass=false. | Stop Phase1B. |
| QCTF-SystemB | G2 oracle was sub-7, but protected quantization lost score geometry; best protected was around 0.076. | Stop V1-V5 small fixes. |
| KSP-CTM | CountSketch float already lost oracle tail ranking; best protected around 0.071756. | Stop CountSketch direction. |
| KOST v1 | Orthogonal transform preserved score geometry and reached sub-7, but unknown-key, leakage, and threshold transfer failed. | Add key-gated storage. |
| Phase2B | Key-gated storage fixed unknown-key and no-key leakage while preserving H2 scores. | Threshold remained blocker. |
| Phase2C/2D | z_norm T11 transferred threshold and was frozen/confirmed under the current protocol. | Package final candidate; require fresh validation. |

The trajectory matters: the final candidate is not the result of continuing to tune the final set. It is a frozen packaging of the already confirmed H2 key-gated z-norm T11 protocol, and it still requires fresh held-out validation for any formal deploy claim.

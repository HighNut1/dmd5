# Threshold Summary

KOST-KG-H2-zNorm-T11 is the final frozen candidate under the current protocol. Because the final-reference set has already been observed and no fresh held-out protocol is available, this package supports a current-protocol frozen diagnostic claim, not a formal deploy-ready claim.

| protocol | score_variant | threshold_source | final FAR | final FRR | balanced | pass | primary/diagnostic/frozen |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Phase2B raw dev EER threshold | raw | dev EER | 0.000328 | 0.961905 | 0.316420 | false | baseline failure |
| Phase2C raw T4 primary | raw | dev impostor FAR=0.010 | 0.096880 | 0.052381 | 0.074631 | False | primary failed: FAR cap exceeded |
| Phase2C z_norm T11 diagnostic | z_norm | z_norm dev impostor FAR=0.010 | 0.072578 | 0.071429 | 0.072003 | True | diagnostic success, then frozen |
| Phase2D frozen z_norm T11 confirm | z_norm | unchanged Phase2C T11 | 0.072578 | 0.071429 | 0.072003 | True | frozen reproducibility confirm; no formal deploy claim |

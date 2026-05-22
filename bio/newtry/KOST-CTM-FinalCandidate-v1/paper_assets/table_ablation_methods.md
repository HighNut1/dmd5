# Ablation Summary

KOST-KG-H2-zNorm-T11 is the final frozen candidate under the current protocol. Because the final-reference set has already been observed and no fresh held-out protocol is available, this package supports a current-protocol frozen diagnostic claim, not a formal deploy-ready claim.

| method | protected | EER | allpairs | security | threshold | decision |
| --- | --- | --- | --- | --- | --- | --- |
| H1 Final-D4 baseline | yes | 0.072424 | 0.091703 | baseline guardrails | existing deploy baseline | baseline |
| G2 score oracle | no | 0.066831 | 0.091020 | score-only, not protected | reference only | oracle upper bound |
| QCTF-SystemB best protected | yes | 0.076026 | 0.091631 | unknown-key failed | failed | stopped |
| KSP-CTM best protected | yes | 0.071757 | 0.096121 | not enough | failed | stopped |
| KOST v1 H2 | reference-protected | 0.064204 | 0.090158 | unknown/leakage failed | failed | advanced to key-gating |
| KOST Phase2B H2_KG | yes | 0.064204 | 0.090158 | passed | failed | advanced to threshold refinement |
| KOST Phase2C/2D final H2_KG zNorm T11 | yes | 0.064204 | 0.090158 | passed | current-protocol frozen diagnostic pass | final frozen candidate; fresh validation required |

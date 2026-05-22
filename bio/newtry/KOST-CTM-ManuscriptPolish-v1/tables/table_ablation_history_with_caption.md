**Caption.** Table 4. Failure-driven ablation history. The table motivates the final orthogonal score-preserving and key-gated design under the current protocol; no deployment-readiness claim is made.

# Ablation and Failure History

| method | protected | EER | allpairs | security | threshold | decision |
| --- | --- | --- | --- | --- | --- | --- |
| H1 Final-D4 baseline | yes | 0.0724236453 | 0.0917025862 | baseline guardrails | existing deploy baseline | baseline |
| G2 score oracle | no | 0.0668308703 | 0.0910201149 | score-only, not protected | reference only | oracle upper bound |
| QCTF-SystemB best protected | yes | 0.0760262726 | 0.09163074712643678 | unknown-key failed | failed | stopped |
| KSP-CTM best protected | yes | 0.0717569787 | 0.09612068965517241 | not enough | failed | stopped |
| KOST v1 H2 | reference-protected | 0.0642036125 | 0.09015804597701149 | unknown/leakage failed | failed | advanced to key-gating |
| KOST Phase2B H2_KG | yes | 0.0642036125 | 0.090158046 | passed | failed | advanced to threshold refinement |
| KOST Phase2C/2D final H2_KG zNorm T11 | yes | 0.06420361247947455 | 0.09015804597701149 | passed | current-protocol frozen diagnostic pass | final frozen candidate; fresh validation required |

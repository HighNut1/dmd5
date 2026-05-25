# KOST-CTM Week2B Fresh Exporter Bridge Report

## A. Model Resource Resolver

- H1 checkpoint found: True
- G2 checkpoint found: True
- H1 model definition found: True
- G2 model definition found: True
- H1 preprocessing found: True
- G2 preprocessing found: True
- G2 reference embeddings found: True
- fresh DataHub mapping complete: True
- blocking issues: []

## B. Exporter Reference Check

- G2 reference subset available: True
- G2 shape match: True
- G2 path order match: True
- G2 MAE: 0.0004074568696434966
- G2 max abs diff: 0.0028310567140579224
- G2 cosine mean: 0.9999994792949899
- G2 reference alignment pass: False
- H1 reference alignment pass: False
- full validation allowed: False

## C. Fresh Embedding Export

- status: not_run
- H1 NPZ: not run
- G2 NPZ: not run
- image count: not run
- split hash match: True
- no H1 substitution for G2: True

## D. Resume Fresh Validation

| method | fresh EER | allpairs | threshold FAR | threshold FRR | balanced | notes |
| --- | --- | --- | --- | --- | --- | --- |
| H1_FinalD4_baseline | NA | NA | NA | NA | NA | not run: exporter reference alignment failed under the default high-confidence gate |
| G2_score_oracle | NA | NA | NA | NA | NA | not run: exporter reference alignment failed under the default high-confidence gate |
| KOST_v1_H2_hadamard_q8 | NA | NA | NA | NA | NA | not run: exporter reference alignment failed under the default high-confidence gate |
| KOST_KG_H2_zNorm_T11_final | NA | NA | NA | NA | NA | not run: exporter reference alignment failed under the default high-confidence gate |

## E. Fresh Decision

- primary_success: False
- secondary_success: False
- failure: False
- deploy claim allowed: false

## F. Safety

- old directories modified: false
- split changed: false
- new candidates/protocols added: false
- final/fresh test used for tuning: false
- training run: false
- H1 substituted for G2: false
- post-hoc tuning: false

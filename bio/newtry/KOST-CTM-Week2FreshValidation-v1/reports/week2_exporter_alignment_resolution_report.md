# KOST-CTM Week2C Exporter Alignment Resolution Report

## A. Dtype / Precision Audit

- reference dtype: float32
- new export dtype: float32
- reference low precision: False
- quantization likely explains diff: False
- casted MAE: 0.0004074568696434966
- recommendation: Do not relax the exporter gate based on dtype: reference and new outputs are float32, so the observed MAE is not explained by float16 NPZ storage.

## B. Preprocess Trace Audit

- image mode: old DataHub standard L image converted to RGB for model input
- resize/interpolation: read from existing DataHub standard 224 images; no resize in exporter
- normalization: ImageNet mean/std [0.485,0.456,0.406]/[0.229,0.224,0.225]
- multichannel policy: G2 concatenates RGB tensor with OFG ori_sin, ori_cos, quality prior channels
- eval/no_grad: model_eval=True, no_grad=True
- AMP/autocast: False
- mismatch found: False
- recommended fix: No preprocessing mismatch found. Use old-protocol score replay to decide whether the small embedding drift is behaviorally harmless.

## C. Exporter Alignment Diagnosis

- global MAE: 0.000407456886023283
- max_abs_diff: 0.0028310567140579224
- cosine mean: 0.9999994963460865
- sign_flip_rate: 0.000244140625
- active_mask_flip_rate: 0.000701904296875
- dims abs diff >1e-3: 0.064208984375
- difference interpretation: small dense numerical drift; not explained solely by active-threshold boundary flips

## D. Component Impact Audit

- soft MAE: 6.106621731305495e-05
- ternary MAE: 0.00043774821097031236
- fusion MAE: 0.0004178556555416435
- fusion Spearman: 0.999925751970277
- hard genuine overlap@100: 1.0
- hard impostor overlap@100: 1.0
- component_impact_pass: False

## E. Old Protocol Replay Gate

- G2 oracle expected/actual EER: 0.06683087027914614 / 0.06666666666666667
- G2 oracle expected/actual allpairs: 0.09102011494252873 / 0.0908764367816092
- KOST H2 expected/actual EER: 0.0642036125 / 0.06420361247947455
- KOST H2 expected/actual allpairs: 0.090158046 / 0.09015804597701149
- old_protocol_replay_pass: False
- fresh dataset used for tolerance: False

## F. Exporter Alignment Decision

- full_validation_allowed: False
- full_validation_blocked: True
- lower_confidence_manual_gate_required: False
- reason: old protocol replay did not pass

## G. Continue Fresh Validation

| method | fresh EER | allpairs | FAR@threshold | FRR@threshold | balanced | notes |
| --- | --- | --- | --- | --- | --- | --- |
| not run | NA | NA | NA | NA | NA | old protocol replay did not pass |

## H. Safety

- old directories modified: false
- split changed: false
- new candidates/protocols added: false
- final/fresh test used for tuning: false
- training run: false
- H1 substituted for G2: false
- post-hoc tuning: false

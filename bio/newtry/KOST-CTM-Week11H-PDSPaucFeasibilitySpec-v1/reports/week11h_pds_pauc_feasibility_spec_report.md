# Week11H PDS-pAUC Feasibility Spec Report

## Scope / Safety
- training_run: False
- PDS-pAUC is a new decoder-aware repair line, not R1b continuation and not R2/R3/R4.
- DB2_accessed: False
- DB1_final_used_for_training: False
- DB1_final_used_for_selection: False
- diagnostic_db1_final_used_for_decision: False
- candidate_selection_uses_dev_only: True

## Lineage
- R0 baseline GAR/FAR: 0.203287760417 / 0.022435897436
- R1b-A failed GAR/FAR: 0.468098958333 / 0.209134615385
- R1b-B failed GAR/FAR: 0.354980468750 / 0.142761752137

## Soft Decoder
- BIT_DIM / SECURITY_BITS / rep_count: 768 / 32 / 24
- decoder mirrored: erasure_weighted, 35% per-logical-bit soft erasure
- p_accept implementation: log_domain
- selected tau_e / tau_p: 0.03 / 0.05
- temperature selection: train-fold calibration only; holdout evaluation-only; DB1 final diagnostic-only

## Calibration
- train ECE/Brier/Spearman: 0.019359 / 0.020189 / 0.974862
- train top-1%/top-5% impostor precision: 1.000000 / 0.696305
- holdout ECE/Brier/Spearman: 0.047713 / 0.046207 / 0.972299
- holdout top-1%/top-5% impostor precision: 1.000000 / 0.997997

## Decision
- week11h_pass: True
- surrogate_calibration_grade: hard_pass
- surrogate_calibration_pass: True
- allow_week11i_pds_a1_training: True
- allow_week11i_pds_a2_auxiliary: False
- recommended_next_action: Week11I_PDS_A1_minimal_training
- R2/R3/R4, DB2, joint decoder design, new ECC, teacher branch, helper metadata, raw bits, and protected template outputs remain locked.

## Selected Tau Rows
| split_group | run_key | ECE | Brier | Spearman | top1 impostor precision | top5 impostor precision |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| db1_final_diagnostic | ALL | 0.042857 | 0.039916 | 0.976501 | 1.000000 | 0.994658 |
| db1_final_diagnostic | r0 | 0.009294 | 0.013718 | 0.967323 | 0.909880 | 0.473558 |
| db1_final_diagnostic | r1ba | 0.057179 | 0.054621 | 0.968782 | 1.000000 | 0.997730 |
| db1_final_diagnostic | r1bb | 0.039775 | 0.042175 | 0.973258 | 1.000000 | 0.997596 |
| db1_final_diagnostic | r1 | 0.065181 | 0.049149 | 0.981134 | 1.000000 | 1.000000 |
| holdout | ALL | 0.047713 | 0.046207 | 0.972299 | 1.000000 | 0.997997 |
| holdout | r0 | 0.027756 | 0.030227 | 0.974818 | 0.720000 | 0.392000 |
| holdout | r1ba | 0.054535 | 0.053277 | 0.957845 | 1.000000 | 0.997333 |
| holdout | r1bb | 0.034806 | 0.048172 | 0.970899 | 1.000000 | 0.992000 |
| holdout | r1 | 0.073752 | 0.053153 | 0.968297 | 1.000000 | 1.000000 |
| train | ALL | 0.019359 | 0.020189 | 0.974862 | 1.000000 | 0.696305 |
| train | r0 | 0.018067 | 0.020720 | 0.977613 | 0.759901 | 0.327381 |
| train | r1ba | 0.018311 | 0.014100 | 0.963661 | 1.000000 | 0.929067 |
| train | r1bb | 0.039712 | 0.035832 | 0.973014 | 1.000000 | 0.783730 |
| train | r1 | 0.011688 | 0.010105 | 0.964160 | 1.000000 | 0.892857 |

# KSP-CTM v1 Report

KSP-CTM v1 is exploratory because previous final-reference results have already been observed. Any formal deploy claim requires a later frozen single-candidate confirmatory protocol or fresh held-out data.

## Component Replay
- oracle formula: `0.05*g2_soft_b10_sel+0.95*g2_ternary_t02_sel`
- final EER expected / actual / diff: `0.06683087027914614` / `0.06683087027914614` / `0.0`
- allpairs expected / actual / diff: `0.09102011494252873` / `0.09102011494252873` / `0.0`
- component_replay_pass: `True`

## Candidate Registry
| candidate | M | q_bits | cohort_norm | protected/oracle | storage_bits | leakage_preflag |
|---|---:|---:|---|---|---:|---|
| O0_G2_oracle_reference | 0 | None | False | oracle | 0 | oracle_only_not_protected |
| F1_float_countsketch_m768 | 768 | None | False | float_diagnostic | 73728 | leakage_warning_float_sketch |
| F2_float_countsketch_m512 | 512 | None | False | float_diagnostic | 49152 | leakage_warning_float_sketch |
| Q1_q8_countsketch_m768 | 768 | 8 | False | protected | 18432 | leakage_warning_high_M_q8 |
| Q2_q8_countsketch_m512 | 512 | 8 | False | protected | 12288 | moderate_leakage_warning |
| Q3_q8_countsketch_m384 | 384 | 8 | False | protected | 9216 | moderate_leakage_warning |
| Q4_q6_countsketch_m512 | 512 | 6 | False | protected | 9216 | moderate_leakage_warning |
| Q5_q8_m512_cohort_norm | 512 | 8 | True | protected | 12288 | moderate_leakage_warning |
| Q6_q6_m512_cohort_norm | 512 | 6 | True | protected | 9216 | moderate_leakage_warning |
| Q7_q8_m384_cohort_norm | 384 | 8 | True | protected | 9216 | moderate_leakage_warning |
| Q8_q4_m512_cohort_norm | 512 | 4 | True | protected | 6144 | lower_precision_leakage_warning |

## Score Closeness
| candidate | Pearson | Spearman | MAE | RMSE | final EER | delta_vs_oracle | preserves |
|---|---:|---:|---:|---:|---:|---:|---|
| O0_G2_oracle_reference | 1 | 1 | 0 | 0 | 0.06683087028 | 0 | True |
| F1_float_countsketch_m768 | 0.9734348441 | 0.9627348598 | 0.1693888845 | 0.2137558433 | 0.07208538588 | 0.005254515599 | False |
| F2_float_countsketch_m512 | 0.9610338721 | 0.9413262065 | 0.2066185023 | 0.2578053364 | 0.08062397373 | 0.01379310345 | False |
| Q1_q8_countsketch_m768 | 0.9741798431 | 0.9636072846 | 0.1669773787 | 0.2103573935 | 0.07175697865 | 0.004926108374 | False |
| Q2_q8_countsketch_m512 | 0.9621936166 | 0.9426975182 | 0.2037564161 | 0.2540324084 | 0.0816091954 | 0.01477832512 | False |
| Q3_q8_countsketch_m384 | 0.9509171677 | 0.9268712717 | 0.2293553084 | 0.2884195623 | 0.0934318555 | 0.02660098522 | False |
| Q4_q6_countsketch_m512 | 0.9631641463 | 0.9439520289 | 0.201055927 | 0.2507027541 | 0.08111658456 | 0.01428571429 | False |
| Q5_q8_m512_cohort_norm | 0.9621936166 | 0.9426975182 | 0.3948716404 | 0.4733151839 | 0.0816091954 | 0.01477832512 | False |
| Q6_q6_m512_cohort_norm | 0.9631641463 | 0.9439520289 | 0.3931649184 | 0.4711746067 | 0.08111658456 | 0.01428571429 | False |
| Q7_q8_m384_cohort_norm | 0.9509171677 | 0.9268712717 | 0.3963459545 | 0.4848499036 | 0.0934318555 | 0.02660098522 | False |
| Q8_q4_m512_cohort_norm | 0.966346219 | 0.948020185 | 0.3876858151 | 0.4645638341 | 0.0776683087 | 0.01083743842 | False |

## Main Evaluation
| candidate | final EER | delta vs H1 | delta vs oracle | allpairs | AUC | ref sub7 | protected sub7 |
|---|---:|---:|---:|---:|---:|---|---|
| O0_G2_oracle_reference | 0.06683087028 | -0.005592775041 | 0 | 0.09102011494 | 0.9773711784 | True | False |
| F1_float_countsketch_m768 | 0.07208538588 | -0.0003382594417 | 0.005254515599 | 0.09655172414 | 0.9749933537 | False | False |
| F2_float_countsketch_m512 | 0.08062397373 | 0.008200328407 | 0.01379310345 | 0.09511494253 | 0.9740527015 | False | False |
| Q1_q8_countsketch_m768 | 0.07175697865 | -0.0006666666667 | 0.004926108374 | 0.09612068966 | 0.9752631167 | False | False |
| Q2_q8_countsketch_m512 | 0.0816091954 | 0.009185550082 | 0.01477832512 | 0.09407327586 | 0.9743873641 | False | False |
| Q3_q8_countsketch_m384 | 0.0934318555 | 0.02100821018 | 0.02660098522 | 0.09870689655 | 0.9689944484 | False | False |
| Q4_q6_countsketch_m512 | 0.08111658456 | 0.008692939245 | 0.01428571429 | 0.09432471264 | 0.9745437485 | False | False |
| Q5_q8_m512_cohort_norm | 0.0816091954 | 0.009185550082 | 0.01477832512 | 0.09407327586 | 0.9743873641 | False | False |
| Q6_q6_m512_cohort_norm | 0.08111658456 | 0.008692939245 | 0.01428571429 | 0.09432471264 | 0.9745437485 | False | False |
| Q7_q8_m384_cohort_norm | 0.0934318555 | 0.02100821018 | 0.02660098522 | 0.09870689655 | 0.9689944484 | False | False |
| Q8_q4_m512_cohort_norm | 0.0776683087 | 0.005244663383 | 0.01083743842 | 0.09396551724 | 0.9750316678 | False | False |

## Threshold Transfer
| candidate | dev threshold | final optimal | FAR@dev | FRR@dev | balanced | pass |
|---|---:|---:|---:|---:|---:|---|
| O0_G2_oracle_reference | -3.877355337 | -1.400106311 | 0.000328407225 | 0.9619047619 | 0.325862069 | False |
| F1_float_countsketch_m768 | -3.101047277 | -1.349393845 | 0.0026272578 | 0.7761904762 | 0.2712643678 | False |
| F2_float_countsketch_m512 | -3.580434799 | -1.31067872 | 0.0001642036125 | 0.9047619048 | 0.3242200328 | False |
| Q1_q8_countsketch_m768 | -3.066040993 | -1.350787401 | 0.002791461412 | 0.7666666667 | 0.2692118227 | False |
| Q2_q8_countsketch_m512 | -3.622656584 | -1.308784723 | 0.0001642036125 | 0.9047619048 | 0.3194581281 | False |
| Q3_q8_countsketch_m384 | -3.148772478 | -1.222612619 | 0.002134646962 | 0.8047619048 | 0.2994252874 | False |
| Q4_q6_countsketch_m512 | -3.644338369 | -1.311119199 | 0.0001642036125 | 0.9095238095 | 0.3169950739 | False |
| Q5_q8_m512_cohort_norm | -1.743756533 | -1.278932333 | 0.04761904762 | 0.1571428571 | 0.09252873563 | False |
| Q6_q6_m512_cohort_norm | -1.754638076 | -1.286135316 | 0.04696223317 | 0.1523809524 | 0.09178981938 | False |
| Q7_q8_m384_cohort_norm | -2.183041811 | -1.208201647 | 0.02545155993 | 0.3095238095 | 0.125862069 | False |
| Q8_q4_m512_cohort_norm | -1.778938413 | -1.34787941 | 0.04696223317 | 0.1619047619 | 0.09334975369 | False |

## Security
| candidate | unknown-key EER | unknown pass | stolen-key EER | stolen sub7 | revocation | revocation pass |
|---|---:|---|---:|---|---:|---|
| O0_G2_oracle_reference | 1 | False | 0.06683087028 | True | 0 | False |
| F1_float_countsketch_m768 | 1 | False | 0.07208538588 | False | 0 | False |
| F2_float_countsketch_m512 | 1 | False | 0.08062397373 | False | 0 | False |
| Q1_q8_countsketch_m768 | 0.219047619 | False | 0.07175697865 | False | 0.5722821521 | True |
| Q2_q8_countsketch_m512 | 0.06666666667 | False | 0.0816091954 | False | 0.5594806563 | True |
| Q3_q8_countsketch_m384 | 0.1523809524 | False | 0.0934318555 | False | 0.5525940793 | True |
| Q4_q6_countsketch_m512 | 0.05714285714 | False | 0.08111658456 | False | 0.5559765709 | True |
| Q5_q8_m512_cohort_norm | 0.8047619048 | False | 0.0816091954 | False | 0.5594806563 | True |
| Q6_q6_m512_cohort_norm | 0.7952380952 | False | 0.08111658456 | False | 0.5559765709 | True |
| Q7_q8_m384_cohort_norm | 0.5714285714 | False | 0.0934318555 | False | 0.5525940793 | True |
| Q8_q4_m512_cohort_norm | 0.7761904762 | False | 0.0776683087 | False | 0.5483992669 | True |

## Unlinkability / Leakage
| candidate | linkability EER | unlinkability pass | storage bits | NN identification | leakage flag |
|---|---:|---|---:|---:|---|
| O0_G2_oracle_reference | 0 | False | 0 |  | leakage_fail_oracle_or_float |
| F1_float_countsketch_m768 | 0 | False | 73728 |  | leakage_fail_oracle_or_float |
| F2_float_countsketch_m512 | 0 | False | 49152 |  | leakage_fail_oracle_or_float |
| Q1_q8_countsketch_m768 | 0.5625 | True | 18432 | 1 | severe_leakage_warning |
| Q2_q8_countsketch_m512 | 0.5333333333 | True | 12288 | 1 | severe_leakage_warning |
| Q3_q8_countsketch_m384 | 0.5375 | True | 9216 | 1 | severe_leakage_warning |
| Q4_q6_countsketch_m512 | 0.5333333333 | True | 9216 | 1 | severe_leakage_warning |
| Q5_q8_m512_cohort_norm | 0.5333333333 | True | 12288 | 1 | severe_leakage_warning |
| Q6_q6_m512_cohort_norm | 0.5333333333 | True | 9216 | 1 | severe_leakage_warning |
| Q7_q8_m384_cohort_norm | 0.5375 | True | 9216 | 1 | severe_leakage_warning |
| Q8_q4_m512_cohort_norm | 0.525 | True | 6144 | 1 | severe_leakage_warning |

## Decision
- best float sketch: `F1_float_countsketch_m768`
- best protected sketch: `Q1_q8_countsketch_m768`
- any protected candidate < 0.070: `False`
- allpairs guardrail: `False`
- security pass: `False`
- threshold transfer pass: `False`
- final decision: `D` - Method fails: float sketches do not preserve oracle enough, or all protected sketches are worse than H1.
- recommended next phase: `Pivot to a different new architecture.`

## Safety
- old directories modified: `False`
- H1/G2 checkpoint modified: `False`
- final test used for selection: `False`
- final test used for threshold/config: `False`
- candidate registry pre-written: `True`

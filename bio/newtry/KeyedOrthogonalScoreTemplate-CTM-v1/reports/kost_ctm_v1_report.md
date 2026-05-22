# KOST-CTM v1 Report

KOST-CTM v1 is exploratory because previous final-reference results have already been observed. Any formal deploy claim requires a later frozen single-candidate confirmatory protocol or fresh held-out data.

## Component Replay
- oracle formula: `0.05*g2_soft_b10_sel+0.95*g2_ternary_t02_sel`
- final EER expected / actual / diff: `0.06683087027914614` / `0.06683087027914614` / `0.0`
- allpairs expected / actual / diff: `0.09102011494252873` / `0.09102011494252873` / `0.0`
- component_replay_pass: `True`

## Candidate Registry
| candidate | transform | M | q_bits | block_size | protected/oracle | storage_bits | leakage_preflag |
|---|---|---:|---:|---:|---|---:|---|
| O0_G2_oracle_reference | oracle | 0 | None | None | oracle | 0 | oracle_only_not_protected |
| I0_identity_float_components | identity | 768 | None | None | diagnostic_float | 73728 | float_components_not_protected |
| I1_identity_q8_components | identity | 768 | 8 | None | diagnostic_quant | 18432 | direct_components_not_protected |
| R1_signedperm_float_m768 | signed_permutation | 768 | None | None | diagnostic_float | 73728 | signedperm_float_warning |
| R2_signedperm_q8_m768 | signed_permutation | 768 | 8 | None | protected_q | 18432 | signedperm_q8_warning |
| H1_hadamard_float_m768 | hadamard_orthogonal | 768 | None | None | diagnostic_float | 73728 | hadamard_float_warning |
| H2_hadamard_q8_m768 | hadamard_orthogonal | 768 | 8 | None | protected_q | 18432 | hadamard_q8_warning |
| H3_hadamard_q6_m768 | hadamard_orthogonal | 768 | 6 | None | protected_q | 13824 | hadamard_q6_warning |
| B1_block32_orthogonal_q8_m768 | block_orthogonal | 768 | 8 | 32 | protected_q | 18432 | block32_q8_warning |
| B2_block32_orthogonal_q6_m768 | block_orthogonal | 768 | 6 | 32 | protected_q | 13824 | block32_q6_warning |
| B3_block64_orthogonal_q8_m768 | block_orthogonal | 768 | 8 | 64 | protected_q | 18432 | block64_q8_warning |
| C1_hadamard_q8_m640 | compressed_hadamard | 640 | 8 | None | compressed_diagnostic | 15360 | compressed_q8_warning |
| C2_hadamard_q8_m512 | compressed_hadamard | 512 | 8 | None | compressed_diagnostic | 12288 | compressed_q8_warning |

## Score Closeness
| candidate | Pearson | Spearman | MAE | RMSE | final EER | delta_vs_oracle | closeness_pass |
|---|---:|---:|---:|---:|---:|---:|---|
| O0_G2_oracle_reference | 1 | 1 | 0 | 0 | 0.06683087028 | 0 | True |
| I0_identity_float_components | 1 | 0.9999999998 | 1.063114882e-07 | 1.509658918e-07 | 0.06683087028 | -4.163336342e-17 | True |
| I1_identity_q8_components | 0.9999999997 | 0.9999999909 | 2.149747194e-05 | 2.750611857e-05 | 0.06683087028 | -4.163336342e-17 | False |
| R1_signedperm_float_m768 | 1 | 0.9999999998 | 1.064012943e-07 | 1.510168422e-07 | 0.06683087028 | -4.163336342e-17 | True |
| R2_signedperm_q8_m768 | 0.9999999997 | 0.9999999909 | 2.149747536e-05 | 2.750601567e-05 | 0.06683087028 | -4.163336342e-17 | True |
| H1_hadamard_float_m768 | 1 | 0.9999999998 | 1.062570872e-07 | 1.509033971e-07 | 0.06683087028 | -4.163336342e-17 | True |
| H2_hadamard_q8_m768 | 0.9999319045 | 0.9999231186 | 0.007428673488 | 0.01052928101 | 0.06420361248 | -0.0026272578 | True |
| H3_hadamard_q6_m768 | 0.9998928752 | 0.9998580118 | 0.009789541961 | 0.0131988211 | 0.06551724138 | -0.0013136289 | True |
| B1_block32_orthogonal_q8_m768 | 0.9999457193 | 0.9999333534 | 0.006459328872 | 0.009417446846 | 0.06600985222 | -0.0008210180624 | True |
| B2_block32_orthogonal_q6_m768 | 0.9999116322 | 0.9998716717 | 0.009068335594 | 0.01203542128 | 0.06518883415 | -0.001642036125 | True |
| B3_block64_orthogonal_q8_m768 | 0.9999346 | 0.9999245222 | 0.007495086309 | 0.01041635438 | 0.0684729064 | 0.001642036125 | True |
| C1_hadamard_q8_m640 | 0.994937954 | 0.991656395 | 0.07218751315 | 0.09121192989 | 0.07405582923 | 0.007224958949 | False |
| C2_hadamard_q8_m512 | 0.9852960951 | 0.976555705 | 0.1230871411 | 0.1551072075 | 0.08604269294 | 0.01921182266 | False |

## Main Evaluation
| candidate | final EER | delta vs H1 | delta vs oracle | allpairs | AUC | ref sub7 | protected sub7 |
|---|---:|---:|---:|---:|---:|---|---|
| O0_G2_oracle_reference | 0.06683087028 | -0.005592775041 | 0 | 0.09102011494 | 0.9773711784 | True | False |
| I0_identity_float_components | 0.06683087028 | -0.005592775041 | 0 | 0.09102011494 | 0.9773711784 | True | False |
| I1_identity_q8_components | 0.06683087028 | -0.005592775041 | 0 | 0.09105603448 | 0.9773703964 | True | False |
| R1_signedperm_float_m768 | 0.06683087028 | -0.005592775041 | 0 | 0.09102011494 | 0.9773711784 | True | False |
| R2_signedperm_q8_m768 | 0.06683087028 | -0.005592775041 | 0 | 0.09105603448 | 0.9773703964 | True | True |
| H1_hadamard_float_m768 | 0.06683087028 | -0.005592775041 | 0 | 0.09102011494 | 0.9773711784 | True | False |
| H2_hadamard_q8_m768 | 0.06420361248 | -0.008220032841 | -0.0026272578 | 0.09015804598 | 0.9773954179 | True | True |
| H3_hadamard_q6_m768 | 0.06551724138 | -0.006906403941 | -0.0013136289 | 0.09087643678 | 0.9773453749 | True | True |
| B1_block32_orthogonal_q8_m768 | 0.06600985222 | -0.006413793103 | -0.0008210180624 | 0.09066091954 | 0.9773000235 | True | True |
| B2_block32_orthogonal_q6_m768 | 0.06518883415 | -0.007234811166 | -0.001642036125 | 0.09155890805 | 0.9773367738 | True | True |
| B3_block64_orthogonal_q8_m768 | 0.0684729064 | -0.003950738916 | 0.001642036125 | 0.09198994253 | 0.977384471 | True | True |
| C1_hadamard_q8_m640 | 0.07405582923 | 0.001632183908 | 0.007224958949 | 0.09012212644 | 0.9761294863 | False | False |
| C2_hadamard_q8_m512 | 0.08604269294 | 0.01361904762 | 0.01921182266 | 0.09439655172 | 0.9731073579 | False | False |

## Threshold Transfer
| candidate | dev threshold | final optimal | FAR@dev | FRR@dev | balanced | pass |
|---|---:|---:|---:|---:|---:|---|
| O0_G2_oracle_reference | -3.877355337 | -1.400106311 | 0.000328407225 | 0.9619047619 | 0.325862069 | False |
| I0_identity_float_components | -3.877355576 | -1.400106311 | 0.000328407225 | 0.9619047619 | 0.325862069 | False |
| I1_identity_q8_components | -3.877397537 | -1.4001261 | 0.000328407225 | 0.9619047619 | 0.325862069 | False |
| R1_signedperm_float_m768 | -3.877355576 | -1.400106311 | 0.000328407225 | 0.9619047619 | 0.325862069 | False |
| R2_signedperm_q8_m768 | -3.877397537 | -1.4001261 | 0.000328407225 | 0.9619047619 | 0.325862069 | False |
| H1_hadamard_float_m768 | -3.877355576 | -1.400106311 | 0.000328407225 | 0.9619047619 | 0.325862069 | False |
| H2_hadamard_q8_m768 | -3.889383554 | -1.41612637 | 0.000328407225 | 0.9619047619 | 0.3164203612 | False |
| H3_hadamard_q6_m768 | -3.904201508 | -1.404601574 | 0.0001642036125 | 0.9619047619 | 0.3162561576 | False |
| B1_block32_orthogonal_q8_m768 | -3.87127018 | -1.407088041 | 0.000328407225 | 0.9619047619 | 0.3187192118 | False |
| B2_block32_orthogonal_q6_m768 | -3.877014399 | -1.409819484 | 0.000328407225 | 0.9619047619 | 0.3187192118 | False |
| B3_block64_orthogonal_q8_m768 | -3.850918293 | -1.38510263 | 0.0001642036125 | 0.9619047619 | 0.3233990148 | False |
| C1_hadamard_q8_m640 | -3.573326588 | -1.335281968 | 0.000328407225 | 0.919047619 | 0.3144499179 | False |
| C2_hadamard_q8_m512 | -3.350668907 | -1.204003215 | 0.0008210180624 | 0.8619047619 | 0.2983579639 | False |

## Security
| candidate | unknown-key EER | unknown pass | stolen-key EER | stolen sub7 | revocation | revocation pass |
|---|---:|---|---:|---|---:|---|
| O0_G2_oracle_reference | 1 | False | 0.06683087028 | True | 0 | False |
| I0_identity_float_components | 1 | False | 0.06683087028 | True | 0 | False |
| I1_identity_q8_components | 1 | False | 0.06683087028 | True | 0 | False |
| R1_signedperm_float_m768 | 0.3714285714 | False | 0.06683087028 | True | 0.5685629837 | True |
| R2_signedperm_q8_m768 | 0.3714285714 | False | 0.06683087028 | True | 0.5685628723 | True |
| H1_hadamard_float_m768 | 0.4428571429 | False | 0.06683087028 | True | 0.5857454729 | True |
| H2_hadamard_q8_m768 | 0.4380952381 | False | 0.06420361248 | True | 0.5849143054 | True |
| H3_hadamard_q6_m768 | 0.4333333333 | False | 0.06551724138 | True | 0.5899700284 | True |
| B1_block32_orthogonal_q8_m768 | 0.3476190476 | False | 0.06600985222 | True | 0.5737427662 | True |
| B2_block32_orthogonal_q6_m768 | 0.3476190476 | False | 0.06518883415 | True | 0.5691534833 | True |
| B3_block64_orthogonal_q8_m768 | 0.4761904762 | False | 0.0684729064 | True | 0.4662287866 | True |
| C1_hadamard_q8_m640 | 0.3904761905 | False | 0.07405582923 | False | 0.5332547405 | True |
| C2_hadamard_q8_m512 | 0.3952380952 | False | 0.08604269294 | False | 0.5422535502 | True |

## Unlinkability / Leakage
| candidate | linkability EER | unlinkability pass | storage bits | NN identification | leakage flag |
|---|---:|---|---:|---:|---|
| O0_G2_oracle_reference | 0 | False | 0 |  | leakage_fail_or_diagnostic |
| I0_identity_float_components | 0 | False | 73728 |  | leakage_fail_or_diagnostic |
| I1_identity_q8_components | 0 | False | 18432 |  | leakage_fail_or_diagnostic |
| R1_signedperm_float_m768 | 0.5916666667 | True | 73728 | 1 | severe_leakage_warning |
| R2_signedperm_q8_m768 | 0.5916666667 | True | 18432 | 1 | severe_leakage_warning |
| H1_hadamard_float_m768 | 0.5333333333 | True | 73728 | 1 | severe_leakage_warning |
| H2_hadamard_q8_m768 | 0.5291666667 | True | 18432 | 1 | severe_leakage_warning |
| H3_hadamard_q6_m768 | 0.5291666667 | True | 13824 | 1 | severe_leakage_warning |
| B1_block32_orthogonal_q8_m768 | 0.5333333333 | True | 18432 | 1 | severe_leakage_warning |
| B2_block32_orthogonal_q6_m768 | 0.5333333333 | True | 13824 | 1 | severe_leakage_warning |
| B3_block64_orthogonal_q8_m768 | 0.5208333333 | True | 18432 | 1 | severe_leakage_warning |
| C1_hadamard_q8_m640 | 0.5041666667 | True | 15360 | 1 | severe_leakage_warning |
| C2_hadamard_q8_m512 | 0.5083333333 | True | 12288 | 1 | severe_leakage_warning |

## Decision
- best float orthogonal: `I0_identity_float_components`
- best q orthogonal: `H2_hadamard_q8_m768`
- any q candidate < 0.070: `True`
- allpairs guardrail: `True`
- security pass: `False`
- threshold transfer pass: `False`
- final decision: `B` - Reference protected sub-7 achieved, but threshold/security/leakage refinement is needed before any deploy claim.
- recommended next phase: `Phase2 threshold/security refinement on the best preregistered Q sketch only.`

## Safety
- old directories modified: `False`
- H1/G2 checkpoint modified: `False`
- final test used for selection: `False`
- final test used for threshold/config: `False`
- candidate registry pre-written: `True`

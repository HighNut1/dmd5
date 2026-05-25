# KOST-CTM Week4A Upstream Rescue Audit Report

## 1. Resource Audit
- DB1 embeddings: `newtry/KOST-CTM-Week2FreshValidation-v1/embeddings/fvc2002_db1_g2_embeddings.npz`
- Full1024 available: `True`
- Selected dims: `768` from `Final-D4/G768 default carried by KOST code path: dimensions [0, 767]`
- DB2 accessed: `False`
- Missing required: `[]`

## 2. Full1024 vs Selected
| space | score | cal_eer | val_eer | val_balanced | final_diag_eer | final_diag_balanced |
| --- | --- | --- | --- | --- | --- | --- |
| full1024 | fusion | 0.111861 | 0.098812 | 0.183095 | 0.125887 | 0.265410 |
| selected768 | fusion | 0.110709 | 0.103564 | 0.183636 | 0.122268 | 0.262376 |
| nonselected256 | fusion | 0.125000 | 0.110458 | 0.194037 | 0.145534 | 0.281286 |
| selected_plus_nonselected | fusion | 0.111861 | 0.098812 | 0.183095 | 0.125887 | 0.265410 |

## 3. Dim Reliability
- Validation correlation: `-0.081931`
- Selected reliability: `{'mean': 0.5175972408054977, 'n': 768, 'p10': 0.441228079809027, 'p50': 0.5134055926814016, 'p90': 0.5945651438090899, 'std': 0.06510061331267125}`
- Non-selected reliability: `{'mean': 0.5152216672938207, 'n': 256, 'p10': 0.4447760878393413, 'p50': 0.515738837376053, 'p90': 0.5864773361770591, 'std': 0.059987866912363005}`

## 4. Fusion Weight Oracle
| space | soft_weight | val_eer | val_balanced | final_diag_eer |
| --- | --- | --- | --- | --- |
| selected768 | 1.0 | 0.100000 | 0.179490 | 0.127892 |
| selected768 | 0.5 | 0.101188 | 0.179957 | 0.123216 |
| selected768 | 0.7 | 0.100072 | 0.180247 | 0.124203 |
| selected768 | 0.3 | 0.102376 | 0.180606 | 0.122429 |
| full1024 | 0.5 | 0.098812 | 0.180624 | 0.126784 |
| full1024 | 0.3 | 0.098902 | 0.181309 | 0.125897 |
| full1024 | 1.0 | 0.097570 | 0.181617 | 0.130353 |
| selected768 | 0.2 | 0.102376 | 0.181779 | 0.121461 |

## 5. Active Threshold Oracle
| tau | mode | soft_weight | val_eer | val_balanced | final_diag_eer |
| --- | --- | --- | --- | --- | --- |
| 0.1 | best_calibration_weight | 0.3 | 0.095230 | 0.178659 | 0.122459 |
| 0.02 | best_calibration_weight | 0.3 | 0.102376 | 0.180606 | 0.122429 |
| 0.1 | fixed_0p05_0p95 | 0.05 | 0.096436 | 0.181599 | 0.120755 |
| 0.1 | ternary_only | 0.0 | 0.096436 | 0.181635 | 0.121421 |
| 0.05 | best_calibration_weight | 0.3 | 0.098812 | 0.182628 | 0.120705 |
| 0.03 | best_calibration_weight | 0.3 | 0.100126 | 0.182861 | 0.121431 |
| 0.01 | best_calibration_weight | 0.3 | 0.103564 | 0.183041 | 0.121451 |
| 0.08 | best_calibration_weight | 0.3 | 0.097624 | 0.183205 | 0.122158 |

## 6. Per-dim Weight Oracle
| space | scheme | score | dev_eer | dev_balanced | final_diag_eer |
| --- | --- | --- | --- | --- | --- |
| selected768 | W2_impostor_separation | soft | 0.104761 | 0.219894 | 0.120534 |
| selected768 | W2_impostor_separation | ternary | 0.109494 | 0.222599 | 0.122319 |
| selected768 | W2_impostor_separation | fusion | 0.109297 | 0.222806 | 0.122339 |
| full1024 | W4_combined_reliability | ternary | 0.104761 | 0.223004 | 0.125757 |
| full1024 | W1_sign_stability | ternary | 0.104779 | 0.223527 | 0.124990 |
| full1024 | W2_impostor_separation | soft | 0.104752 | 0.223790 | 0.126564 |
| full1024 | W4_combined_reliability | fusion | 0.104761 | 0.223825 | 0.125180 |
| full1024 | W1_sign_stability | fusion | 0.105814 | 0.223825 | 0.125030 |

## 7. Selected Dim Rerank Oracle
| K | score | dev_eer | dev_balanced | final_diag_eer |
| --- | --- | --- | --- | --- |
| 896 | ternary | 0.102385 | 0.223104 | 0.122429 |
| 1024 | ternary | 0.107020 | 0.223825 | 0.125897 |
| 1024 | fusion | 0.106551 | 0.224375 | 0.125887 |
| 896 | fusion | 0.102385 | 0.224529 | 0.123216 |
| 640 | ternary | 0.101152 | 0.224755 | 0.123216 |
| 640 | fusion | 0.101197 | 0.224764 | 0.122319 |
| 768 | ternary | 0.100621 | 0.224872 | 0.123055 |
| 768 | fusion | 0.101188 | 0.225738 | 0.122258 |

## 8. Feature Calibration Oracle
| method | dev_eer | dev_balanced | final_diag_eer | stable |
| --- | --- | --- | --- | --- |
| Z2_median_iqr | 0.107145 | 0.222799 | 0.128569 | True |
| Z1_global_zscore | 0.108199 | 0.224188 | 0.131250 | True |
| Z3_clip_p1p99_zscore | 0.108396 | 0.224215 | 0.131250 | True |
| Z0_none | 0.110115 | 0.224979 | 0.122268 | True |
| Z4_temperature_alpha_1.5 | 0.110115 | 0.224979 | 0.122268 | True |
| Z4_temperature_alpha_0.5 | 0.106551 | 0.226224 | 0.118840 | True |
| Z4_temperature_alpha_1.0 | 0.106551 | 0.226224 | 0.118840 | True |
| Z4_temperature_alpha_0.75 | 0.108324 | 0.229786 | 0.122198 | True |

## 9. DB1 Diagnostic Final
- DB1 final is observed diagnostic only and was not used for selection.

## 10. Oracle Upper Bound Summary
- Best method family: `per_dim_weight`
- Best label: `per_dim_weight;space=selected768;score_type=soft;scheme=W2_impostor_separation`
- Best validation EER: `0.104761`
- Best validation balanced: `0.219894`
- Best final diagnostic EER: `0.120534`
- Improvement vs Week3C C0 dev: `0.005085`
- Score-level rescue potential: `False`

## 11. Decision
- continue_kost_dg: `False`
- pivot_to_upstream_training: `False`
- pivot_to_new_backbone_or_local_region: `True`
- recommended_next: Pivot to new backbone/local-region protected matcher; lightweight selected-dim/score calibration rescue is not promising.

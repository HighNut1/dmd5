# KOST-CTM Week3C Domain-Robust Development Report

## 1. Resource Audit
- Week3B resources found: `5`
- DB1 diagnostic resources found: `15`
- DB2 accessed: `False`
- Missing required: `[]`

## 2. Candidate Registry
- Registry written before evaluation: `true`
- Candidates: `C0_original_KOST_KG_zNorm_T11`, `C1_soft_only_zNorm_T11`, `C2_soft50_ternary50_zNorm_T11`, `C3_soft30_ternary70_zNorm_T11`, `C4_active_overlap_dynamic_zNorm_T11`, `C5_original_qualityNorm_T11`, `C6_dynamic_qualityNorm_T11`, `C7_original_activeBin_T11`, `C8_soft50_activeBin_T11`

## 3. Active-overlap Features
- Calibration active overlap: `{'mean': 711.4876220362622, 'n': 28680, 'p10': 692.0, 'p50': 713.0, 'p90': 729.0, 'std': 14.685175503257254}`
- Validation active overlap: `{'mean': 713.411820083682, 'n': 28680, 'p10': 694.0, 'p50': 715.0, 'p90': 730.0, 'std': 14.387665414292458}`
- Final diagnostic active overlap: `{'mean': 710.6717280564263, 'n': 51040, 'p10': 689.0, 'p50': 713.0, 'p90': 729.0, 'std': 16.629724682536263}`
- Component issue confirmed: `True`

## 4. Development Eval
| candidate | dev_eer | dev_far | dev_frr | dev_balanced | threshold_stability | stable |
| --- | --- | --- | --- | --- | --- | --- |
| C0_original_KOST_KG_zNorm_T11 | 0.110115 | 0.013649 | 0.436310 | 0.224979 | 0.036857 | True |
| C1_soft_only_zNorm_T11 | 0.110718 | 0.013057 | 0.441667 | 0.227362 | 0.037414 | True |
| C2_soft50_ternary50_zNorm_T11 | 0.108333 | 0.013452 | 0.434524 | 0.223988 | 0.037961 | True |
| C3_soft30_ternary70_zNorm_T11 | 0.108802 | 0.013524 | 0.433333 | 0.223429 | 0.037795 | True |
| C4_active_overlap_dynamic_zNorm_T11 | 0.108846 | 0.012913 | 0.433333 | 0.223123 | 0.030818 | True |
| C5_original_qualityNorm_T11 | 0.110124 | 0.013560 | 0.438095 | 0.225827 | 0.033307 | True |
| C6_dynamic_qualityNorm_T11 | 0.109422 | 0.013290 | 0.435714 | 0.224502 | 0.014283 | True |
| C7_original_activeBin_T11 | 0.110115 | 0.012949 | 0.440476 | 0.226713 | 0.031468 | True |
| C8_soft50_activeBin_T11 | 0.108333 | 0.012716 | 0.442857 | 0.227786 | 0.034169 | True |

## 5. DB1 Diagnostic Eval
| candidate | db1_diag_eer | db1_diag_far | db1_diag_frr | db1_diag_balanced | improvement_vs_C0 | diagnostic_only |
| --- | --- | --- | --- | --- | --- | --- |
| C7_original_activeBin_T11 | 0.122268 | 0.018790 | 0.473214 | 0.246002 | 0.016373 | True |
| C8_soft50_activeBin_T11 | 0.123216 | 0.017989 | 0.477679 | 0.247834 | 0.014542 | True |
| C4_active_overlap_dynamic_zNorm_T11 | 0.121552 | 0.017929 | 0.498214 | 0.258071 | 0.004304 | True |
| C2_soft50_ternary50_zNorm_T11 | 0.123216 | 0.017328 | 0.507143 | 0.262235 | 0.000140 | True |
| C0_original_KOST_KG_zNorm_T11 | 0.122268 | 0.017608 | 0.507143 | 0.262376 | 0.000000 | True |
| C1_soft_only_zNorm_T11 | 0.127892 | 0.017147 | 0.508036 | 0.262592 | -0.000216 | True |
| C3_soft30_ternary70_zNorm_T11 | 0.122429 | 0.017508 | 0.509821 | 0.263665 | -0.001289 | True |
| C5_original_qualityNorm_T11 | 0.122319 | 0.017628 | 0.512500 | 0.265064 | -0.002689 | True |
| C6_dynamic_qualityNorm_T11 | 0.124283 | 0.017448 | 0.515179 | 0.266313 | -0.003938 | True |

## 6. Security Guardrails
- Unknown-key: `pass_by_strict_key_tag_rejection_storage_unchanged`
- Stolen-key: `performance_driven_matches_candidate_eer`
- Leakage: `not_worse_by_storage_structure_unchanged`
- Revocation caveat: `adapter_unavailable`

## 7. Candidate Selection
- Dev selected candidate: `C4_active_overlap_dynamic_zNorm_T11`
- DB1 final used for selection: `False`
- Candidate ready to freeze for DB2: `False`
- Reason: best candidate did not beat C0 by the pre-registered dev margin; dev FAR/FRR guardrail not satisfied

## 8. DB2 Freeze Package
- DB2 untouched: `True`
- Frozen candidate: `None`
- Freeze package path: `db2_freeze_package/no_candidate_frozen_for_db2.json`
- Manual gate required: `true`

## 9. Decision
- Ready for Week3D: `False`
- Recommended next: No scoring/threshold candidate is ready for DB2; prioritize upstream feature robustness or a new backbone/local-region direction before confirm.
- CCF-B implication: CCF-B remains high risk without a new passing confirm and a trusted baseline.

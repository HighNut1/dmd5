# Week8C2 Diagnostic Sanity Audit Report

## 1. Pair Table Audit
- Week2 DB1 final pair table rows: 51040 total, 1120 genuine, 49920 impostor.
- Week8C exact diagnostic pair matching emitted 0 pairs for E1/E3/E4/E5.
- Path evidence: pair table paths are relative (`data/processed/...`), while exported DB1 final image paths are absolute; normalized matching recovers 51040 pairs.
| experiment | exact_pairs | normalized_pairs | score_rows | path_mismatch |
| --- | --- | --- | --- | --- |
| E1 | 0 | 51040 | 0 | true |
| E3 | 0 | 51040 | 0 | true |
| E4 | 0 | 51040 | 0 | true |
| E5 | 0 | 51040 | 0 | true |

## 2. Score File Audit
| experiment | exists | empty | rows | finite | nan | min | max | mean | std |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E1 | true | true | 0 | 0 | 0 | nan | nan | nan | nan |
| E3 | true | true | 0 | 0 | 0 | nan | nan | nan | nan |
| E4 | true | true | 0 | 0 | 0 | nan | nan | nan | nan |
| E5 | true | true | 0 | 0 | 0 | nan | nan | nan | nan |

## 3. EER NaN Reason
- `diag_eer=nan` is explained by empty diagnostic score files: there are no scores and no genuine/impostor labels to sweep.
- The empty files come from `kost_kg_adapter._final_pairs_for_paths` comparing relative Week2 pair paths to absolute exported image paths.

## 4. Balanced Zero Reason
- `diag_balanced=0.0` is not a real perfect diagnostic result.
- Week8C `far_frr_balanced` applies `max(class_count, 1)`; with 0 genuine and 0 impostor rows it reports FAR=0.0 and FRR=0.0, hence balanced=0.0.
- evaluator_reporting_bug: true

## 5. Dev Score / Threshold Audit
- calibration_or_direction_issue: true
- score_direction_issue_any: false
- threshold_replay_or_calibration_drift_any: true
- Lower score remains more genuine in dev distributions; the main issue is threshold replay/calibration drift plus current_inner degradation.
| experiment | db1_eer<E0 | composite_balanced_worse | current_drag | score_dir_issue | threshold_drift |
| --- | --- | --- | --- | --- | --- |
| E1 | true | true | true | false | true |
| E3 | true | true | true | false | true |
| E4 | true | true | true | false | true |
| E5 | true | true | true | false | true |

## 6. Embedding Drift Audit
- Embedding files exist for current_inner_val, db1_inner_val, and db1_final_diagnostic; no NaN embedding values were found.
| experiment | split_pair | centroid_l2 | cosine_distance | std_ratio |
| --- | --- | --- | --- | --- |
| E1 | current_inner_val vs db1_inner_val | 90.960291 | 1.658424 | 1.253118 |
| E1 | current_inner_val vs db1_final_diagnostic | 94.782368 | 1.750996 | 1.335671 |
| E3 | current_inner_val vs db1_inner_val | 87.541797 | 1.580786 | 1.199931 |
| E3 | current_inner_val vs db1_final_diagnostic | 88.941745 | 1.656751 | 1.227663 |
| E4 | current_inner_val vs db1_inner_val | 86.036826 | 1.538466 | 1.256156 |
| E4 | current_inner_val vs db1_final_diagnostic | 89.084080 | 1.646020 | 1.260364 |
| E5 | current_inner_val vs db1_inner_val | 75.832207 | 1.546382 | 1.154101 |
| E5 | current_inner_val vs db1_final_diagnostic | 76.422469 | 1.652773 | 1.199238 |

## 7. Decision
- continue_acp_direction: false
- reason: false: diagnostic collapse is an evaluator/reporting bug, but dev-balanced candidate selection still does not beat E0 and dev behavior shows threshold replay/calibration drift.
- candidate_ready_for_freeze: false
- candidate_ready_for_db2: false

## 8. Safety
- training_run: false
- old Week8C files modified: false
- DB2 accessed/evaluated: false
- DB1 final used for training/threshold/selection: false
- external download/network: false
- deploy-ready claim: false
- fresh-validation claim: false
- py_compile passed: true

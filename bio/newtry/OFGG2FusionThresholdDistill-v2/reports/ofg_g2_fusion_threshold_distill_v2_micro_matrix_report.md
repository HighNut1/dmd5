# OFGG2FusionThresholdDistill-v2 Micro Matrix Report

## Safety
- final_test_used_for_training: `False`
- final_test_used_for_matrix_selection: `False`

## Development Selection
- dev_selected_candidate: `L4_l4h_s4_lr1e8_k256`

## Reference Final Evaluation
- reference_best_final_candidate: `L3_l4h_s4_lr5e8_k128`
- reference_best_final_d4_eer: `0.072376026272578`

## Candidate Rows

| candidate | scope | steps | lr | Final-D4 EER | full1024 | allpairs | unknown | revocation | deploy | status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| H1_baseline_no_train | none | 0 | 0.0 | 0.07242364532019703 | 0.07799671592775041 | 0.09170258620689656 | 8.210180623973729e-06 | 0.409233455657959 | True | baseline |
| H2_head_s2_lr1e7_k128 | head_only | 2 | 1e-07 | 0.07245320197044335 | 0.07799671592775041 | 0.09170258620689656 | 3.284072249589491e-06 | 0.40960172325372696 | True | evaluated |
| H3_head_s4_lr1e7_k128 | head_only | 4 | 1e-07 | 0.07251888341543515 | 0.07799671592775041 | 0.09166666666666666 | 3.284072249589491e-06 | 0.40935385316610334 | True | evaluated |
| H4_head_s4_lr5e8_k256 | head_only | 4 | 5e-08 | 0.07244170771756979 | 0.07799671592775041 | 0.09166666666666666 | 4.926108374384236e-06 | 0.40915290534496307 | True | evaluated |
| L2_l4h_s2_lr5e8_k128 | layer4_head | 2 | 5e-08 | 0.07250574712643679 | 0.07799671592775041 | 0.09170258620689656 | 1.6420361247947455e-06 | 0.4099075198173523 | True | evaluated |
| L3_l4h_s4_lr5e8_k128 | layer4_head | 4 | 5e-08 | 0.072376026272578 | 0.07799671592775041 | 0.09181034482758621 | 0.0 | 0.40947301775217054 | True | evaluated |
| L4_l4h_s4_lr1e8_k256 | layer4_head | 4 | 1e-08 | 0.07241543513957306 | 0.07799671592775041 | 0.09170258620689656 | 3.284072249589491e-06 | 0.40882905304431916 | True | evaluated |

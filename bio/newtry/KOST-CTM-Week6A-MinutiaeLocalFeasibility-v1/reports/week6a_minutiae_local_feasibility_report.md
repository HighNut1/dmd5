# Week6A Minutiae / Local Descriptor Feasibility Report

## 1. Resource Audit
- missing required: []
- read only: true
- DB2 accessed: false

## 2. Tool Availability / Manual Gate
- NBIS/MINDTCT: false
- SourceAFIS: false
- OpenCV ORB: true
- SIFT: true
- manual gate present: false
- external tools used: false

## 3. DB1 Image Loader
- images: 800
- fingers: 100
- pair counts: {'calibration': 28680, 'final_allpairs': 51040, 'final_test': 51040, 'validation': 28680}
- image sizes: {'388x374': 800}
- DB1 status: diagnostic_observed_not_fresh
- DB2 accessed: false

## 4. Minutiae / Keypoint Extraction
- minutiae extractor: gated_off_or_unavailable
- mean minutiae count: 0.000000
- ORB keypoints mean: 128.000000
- ORB failed images: 0

## 5. Local Patch / Graph Descriptors
- patch descriptor: HOG-like 4x4x8 plus raw 8x8 intensity
- patches per image mean: 48.000000
- graph source: opencv_orb_keypoints_fallback
- graph descriptor dim: 50

## 6. Local Score Development Eval
| score_name | dev_eer | dev_balanced | db1_diag_eer | db1_diag_balanced | stable |
| --- | --- | --- | --- | --- | --- |
| S1_ORB_match_ratio | 0.373276 | 0.372419 | 0.371636 | 0.371557 | True |
| S2_MinPatch_HOG_match | 0.379689 | 0.382322 | 0.372158 | 0.370355 | True |
| S3_MinGraph_consistency | 0.437374 | 0.437832 | 0.425897 | 0.423589 | True |
| S4_LocalHybrid_ORB_Graph | 0.379779 | 0.380987 | 0.370534 | 0.368930 | True |
| global_KOST | 0.104761 | 0.108646 | 0.124103 | 0.122997 | True |

## 7. DB1 Diagnostic Eval
DB1 final is diagnostic-only and is not used for selection.

## 8. Global-Local Hybrid
| score_name | dev_eer | dev_balanced | db1_diag_eer | improvement_vs_global |
| --- | --- | --- | --- | --- |
| global_only | 0.104761 | 0.104761 | 0.124103 | 0.000000 |
| best_local_only | 0.373276 | 0.373276 | 0.371636 | -0.247533 |
| hybrid_50_50 | 0.142989 | 0.142989 | 0.160716 | -0.036613 |
| hybrid_30local_70global | 0.125567 | 0.125567 | 0.139961 | -0.015858 |
| hybrid_70local_30global | 0.202385 | 0.202385 | 0.210716 | -0.086613 |

## 9. Complementarity
- selected local score: S1_ORB_match_ratio
- Pearson: 0.041981
- Spearman: 0.058672
- local fixes global false rejects: 62
- local fixes global false accepts: 4032
- hard genuine overlap: 71
- dangerous impostor overlap: 2320

## 10. Protection Feasibility
| option | KOST-compatible | storage cost | leakage risk | complexity | recommendation |
| --- | --- | --- | --- | --- | --- |
| A_per_minutia_descriptor_hashing_key_gated_storage | partial | high | medium_high | high | do_not_start_here |
| B_bag_of_local_descriptor_vector_to_KOST_transform | yes | medium | medium | medium | best Week6B prototype if signal exists |
| C_graph_histogram_vector_to_KOST_KG | yes | low | medium_low | low_medium | safe companion branch |
| D_token_level_KOST_KG_with_quorum | yes_but_complex | high | medium_high | very_high | defer_until_local_signal_is_strong |
| E_secure_sketch_or_fuzzy_extractor_wrapper | external_wrapper | medium_high | unknown_until_formalized | very_high | paper-discussion only for now |

## 11. Decision
- local_descriptor_potential: false
- minutiae_tooling_blocked: false
- recommended_next: C. Pivot to new backbone/local-supervised training
- ready_for_week6B: false

## Safety Notes
- old directories modified: false
- training run: false
- DB2 accessed/evaluated: false
- DB1 final used for selection: false
- external tools used without gate: false
- deploy claim: false
- local score names: ['S1_ORB_match_ratio', 'S2_MinPatch_HOG_match', 'S3_MinGraph_consistency', 'S4_LocalHybrid_ORB_Graph']

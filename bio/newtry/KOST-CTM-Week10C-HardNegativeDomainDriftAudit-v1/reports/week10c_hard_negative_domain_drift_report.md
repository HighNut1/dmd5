# Week10C Hard-Negative / Domain Drift Audit Report

## Scope / Safety
- training_run: False
- DB2_accessed: False
- DB1_final_used_for_training: False
- DB1_final_used_for_selection: False
- old_directories_modified: False
- protocol: Week9F native 3-fold; Week9I expanded 5-fold supplemental only

## Source Classifier
- embedding_source_auc: 0.790582
- binary_source_auc: 0.848669
- Week9I supplemental embedding_source_auc_mean: 0.997439

## Domain / Error Summary
- cross_source_hard_negative_enrichment: 0.125000
- fold GAR std: 0.030133
- fold FAR std: 0.006518
- top5 accepted-impostor endpoint share: 0.615578
- top10pct rejected-genuine endpoint share: 0.597344

## Top Hard-Negative Rows
| fold | scope | accepted | score | left | right |
| ---: | --- | --- | ---: | --- | --- |
| 0 | current | True | 1.000000 | FVC2004train::train::008 | FVC2004train::train::021 |
| 0 | current | True | 1.000000 | FVC2004train::train::008 | FVC2004train::train::021 |
| 0 | current | True | 1.000000 | FVC2004train::train::008 | FVC2004train::train::021 |
| 0 | current | True | 1.000000 | FVC2004train::train::008 | FVC2004train::train::021 |
| 0 | current | True | 1.000000 | FVC2004train::train::008 | FVC2004train::train::021 |
| 0 | current | True | 1.000000 | FVC2004train::train::008 | FVC2004train::train::021 |
| 0 | current | True | 1.000000 | FVC2004train::train::008 | FVC2004train::train::021 |
| 0 | current | True | 1.000000 | FVC2004train::train::008 | FVC2004train::train::021 |
| 0 | current | True | 1.000000 | FVC2004train::train::008 | FVC2004train::train::021 |
| 0 | current | True | 1.000000 | FVC2004train::train::008 | FVC2004train::train::021 |

## Top Identity Error Rows
| identity | accepted endpoints | rejected endpoints |
| --- | ---: | ---: |
| current::FVC2004train::train::016 | 80 | 2028 |
| current::FVC2004train::train::033 | 72 | 1432 |
| current::FVC2004train::train::008 | 38 | 1790 |
| current::FVC2004train::train::021 | 28 | 1982 |
| db1::9 | 27 | 36 |
| db1::82 | 19 | 26 |
| db1::13 | 18 | 46 |
| db1::23 | 18 | 46 |
| db1::21 | 12 | 20 |
| db1::33 | 11 | 42 |

## Decision
- domain_drift_actionable: True
- hard_negative_cluster: True
- identity_tail_cluster: True
- fold_variance_warning: True
- recommended_week11_modules: `{"hard_negative_mining": true, "quality_filtering": true, "source_balanced_sampler": true, "source_consistency_loss": true, "tail_identity_weighting": true}`
- allow_week10e_spec: True

- DB1 final is not used for selection; no DB2 access, training, freeze, or DB2-ready claim is made.

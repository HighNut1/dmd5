# KOST-CTM Week4B Local-Region Feasibility Report

## 1. Resource Audit
- DB1 image paths: `True`
- G2/H1 model resources: G2 `True`, H1 `True`
- Existing region code: `['RAB-CTM', 'RAB-Align-v1', 'Fingerprint-MultiView-Feature-Fusion', 'Auxiliary-Enhanced-Global-Representation']`
- DB2 accessed: `False`
- Missing required: `[]`

## 2. Selected Dims Sanity
- True Final-D4 dims found: `True`
- Week4A selected dims caveat: `True`
- Action needed: Use true Final-D4 mask for future selected-dim audits; do not rerun Week4A automatically.

## 3. Feature Map Audit
- G2 feature map available: `False`
- H1 feature map available: `False`
- Recommended layer: `None`
- Featuremap token feasible: `False`

## 4. Patch Token Feasibility
- Patch token feasible: `False`
- Featuremap token feasible: `False`
- Extracted token files: `[]`

## 5. Prebinary Block Token Baseline
| token_type | aggregation | dev_eer | dev_balanced | db1_diag_eer | improvement_vs_global |
| --- | --- | --- | --- | --- | --- |
| prebinary_full1024_16x64 | quorum_50pct | 0.187500 | 0.214440 | see diagnostic table | 0.010540 |
| prebinary_selected768_24x32 | quorum_50pct | 0.150081 | 0.219626 | see diagnostic table | 0.005353 |
| prebinary_full1024_16x64 | mean | 0.106542 | 0.222364 | see diagnostic table | 0.002616 |
| prebinary_full1024_16x64 | reliability_weighted | 0.106560 | 0.222625 | see diagnostic table | 0.002354 |
| prebinary_full1024_16x64 | trimmed_mean_20 | 0.105364 | 0.222977 | see diagnostic table | 0.002003 |
| prebinary_full1024_16x64 | global_local_hybrid_50_50 | 0.105337 | 0.224438 | see diagnostic table | 0.000541 |
| prebinary_selected768_12x64 | quorum_50pct | 0.211780 | 0.225032 | see diagnostic table | -0.000053 |
| prebinary_selected768_24x32 | trimmed_mean_20 | 0.104176 | 0.227983 | see diagnostic table | -0.003003 |

## 6. Local Region Dev Eval
| token_type | aggregation | dev_eer | dev_balanced | stability | improvement_vs_global | stable |
| --- | --- | --- | --- | --- | --- | --- |
| prebinary_full1024_16x64 | quorum_50pct | 0.187500 | 0.214440 | 0.062500 | 0.010540 | True |
| prebinary_selected768_24x32 | quorum_50pct | 0.150081 | 0.219626 | 0.041667 | 0.005353 | True |
| prebinary_full1024_16x64 | mean | 0.106542 | 0.222364 | 0.036129 | 0.002616 | True |
| prebinary_full1024_16x64 | reliability_weighted | 0.106560 | 0.222625 | 0.036331 | 0.002354 | True |
| prebinary_full1024_16x64 | trimmed_mean_20 | 0.105364 | 0.222977 | 0.039627 | 0.002003 | True |
| prebinary_full1024_16x64 | global_local_hybrid_50_50 | 0.105337 | 0.224438 | 0.040215 | 0.000541 | True |
| prebinary_selected768_12x64 | quorum_50pct | 0.211780 | 0.225032 | 0.000000 | -0.000053 | True |
| prebinary_selected768_24x32 | trimmed_mean_20 | 0.104176 | 0.227983 | 0.040568 | -0.003003 | True |
| prebinary_full1024_16x64 | median | 0.104877 | 0.229227 | 0.038687 | -0.004247 | True |
| prebinary_selected768_24x32 | reliability_weighted | 0.104895 | 0.229408 | 0.038770 | -0.004428 | True |

## 7. DB1 Diagnostic Eval
| token_type | aggregation | db1_diag_eer | db1_diag_balanced | improvement_vs_global | diagnostic_only |
| --- | --- | --- | --- | --- | --- |
| prebinary_full1024_16x64 | quorum_50pct | 0.233034 | 0.256034 | 0.006342 | True |
| prebinary_selected768_12x64 | quorum_50pct | 0.254466 | 0.257273 | 0.005102 | True |
| prebinary_selected768_24x32 | quorum_50pct | 0.194647 | 0.261813 | 0.000562 | True |
| prebinary_full1024_16x64 | median | 0.123436 | 0.261839 | 0.000537 | True |
| prebinary_full1024_16x64 | topk_min_25pct | 0.131070 | 0.263835 | -0.001459 | True |
| prebinary_selected768_24x32 | median | 0.126784 | 0.264061 | -0.001686 | True |
| prebinary_selected768_12x64 | median | 0.125677 | 0.265034 | -0.002659 | True |
| prebinary_full1024_16x64 | mean | 0.125857 | 0.265450 | -0.003075 | True |
| prebinary_selected768_12x64 | trimmed_mean_20 | 0.124960 | 0.265501 | -0.003125 | True |
| prebinary_full1024_16x64 | reliability_weighted | 0.126634 | 0.265907 | -0.003531 | True |

## 8. Security Implications
- Storage multiplier: `16`
- KG wrapper applicable: `True`
- Leakage risk: higher_surface_area_than_single_global_template; requires per-token key gating, permutation, and leakage audit
- Revocation implication: requires per-token versioned salts/keys and cross-version region unlinkability audit

## 9. Decision
- local_region_potential: `False`
- patch_route_feasible: `False`
- featuremap_route_feasible: `False`
- prebinary_block_route_feasible: `True`
- recommended_next: Week4C should not freeze a local-region KOST candidate yet; consider supervised local/backbone training or stronger local descriptors.

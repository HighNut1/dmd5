# Fresh Evaluation Matrix

This matrix freezes rows for future fresh validation. It does not run any evaluation.

## Required Rows

| Method | Purpose | Source | Metrics |
| --- | --- | --- | --- |
| H1_FinalD4_baseline | Existing protected baseline comparison. | CTM-chaotic/Final-D4-Freeze/final_d4_results.json | EER, FAR/FRR, balanced, threshold transfer where applicable |
| G2_score_oracle | Upper/reference score-oracle geometry anchor. | newtry/OFGG2ProtectedMatcher-SystemB-v1/results/g2_score_replay_report.json | reference EER, allpairs |
| KOST_v1_H2_hadamard_q8 | Orthogonal score-preserving predecessor without final key-gated/zNorm/T11 package. | newtry/KeyedOrthogonalScoreTemplate-CTM-v1/results/H2_hadamard_q8_m768 | EER, security diagnostics, threshold transfer |
| KOST_KG_H2_zNorm_T11_final | Frozen final candidate. | newtry/KOST-CTM-FinalCandidate-v1/results/final_candidate_metrics.json | all frozen primary metrics and security diagnostics |

## Optional Rows

| Method | Available | Purpose | Source |
| --- | --- | --- | --- |
| QCTF_SystemB_best | True | QCTF protected quantization baseline. | newtry/OFGG2ProtectedMatcher-SystemB-v1/results/systemb_eval_summary.json |
| KSP_CTM_best | True | KSP CountSketch baseline. | newtry/KeyedScoreProjection-CTM-v1/results/ksp_eval_summary.json |
| BioHashing_like_random_orthogonal_sign | False | Optional future implemented comparator; not currently required. | not implemented in current freeze |
| RandomProjection_q8 | False | Optional future simple random projection comparator; not currently required. | not implemented in current freeze |
| RandomPermutation_CTM | False | Optional future permutation-only comparator; not currently required. | not implemented in current freeze |

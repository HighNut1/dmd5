# HeadMarginDecorr-v1 Report

## Status

This scheme tested lightweight front-end refinement under the new `newtry` sandbox. The shared evaluator first reproduced the R0/Final-D4 baseline exactly.

## Baseline Reproduction

- full1024 gate EER: `0.07816091954022988`
- allpairs EER: `0.0927801724137931`
- overlap proxy: `0.056689453124999956`
- Final-D4 weighted EER: `0.07289326765188835`
- unknown-key EER: `0.0`
- revocation unlinkability: `0.4090270671248436`

## Attempts

| Attempt | Step | full1024 | allpairs | overlap | Final-D4 | unknown | revocation | deploy |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| BQCTv3_stageB_loader_zero | 0 | 0.07816091954022988 | 0.09163074712643678 | 0.056689453124999956 | 0.07274712643678162 | 0.0 | 0.40953975677490234 | True |
| H1_headonly_balanced | 20 | 0.08308702791461413 | 0.09719827586206897 | 0.06938476562499996 | 0.08085385878489326 | 0.0 | 0.40828751742839814 | False |
| H2_headonly_gentle | 20 | 0.0799671592775041 | 0.09874281609195402 | 0.06840820312499996 | 0.08007060755336619 | 0.0 | 0.4092717418074608 | False |
| H3_all_tiny_margin_decorr | 12 | 0.0755336617405583 | 0.09012212643678161 | 0.0625 | 0.07742364532019705 | 0.0 | 0.41316303044557573 | False |
| H4_continue_bqctv3_ultratiny | 6 | 0.08292282430213464 | 0.09540229885057472 | 0.060595703124999956 | 0.08116584564860428 | 0.0 | 0.4103266236186027 | False |

## Findings

- Head-only updates are too destructive for the frozen D4 bit distribution, even with preservation.
- H3 improved full1024 and allpairs, but made selected Final-D4 weighted matching worse.
- Continuing from BQCT-v3 best also degraded quickly; no-train re-export proved the loader/export path itself is valid, so the degradation comes from the update, not the evaluator.
- Best valid candidate in this sandbox remains BQCT-v3 best re-eval: Final-D4 `0.07274712643678162`.

## Decision

- Do not continue HeadMarginDecorr-v1 as a primary improvement path.
- Keep BQCTv3Best-Reeval as the current strongest newtry candidate.
- Next high-value direction should be external supervised pretraining or OFG/prior injection, not more small head repair.


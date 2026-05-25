# FVC2006 Quick Diagnostic

- generated_at: 2026-05-25T19:57:24.334489+00:00
- dedup rows: 1680
- fingers: 140
- split: calibration 504, validation 504, final 672
- G2 baseline EER: 0.2237373737373737
- KOST zNorm/T11 adapter EER: 0.20531655844155847
- absolute delta EER: -0.01842081529581524
- relative reduction: 0.08233231215736836

| method | EER | FAR@threshold | FRR@threshold | balanced |
| --- | ---: | ---: | ---: | ---: |
| H1_hard768_baseline | 0.21726190476190477 | 0.21022727272727273 | 0.22321428571428573 | 0.21672077922077923 |
| G2_score_baseline | 0.2237373737373737 | 0.2135957792207792 | 0.23322510822510822 | 0.22341044372294372 |
| KOST_v1_q8_adapter | 0.22371257215007212 | 0.21361832611832612 | 0.23322510822510822 | 0.22342171717171716 |
| KOST_KG_zNorm_T11_adapter | 0.20531655844155847 | 0.013469516594516595 | 0.6436688311688312 | 0.3285691738816739 |

## Caveat

FVC2006 is listed in DataHub as external supervised data. Treat this as a quick cross-dataset diagnostic, not as a clean fresh-dataset paper result unless upstream training and tuning history prove FVC2006 was unused.

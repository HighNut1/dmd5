# CTM Paper-Style Results

## Experimental Setting

- Base model: `/root/autodl-tmp/cui/bio/chaotic_system_1/checkpoints/local_expansion/local_expansion_v2_best.pth`
- Evaluation beta: `31.0`
- Hash length: `1024` bits
- Tested CTM template lengths: `[384, 512, 768, 1024]`
- Protocols: `genuine_vs_unknown_key` and `genuine_vs_stolen_key`
- Important note: when `G=1024`, CTM key selection degenerates to selecting all bits, so `unknown-key` and `stolen-key` become effectively identical under this pipeline.

## Best Result Per Scheme

| Scheme | Best G | Match Bits | Unknown EER | Stolen EER | Unknown AUC | Stolen AUC | Genuine Mean | Unknown Mean | Stolen Mean | Mean Unknown EER | Mean Stolen EER |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Confidence-Weighted CTM | 1024 | 1024 | 8.867% | 8.867% | 0.967274 | 0.967274 | 0.182140 | 0.471248 | 0.471248 | 2.254% | 9.314% |
| Stable-Confidence Hybrid CTM | 1024 | 1024 | 8.867% | 8.867% | 0.967279 | 0.967279 | 0.182280 | 0.471847 | 0.471847 | 2.254% | 9.310% |
| Stable-Confidence Top-K CTM | 768 | 288 | 0.558% | 9.557% | 0.999966 | 0.966775 | 0.176647 | 0.499239 | 0.485456 | 3.091% | 9.844% |
| Raw Hamming CTM | 512 | 512 | 0.131% | 9.639% | 0.999987 | 0.964215 | 0.259905 | 0.499389 | 0.479918 | 2.570% | 9.807% |

## Best Result Per G

| G | Best by Stolen EER | Stolen EER | Unknown EER | Best by Unknown EER | Unknown EER | Stolen EER |
| ---: | --- | ---: | ---: | --- | ---: | ---: |
| 384 | Raw Hamming CTM | 9.951% | 0.411% | Confidence-Weighted CTM | 0.115% | 10.033% |
| 512 | Confidence-Weighted CTM | 9.015% | 0.000% | Confidence-Weighted CTM | 0.000% | 9.015% |
| 768 | Stable-Confidence Hybrid CTM | 9.294% | 0.033% | Stable-Confidence Hybrid CTM | 0.033% | 9.294% |
| 1024 | Confidence-Weighted CTM | 8.867% | 8.867% | Confidence-Weighted CTM | 8.867% | 8.867% |

## Distance Statistics Of Best Per-Scheme Result

| Scheme | Best G | Match Bits | Genuine Mean | Unknown Mean | Stolen Mean | Unknown-Genuine Gap | Stolen-Genuine Gap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Confidence-Weighted CTM | 1024 | 1024 | 0.182140 | 0.471248 | 0.471248 | 0.289108 | 0.289108 |
| Stable-Confidence Hybrid CTM | 1024 | 1024 | 0.182280 | 0.471847 | 0.471847 | 0.289567 | 0.289567 |
| Stable-Confidence Top-K CTM | 768 | 288 | 0.176647 | 0.499239 | 0.485456 | 0.322592 | 0.308809 |
| Raw Hamming CTM | 512 | 512 | 0.259905 | 0.499389 | 0.479918 | 0.239484 | 0.220013 |

## Main Findings

- Best overall by stolen-key EER: `Confidence-Weighted CTM` at `G=1024`, with `stolen EER=8.867%` and `unknown EER=8.867%`.
- Best overall by unknown-key EER: `Confidence-Weighted CTM` at `G=512`, with `unknown EER=0.000%` and `stolen EER=9.015%`.
- For practical CTM comparison, `G=512` and `G=768` are more informative than `G=1024`, because `G=1024` removes user-specific randomness from key selection.

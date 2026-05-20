# bio/new 实验汇总

| Rank | Scheme | Metric | Bits | EER | AUC | Genuine Mean | Impostor Mean | Margin |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | stable_confidence_top384 | stability_confidence_topk_hamming | 384 | 8.671% | 0.969365 | 0.062082 | 0.464184 | 0.402103 |
| 2 | stable_confidence_hybrid | stability_confidence_weighted_hamming | 1024 | 8.736% | 0.969962 | 0.164386 | 0.473493 | 0.309107 |
| 3 | confidence_weighted_hamming | confidence_weighted_hamming | 1024 | 8.764% | 0.969956 | 0.164247 | 0.472907 | 0.308660 |
| 4 | raw_hamming_1024 | normalized_hamming | 1024 | 9.027% | 0.968523 | 0.242656 | 0.480207 | 0.237551 |

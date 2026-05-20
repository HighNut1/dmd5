# CTM Model Comparison Report

## Best Cases

- Best basic CTM: `basic_ctm_more` at `G=768` with `EER=0.751%` and `AUC=0.9989`.
- Best raw 1024-bit: `stage_annealing` with `EER=9.529%` and `AUC=0.9655`.
- Best unknown-key: `zero_margin` at `G=768` with `EER=0.000%` and `AUC=1.0000`.
- Best stolen-key: `stage_annealing` at `G=512` with `EER=10.493%` and `AUC=0.9597`.

## Basic CTM

| Model | G | EER | AUC | Genuine Mean | Impostor Mean |
|---|---:|---:|---:|---:|---:|
| basic_ctm_more | 128 | 4.436% | 0.9912 | 0.2679 | 0.5004 |
| basic_ctm_more | 256 | 1.336% | 0.9956 | 0.2694 | 0.4983 |
| basic_ctm_more | 512 | 0.862% | 0.9989 | 0.2666 | 0.4983 |
| basic_ctm_more | 768 | 0.751% | 0.9989 | 0.2667 | 0.4978 |
| basic_ctm_more | 1024 | 10.061% | 0.9630 | 0.2665 | 0.4643 |

## Optimized Models

| Model | Scenario | G | EER | AUC | Genuine Mean | Other Mean |
|---|---|---:|---:|---:|---:|---:|
| zero_margin | raw_1024bit | 1024 | 11.667% | 0.9500 | 0.2445 | 0.4030 |
| zero_margin | unknown_key | 128 | 2.184% | 0.9974 | 0.2549 | 0.4993 |
| zero_margin | unknown_key | 256 | 1.166% | 0.9996 | 0.2504 | 0.4982 |
| zero_margin | unknown_key | 512 | 0.476% | 0.9998 | 0.2523 | 0.4974 |
| zero_margin | unknown_key | 768 | 0.000% | 1.0000 | 0.2518 | 0.4956 |
| zero_margin | unknown_key | 1024 | 11.560% | 0.9487 | 0.2521 | 0.4032 |
| zero_margin | stolen_key | 128 | 16.519% | 0.9172 | 0.2549 | 0.4055 |
| zero_margin | stolen_key | 256 | 13.826% | 0.9371 | 0.2504 | 0.4047 |
| zero_margin | stolen_key | 512 | 11.248% | 0.9458 | 0.2523 | 0.4030 |
| zero_margin | stolen_key | 768 | 11.626% | 0.9484 | 0.2518 | 0.4029 |
| zero_margin | stolen_key | 1024 | 11.560% | 0.9487 | 0.2521 | 0.4032 |
| stage_annealing | raw_1024bit | 1024 | 9.529% | 0.9655 | 0.2613 | 0.4646 |
| stage_annealing | unknown_key | 128 | 4.992% | 0.9883 | 0.2738 | 0.4982 |
| stage_annealing | unknown_key | 256 | 1.938% | 0.9961 | 0.2754 | 0.4998 |
| stage_annealing | unknown_key | 512 | 0.936% | 0.9993 | 0.2712 | 0.4991 |
| stage_annealing | unknown_key | 768 | 0.969% | 0.9996 | 0.2728 | 0.4990 |
| stage_annealing | unknown_key | 1024 | 11.494% | 0.9569 | 0.2743 | 0.4648 |
| stage_annealing | stolen_key | 128 | 14.253% | 0.9361 | 0.2738 | 0.4644 |
| stage_annealing | stolen_key | 256 | 13.251% | 0.9478 | 0.2754 | 0.4646 |
| stage_annealing | stolen_key | 512 | 10.493% | 0.9597 | 0.2712 | 0.4658 |
| stage_annealing | stolen_key | 768 | 10.952% | 0.9579 | 0.2728 | 0.4649 |
| stage_annealing | stolen_key | 1024 | 11.494% | 0.9569 | 0.2743 | 0.4648 |
| intra_consistency | raw_1024bit | 1024 | 12.399% | 0.9529 | 0.2348 | 0.4535 |
| intra_consistency | unknown_key | 128 | 3.793% | 0.9826 | 0.2396 | 0.4991 |
| intra_consistency | unknown_key | 256 | 2.430% | 0.9920 | 0.2459 | 0.4989 |
| intra_consistency | unknown_key | 512 | 1.281% | 0.9974 | 0.2394 | 0.4987 |
| intra_consistency | unknown_key | 768 | 1.018% | 0.9985 | 0.2430 | 0.4976 |
| intra_consistency | unknown_key | 1024 | 12.348% | 0.9490 | 0.2437 | 0.4532 |
| intra_consistency | stolen_key | 128 | 13.924% | 0.9300 | 0.2396 | 0.4531 |
| intra_consistency | stolen_key | 256 | 13.383% | 0.9402 | 0.2459 | 0.4532 |
| intra_consistency | stolen_key | 512 | 11.921% | 0.9479 | 0.2394 | 0.4526 |
| intra_consistency | stolen_key | 768 | 12.332% | 0.9497 | 0.2430 | 0.4527 |
| intra_consistency | stolen_key | 1024 | 12.348% | 0.9490 | 0.2437 | 0.4532 |
| intra_outer | raw_1024bit | 1024 | 9.745% | 0.9628 | 0.2389 | 0.4782 |
| intra_outer | unknown_key | 128 | 6.552% | 0.9850 | 0.2500 | 0.5002 |
| intra_outer | unknown_key | 256 | 4.959% | 0.9805 | 0.2557 | 0.4989 |
| intra_outer | unknown_key | 512 | 1.182% | 0.9987 | 0.2495 | 0.4994 |
| intra_outer | unknown_key | 768 | 1.790% | 0.9967 | 0.2511 | 0.4991 |
| intra_outer | unknown_key | 1024 | 11.412% | 0.9550 | 0.2514 | 0.4781 |
| intra_outer | stolen_key | 128 | 13.481% | 0.9403 | 0.2500 | 0.4754 |
| intra_outer | stolen_key | 256 | 12.808% | 0.9403 | 0.2557 | 0.4786 |
| intra_outer | stolen_key | 512 | 12.184% | 0.9570 | 0.2495 | 0.4779 |
| intra_outer | stolen_key | 768 | 11.412% | 0.9547 | 0.2511 | 0.4779 |
| intra_outer | stolen_key | 1024 | 11.412% | 0.9550 | 0.2514 | 0.4781 |

## Best By G

### Unknown Key

- `G=128`: `zero_margin` with `EER=2.184%`, `AUC=0.9974`.
- `G=256`: `zero_margin` with `EER=1.166%`, `AUC=0.9996`.
- `G=512`: `zero_margin` with `EER=0.476%`, `AUC=0.9998`.
- `G=768`: `zero_margin` with `EER=0.000%`, `AUC=1.0000`.
- `G=1024`: `intra_outer` with `EER=11.412%`, `AUC=0.9550`.

### Stolen Key

- `G=128`: `intra_outer` with `EER=13.481%`, `AUC=0.9403`.
- `G=256`: `intra_outer` with `EER=12.808%`, `AUC=0.9403`.
- `G=512`: `stage_annealing` with `EER=10.493%`, `AUC=0.9597`.
- `G=768`: `stage_annealing` with `EER=10.952%`, `AUC=0.9579`.
- `G=1024`: `intra_outer` with `EER=11.412%`, `AUC=0.9550`.


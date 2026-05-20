# Experiment Line Comparison

- Generated at: `2026-04-19 04:59:52 UTC`
- Output JSON: `/root/autodl-tmp/cui/bio/results/version_control/experiment_line_comparison_summary.json`

## Coverage

- `annealing`: 6 fixed-evaluation summaries
- `chaotic_system`: 3 fixed-evaluation summaries
- `chaotic_system_1`: 2 fixed-evaluation summaries

## Best Cases

- Best raw EER overall: `chaotic_system_1 / local_expansion_v2` with `raw EER=9.027%` and `AUC=0.9685`.
- Best mean unknown-key EER overall: `chaotic_system_1 / local_expansion_v2` with `mean unknown EER=0.115%`.
- Best mean stolen-key EER overall: `chaotic_system_1 / local_expansion_v2` with `mean stolen EER=9.819%`.

### G=512

- Best unknown-key EER: `chaotic_system_1 / local_expansion_v2` with `EER=0.131%`.
- Best stolen-key EER: `chaotic_system_1 / local_expansion_v2` with `EER=9.639%`.

### G=768

- Best unknown-key EER: `annealing / zero_margin_v1` with `EER=0.000%`.
- Best stolen-key EER: `chaotic_system_1 / local_expansion_v2` with `EER=10.000%`.

## Comparison Table

| Family | Experiment | Raw EER | Raw AUC | U@512 | S@512 | U@768 | S@768 | Mean U | Mean S | Source |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| annealing | stage_annealing_v1 | 9.529% | 0.9655 | 0.936% | 10.493% | 0.969% | 10.952% | 4.066% | 12.089% | `results/stage_annealing_eval/stage_annealing_v1_test_summary.json` |
| annealing | intra_outer_v1 | 9.745% | 0.9628 | 1.182% | 12.184% | 1.790% | 11.412% | 5.179% | 12.259% | `results/intra_outer_eval/intra_outer_v1_test_summary.json` |
| annealing | stage_margin_decorr_v2 | 11.013% | 0.9592 | 1.133% | 12.053% | 0.722% | 11.445% | 4.489% | 12.210% | `results/stage_margin_decorr_v2_eval/stage_margin_decorr_v1_test_summary.json` |
| annealing | stage_margin_decorr_v1 | 11.031% | 0.9557 | 1.281% | 11.051% | 0.985% | 11.363% | 4.161% | 12.079% | `results/stage_margin_decorr_eval/stage_margin_decorr_v1_test_summary.json` |
| annealing | zero_margin_v1 | 11.667% | 0.9500 | 0.476% | 11.248% | 0.000% | 11.626% | 3.077% | 12.956% | `results/zero_annealing_eval/zero_margin_v1_test_summary.json` |
| annealing | intra_consistency_v1 | 12.399% | 0.9529 | 1.281% | 11.921% | 1.018% | 12.332% | 4.174% | 12.782% | `results/intra_consistency_eval/intra_consistency_v1_test_summary.json` |
| chaotic_system | chaotic_ic_v1 | 10.392% | 0.9594 | 0.427% | 11.544% | 0.772% | 11.938% | 0.599% | 11.741% | `chaotic_system/results/chaotic_ic_eval/chaotic_ic_v1_test_summary.json` |
| chaotic_system | chaotic_zm_v1 | 10.665% | 0.9606 | 3.202% | 10.805% | 1.346% | 10.575% | 2.274% | 10.690% | `chaotic_system/results/chaotic_zm_eval/chaotic_zm_v1_test_summary.json` |
| chaotic_system | chaotic_base_v1 | 11.027% | 0.9579 | 2.660% | 12.611% | 1.741% | 11.938% | 2.200% | 12.274% | `chaotic_system/results/chaotic_base_eval/chaotic_base_v1_test_summary.json` |
| chaotic_system_1 | local_expansion_v2 | 9.027% | 0.9685 | 0.131% | 9.639% | 0.099% | 10.000% | 0.115% | 9.819% | `chaotic_system_1/results/local_expansion/local_expansion_v2_test_summary.json` |
| chaotic_system_1 | local_expansion_v1 | 10.000% | 0.9606 | 0.361% | 12.217% | 0.279% | 12.036% | 0.320% | 12.126% | `chaotic_system_1/results/local_expansion/local_expansion_v1_test_summary.json` |

## Best By Family

### annealing

- Best raw EER: `stage_annealing_v1` with `EER=9.529%`.
- Best mean unknown-key EER: `zero_margin_v1` with `EER=3.077%`.
- Best mean stolen-key EER: `stage_margin_decorr_v1` with `EER=12.079%`.

### chaotic_system

- Best raw EER: `chaotic_ic_v1` with `EER=10.392%`.
- Best mean unknown-key EER: `chaotic_ic_v1` with `EER=0.599%`.
- Best mean stolen-key EER: `chaotic_zm_v1` with `EER=10.690%`.

### chaotic_system_1

- Best raw EER: `local_expansion_v2` with `EER=9.027%`.
- Best mean unknown-key EER: `local_expansion_v2` with `EER=0.115%`.
- Best mean stolen-key EER: `local_expansion_v2` with `EER=9.819%`.


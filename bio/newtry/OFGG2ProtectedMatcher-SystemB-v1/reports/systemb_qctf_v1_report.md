# QCTF-SystemB-v1 Report

## G2 Replay
- formula: `0.05*g2_soft_b10_sel+0.95*g2_ternary_t02_sel`
- final EER expected / actual / diff: `0.06683087027914614` / `0.06683087027914614` / `0.0`
- allpairs expected / actual / diff: `0.09102011494252873` / `0.09102011494252873` / `0.0`
- replay pass: `True`

## Template Variants
| variant | protected/oracle | quant bins | mask threshold | selected dims | permutation | keyed bins | leakage flag |
|---|---|---:|---:|---|---|---|---|
| V0_replay_float_oracle | oracle | 0 | 0.02 | Final-D4/G768 | False | False | oracle_only_not_protected |
| V1_q8_conf_t02 | protected | 8 | 0.02 | Final-D4/G768 | False | False | quantized_confidence_warning |
| V2_q16_conf_t02 | protected | 16 | 0.02 | Final-D4/G768 | False | False | higher_confidence_leakage_warning |
| V3_q4_conf_t02 | protected | 4 | 0.02 | Final-D4/G768 | False | False | lower_confidence_leakage |
| V4_q8_conf_t02_perm | protected | 8 | 0.02 | Final-D4/G768 | True | False | permuted_quantized_confidence_warning |
| V5_q8_conf_t02_keyed_bins | protected | 8 | 0.02 | Final-D4/G768 | True | True | keyed_bins_expected_lower_linkability |

## Main Evaluation
| variant | final EER | allpairs | AUC | threshold | reference_sub7 | protected_pass |
|---|---:|---:|---:|---:|---|---|
| V0_replay_float_oracle | 0.06683087028 | 0.09102011494 | 0.9773711784 | -1.400106311 | True | False |
| V1_q8_conf_t02 | 0.07602627258 | 0.09163074713 | 0.9770154039 | -1.237000942 | False | False |
| V2_q16_conf_t02 | 0.0763546798 | 0.09170258621 | 0.9770310423 | -1.237671137 | False | False |
| V3_q4_conf_t02 | 0.07651888342 | 0.09403735632 | 0.97701384 | -1.237610102 | False | False |
| V4_q8_conf_t02_perm | 0.07602627258 | 0.09163074713 | 0.9770154039 | -1.237000942 | False | False |
| V5_q8_conf_t02_keyed_bins | 0.07602627258 | 0.09163074713 | 0.9770154039 | -1.237000942 | False | False |

## Threshold Transfer
| variant | dev threshold | final optimal | FAR@dev | FRR@dev | balanced | pass |
|---|---:|---:|---:|---:|---:|---|
| V0_replay_float_oracle | -3.877355337 | -1.400106311 | 0.000328407225 | 0.9619047619 | 0.325862069 | False |
| V1_q8_conf_t02 | -3.863930225 | -1.237000942 | 0.0001642036125 | 0.9619047619 | 0.3467980296 | False |
| V2_q16_conf_t02 | -3.86423111 | -1.237671137 | 0.0001642036125 | 0.9619047619 | 0.3467980296 | False |
| V3_q4_conf_t02 | -3.864381552 | -1.237610102 | 0.0001642036125 | 0.9619047619 | 0.3467980296 | False |
| V4_q8_conf_t02_perm | -3.863930225 | -1.237000942 | 0.0001642036125 | 0.9619047619 | 0.3467980296 | False |
| V5_q8_conf_t02_keyed_bins | -3.863930225 | -1.237000942 | 0.0001642036125 | 0.9619047619 | 0.3467980296 | False |

## Security
| variant | unknown EER | unknown pass | stolen EER | stolen sub7 | revocation | revocation pass |
|---|---:|---|---:|---|---:|---|
| V0_replay_float_oracle | 1 | False | 0.06683087028 | True | 0 | False |
| V1_q8_conf_t02 | 0.0380952381 | False | 0.07602627258 | False | 0 | False |
| V2_q16_conf_t02 | 0.0380952381 | False | 0.0763546798 | False | 0 | False |
| V3_q4_conf_t02 | 0.0380952381 | False | 0.07651888342 | False | 0 | False |
| V4_q8_conf_t02_perm | 0.0380952381 | False | 0.07602627258 | False | 0.4974826389 | True |
| V5_q8_conf_t02_keyed_bins | 0.0380952381 | False | 0.07602627258 | False | 0.4974826389 | True |

## Unlinkability / Leakage
| variant | linkability EER | unlinkability pass | confidence entropy | mask density | xversion conf corr | leakage flag |
|---|---:|---|---:|---:|---|---|
| V0_replay_float_oracle | 0 | False |  |  |  | leakage_fail_oracle_only |
| V1_q8_conf_t02 | 0 | False | 2.401993377 | 0.9693196615 | 1 | quantized_confidence_warning |
| V2_q16_conf_t02 | 0 | False | 3.393213417 | 0.9693196615 | 1 | higher_confidence_leakage_warning |
| V3_q4_conf_t02 | 0 | False | 1.438389684 | 0.9693196615 | 1 | lower_confidence_leakage |
| V4_q8_conf_t02_perm | 0.4625 | True | 2.401993377 | 0.9693196615 | 0.5 | permuted_quantized_confidence_warning |
| V5_q8_conf_t02_keyed_bins | 0.4625 | True | 2.401993377 | 0.9693196615 | key_remapped_not_directly_comparable | keyed_bins_expected_lower_linkability |

## Decision
- best oracle: `V0_replay_float_oracle`
- best protected variant: `V1_q8_conf_t02`
- any protected variant < 0.070: `False`
- security pass: `False`
- threshold transfer pass: `False`
- promote_systemb: `False`
- deploy_ready: `False`
- recommended next phase: `Only oracle is sub-7; protected quantization loses signal, redesign template.`
- decision option: `B`

## Safety
- old directories modified: `False`
- H1 checkpoint modified: `False`
- final test used for selection: `False`
- final test used for threshold/config: `False`

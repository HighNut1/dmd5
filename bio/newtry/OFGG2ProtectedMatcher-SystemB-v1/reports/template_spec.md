# QCTF-SystemB-v1 Template Spec

The template stores selected sign bits, ternary activity mask, and quantized confidence bins only.
V0 is an oracle replay and is not a protected/deployable template.

| variant | protected/oracle | quant bins | tau | selected dims | permutation | keyed bins | leakage flag |
|---|---|---:|---:|---|---|---|---|
| V0_replay_float_oracle | oracle | 0 | 0.02 | Final-D4/G768 | False | False | oracle_only_not_protected |
| V1_q8_conf_t02 | protected | 8 | 0.02 | Final-D4/G768 | False | False | quantized_confidence_warning |
| V2_q16_conf_t02 | protected | 16 | 0.02 | Final-D4/G768 | False | False | higher_confidence_leakage_warning |
| V3_q4_conf_t02 | protected | 4 | 0.02 | Final-D4/G768 | False | False | lower_confidence_leakage |
| V4_q8_conf_t02_perm | protected | 8 | 0.02 | Final-D4/G768 | True | False | permuted_quantized_confidence_warning |
| V5_q8_conf_t02_keyed_bins | protected | 8 | 0.02 | Final-D4/G768 | True | True | keyed_bins_expected_lower_linkability |

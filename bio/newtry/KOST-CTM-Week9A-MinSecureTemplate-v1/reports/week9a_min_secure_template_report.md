# Week9A Minimal Secure Template Report

## Scope / Safety
- training_run: False
- DB2_accessed: False
- DB1_final_used_for_training: False
- DB1_final_used_for_selection: False
- old_directories_modified: False
- external_download: False
- deploy_ready_claim: False

## Prototype
- construction: key-specific permutation/mask + repetition-code fuzzy commitment + SHA-256 final template
- selection rule: dev metrics only; DB1 final is diagnostic-only
- caveat: repetition FEC is a minimal prototype, not a formal cryptographic security proof

## GAR-Security Tradeoff
| variant | block | security_bits | dev_GAR | dev_FAR | dev_balanced | diag_GAR | diag_FAR | wrong_key | strict_security |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| A2_WALSH_BINARY768 | 8 | 96 | 0.011882 | 0.000030 | 0.494074 | 0.012500 | 0.000240 | 0.000000 | False |
| A2_WALSH_BINARY768 | 12 | 64 | 0.055990 | 0.000731 | 0.472371 | 0.057143 | 0.002624 | 0.000000 | False |
| A2_WALSH_BINARY768 | 16 | 48 | 0.101237 | 0.004356 | 0.451559 | 0.113393 | 0.008133 | 0.000000 | False |
| A2_WALSH_BINARY768 | 24 | 32 | 0.181478 | 0.023422 | 0.420972 | 0.233929 | 0.028466 | 0.000000 | False |
| A2_SIMHASH_RP768 | 8 | 96 | 0.011393 | 0.000061 | 0.494334 | 0.015179 | 0.000260 | 0.000000 | False |
| A2_SIMHASH_RP768 | 12 | 64 | 0.053874 | 0.001036 | 0.473581 | 0.059821 | 0.002624 | 0.000000 | False |
| A2_SIMHASH_RP768 | 16 | 48 | 0.104655 | 0.004691 | 0.450018 | 0.121429 | 0.008574 | 0.000000 | False |
| A2_SIMHASH_RP768 | 24 | 32 | 0.190430 | 0.023087 | 0.416329 | 0.236607 | 0.031550 | 0.000000 | False |

## Security Smoke
| variant | block | security_bits | wrong_key | no_key | unlinkability | revocability | link_gap |
| --- | ---: | ---: | ---: | ---: | --- | --- | ---: |
| A2_WALSH_BINARY768 | 8 | 96 | 0.000000 | 0.000000 | True | True | 0.003617 |
| A2_WALSH_BINARY768 | 12 | 64 | 0.000000 | 0.000000 | True | True | 0.003997 |
| A2_WALSH_BINARY768 | 16 | 48 | 0.000000 | 0.000000 | True | True | 0.001374 |
| A2_WALSH_BINARY768 | 24 | 32 | 0.000000 | 0.000000 | True | True | 0.003508 |
| A2_SIMHASH_RP768 | 8 | 96 | 0.000000 | 0.000000 | True | True | 0.001555 |
| A2_SIMHASH_RP768 | 12 | 64 | 0.000000 | 0.000000 | True | True | 0.001591 |
| A2_SIMHASH_RP768 | 16 | 48 | 0.000000 | 0.000000 | True | True | 0.001139 |
| A2_SIMHASH_RP768 | 24 | 32 | 0.000000 | 0.000000 | True | True | 0.001899 |

## Decision
- best_dev_recovery_variant: A2_SIMHASH_RP768
- best_dev_recovery_block_size: 24
- best_dev_recovery_security_bits: 32
- best_dev_GAR/FAR: 0.190430 / 0.023087
- best_diag_GAR/FAR_diagnostic_only: 0.236607 / 0.031550
- best_wrong_key_accept: 0.000000
- any_strict_security_pass: False
- prototype_feasible: True
- candidate_ready_for_freeze: False
- candidate_ready_for_db2: False
- continue_secure_template_direction: True
- needs_bit_stability_improvement: True
- next_step: Improve stable bit selection or stronger ECC before any training or DB2 use.

## Verification
- py_compile_passed: True

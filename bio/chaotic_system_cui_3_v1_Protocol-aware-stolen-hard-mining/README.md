# Protocol-Aware Stolen Hard Mining

This experiment starts from the current best v1 raw hash model and mines hard
stolen-key pairs under the final CTM protocol:

- `template_mode=raw_xor_key_mask`
- `distance_mode=confidence_hamming`
- `select_bits=768`
- `confidence_power=2.0`

The baseline folders are treated as read-only:

- `/root/autodl-tmp/cui/bio/chaotic_system_cui_3`
- `/root/autodl-tmp/cui/bio/chaotic_system_cui_3_v1`

Outputs for this experiment stay in this directory:

- `results/mining/`
- `checkpoints/`
- `results/embeddings/`
- `results/reports/`


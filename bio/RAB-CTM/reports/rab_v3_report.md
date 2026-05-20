# RAB-v3 Report

RAB-v3 wraps the block-wise template with KDF-derived per-block sub-keys for permutation, selected-bit masking, and XOR masking.

- same/stolen-key EER: 0.2266830870279146
- unknown-key EER: 0.031773399014778325
- revocation unlinkability proxy: 0.15239956974983215
- deploy guardrail pass: False

If EER improves without unknown-key and revocation guardrails, it is treated only as a diagnostic candidate.

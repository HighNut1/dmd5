# CTM-chaotic B-deploy

This experiment validates whether the current B-best reliability signal can be used without test-global statistics.

The original B result is a diagnostic setting: its reliability vector was computed from the full evaluation/test embedding set. That setting is useful for attribution and reproduction, but it is not a deploy recommendation.

B-deploy keeps the B-best selector family fixed:

- base embedding: `iter2_mix_embedding`
- selector: confidence-aware Chebyshev chaos selector
- `order=5`, `burn_in=100`, `G=768`
- `combine_mode=rank_fusion`
- weighted distance confidence: `abs(raw_embedding)`, per-sample mean-normalized, `confidence_power=2.0`

The deploy candidates remove test-global reliability:

- `R1_train_global` is the strictest deploy source. It computes reliability only from `train_embeddings.npz`.
- `R2_enrollment_only` is the system-available fallback. It uses only the enrollment impression from each test-protocol user/finger.
- `R3_train_plus_enrollment` fuses normalized train reliability with enrollment reliability.
- `R0_test_global_diagnostic` is used only to reproduce B-best and is not deploy allowed.
- `R4_random_reliability_control` is a non-deploy control.

This round does not train a model, does not change raw embeddings, does not change raw binary templates, and does not use a confidence gate or trainable chaos block.

If train embeddings are missing, interpret deploy evidence through `enrollment_only`. In this workspace the iter2 mix directory includes `train_embeddings.npz`, so train-global validation is run directly without checkpoint inference.


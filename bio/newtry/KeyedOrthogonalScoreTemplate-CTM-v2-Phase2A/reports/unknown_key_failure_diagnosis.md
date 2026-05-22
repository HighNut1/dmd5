# Unknown-key Failure Diagnosis

Wrong-key scores remain too compatible with same-family orthogonal score geometry. The key changes orientation, but the matcher still computes a score from two transformed numeric vectors, so wrong-key distributions do not collapse to pure non-match behavior.
- H2_hadamard_q8_m768: reason `transform_isometry_preserves_cross_key_similarity`, same-family unknown EER `0.438095`.
- H3_hadamard_q6_m768: reason `transform_isometry_preserves_cross_key_similarity`, same-family unknown EER `0.433333`.
- B2_block32_orthogonal_q6_m768: reason `transform_isometry_preserves_cross_key_similarity`, same-family unknown EER `0.347619`.

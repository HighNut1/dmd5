# Revocation Diagnosis

Revocation and unlinkability pass at the cross-version template level, while unknown-key still fails at matcher level. These are different surfaces: template-to-template cross-version linkage is weak, but the scoring function still accepts wrong-key transformed probes too often.
- H2_hadamard_q8_m768: revocation `0.584914`, linkability EER `0.529167`.
- H3_hadamard_q6_m768: revocation `0.589970`, linkability EER `0.529167`.
- B2_block32_orthogonal_q6_m768: revocation `0.569153`, linkability EER `0.533333`.

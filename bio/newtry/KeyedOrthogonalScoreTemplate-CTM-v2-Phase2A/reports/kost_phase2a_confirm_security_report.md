# KOST-CTM Phase2A Report

KOST Phase2A is diagnostic/frozen because previous final-reference results have been observed. Any formal deploy claim requires later frozen confirm or fresh held-out protocol.

## Frozen Registry
| candidate | transform | q_bits | M | block_size | source_v1_metric | frozen |
|---|---|---:|---:|---:|---:|---|
| H2_hadamard_q8_m768 | hadamard | 8 | 768 | None | 0.06420361248 | True |
| H3_hadamard_q6_m768 | hadamard | 6 | 768 | None | 0.06551724138 | True |
| B2_block32_orthogonal_q6_m768 | block_orthogonal | 6 | 768 | 32 | 0.06518883415 | True |

## Reproduce v1
| candidate | expected EER | actual EER | allpairs | unknown | stolen | revocation | pass |
|---|---:|---:|---:|---:|---:|---:|---|
| H2_hadamard_q8_m768 | 0.06420361248 | 0.06420361248 | 0.09015804598 | 0.4380952381 | 0.06420361248 | 0.5849143054 | True |
| H3_hadamard_q6_m768 | 0.06551724138 | 0.06551724138 | 0.09087643678 | 0.4333333333 | 0.06551724138 | 0.5899700284 | True |
| B2_block32_orthogonal_q6_m768 | 0.06518883415 | 0.06518883415 | 0.09155890805 | 0.3476190476 | 0.06518883415 | 0.5691534833 | True |

## Unknown-key Diagnosis
| candidate | same_family | wrong_user | wrong_component | wrong_inverse | key_agnostic | failure_reason |
|---|---:|---:|---:|---:|---:|---|
| H2_hadamard_q8_m768 | 0.4380952381 | 0.433047619 | 0.3954285714 | 0.46 | 0.06420361248 | transform_isometry_preserves_cross_key_similarity |
| H3_hadamard_q6_m768 | 0.4333333333 | 0.4286666667 | 0.392 | 0.455 | 0.06551724138 | transform_isometry_preserves_cross_key_similarity |
| B2_block32_orthogonal_q6_m768 | 0.3476190476 | 0.3498095238 | 0.3302857143 | 0.365 | 0.06518883415 | transform_isometry_preserves_cross_key_similarity |

## Threshold Shift
| candidate | dev_genuine_p95 | final_genuine_p95 | genuine_shift | dev_impostor_p5 | final_impostor_p5 | threshold_gap | diagnosis |
|---|---:|---:|---:|---:|---:|---:|---|
| H2_hadamard_q8_m768 | -4.444528532 | -1.141804844 | 3.302723688 | -0.8169029325 | -1.605746114 | -2.473257184 | dev split genuine tail is far easier than final; frozen dev threshold is too strict and yields FRR around 0.96 |
| H3_hadamard_q6_m768 | -4.444745851 | -1.137977976 | 3.306767875 | -0.8169041753 | -1.607286501 | -2.499599934 | dev split genuine tail is far easier than final; frozen dev threshold is too strict and yields FRR around 0.96 |
| B2_block32_orthogonal_q6_m768 | -4.441865969 | -1.135007614 | 3.306858355 | -0.8148595631 | -1.598575878 | -2.467194915 | dev split genuine tail is far easier than final; frozen dev threshold is too strict and yields FRR around 0.96 |

## Leakage
| candidate | NN top1 | soft_only | ternary_only | active_only | worst_component | reason |
|---|---:|---:|---:|---:|---|---|
| H2_hadamard_q8_m768 | 1 | 1 | 1 | 1 | soft | full-rank score-preserving vectors retain biometric nearest-neighbor geometry; key rotation does not remove within-version identifiability |
| H3_hadamard_q6_m768 | 1 | 1 | 1 | 1 | soft | full-rank score-preserving vectors retain biometric nearest-neighbor geometry; key rotation does not remove within-version identifiability |
| B2_block32_orthogonal_q6_m768 | 1 | 1 | 1 | 1 | soft | full-rank score-preserving vectors retain biometric nearest-neighbor geometry; key rotation does not remove within-version identifiability |

## Revocation
| candidate | revocation | linkability_EER | cross_version_same | cross_version_diff | diagnosis |
|---|---:|---:|---:|---:|---|
| H2_hadamard_q8_m768 | 0.5849143054 | 0.5291666667 | 0.5849143054 | 0.5 | revocation passes because version change randomizes orientation enough across stored templates; this does not contradict unknown-key failure because wrong-key matcher still computes numeric scores from compatible score-preserving vectors |
| H3_hadamard_q6_m768 | 0.5899700284 | 0.5291666667 | 0.5899700284 | 0.5 | revocation passes because version change randomizes orientation enough across stored templates; this does not contradict unknown-key failure because wrong-key matcher still computes numeric scores from compatible score-preserving vectors |
| B2_block32_orthogonal_q6_m768 | 0.5691534833 | 0.5333333333 | 0.5691534833 | 0.5 | revocation passes because version change randomizes orientation enough across stored templates; this does not contradict unknown-key failure because wrong-key matcher still computes numeric scores from compatible score-preserving vectors |

## Security Failure Attribution
- why_sub7_works: Full-rank orthogonal transforms preserve the G2 sufficient-statistic dot products; q8/q6 quantization keeps rank geometry close enough, and H2/H3/B2 remain reference sub-7.
- why_unknown_key_fails: The matcher still compares numeric transformed score vectors under wrong-key conditions. Orthogonal isometry and the active denominator leave too much compatible score structure, so wrong-key genuine scores do not collapse to pure impostor behavior.
- why_revocation_passes: Changing version/key rotates templates enough that direct cross-version template linkage is weak and revocation scores exceed the H1 guardrail.
- why_leakage_severe: Stored full-rank transformed vectors preserve nearest-neighbor biometric geometry; NN identification from stored template alone remains 1.0.
- conceptual_or_bug: `conceptual_not_implementation_bug`
- recommended_phase2b_mitigation: `A_key_gated_matcher`, secondary `B_non_invertible_block_dropout_then_E_threshold_protocol`

## Decision
- continue_to_phase2b: `True`
- stop_kost: `False`
- recommended_next_phase: Phase2B key-gated matcher plus non-invertible block dropout; keep H2/H3/B2 frozen as reference, do not broaden search.

## Safety
- old directories modified: `False`
- KOST-v1 modified: `False`
- final test used for new selection: `False`
- candidate registry pre-written: `True`

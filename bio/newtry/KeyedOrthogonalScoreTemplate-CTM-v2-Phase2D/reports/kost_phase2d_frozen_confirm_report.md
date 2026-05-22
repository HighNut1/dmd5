# KOST-CTM Phase2D Frozen Confirm Report

KOST Phase2D freezes the diagnostic-success protocol observed in Phase2C. Because final-reference results have already been observed, this run is confirmatory/diagnostic only and cannot by itself establish a formal deploy claim. Formal claim requires fresh held-out data or a previously unobserved frozen protocol.

## Frozen Protocol

- candidate: `H2_KG_shuffle_q8`
- score_variant: `z_norm`
- threshold_protocol: `T11_znorm_imp_far_0p010`
- target_far: `0.01`
- registry before eval: `True`

## Replay

- raw EER diff: `5.551115123125783e-17`; pass `True`
- z_norm MAE: `5.650191246784743e-17`; pass `True`
- T11 threshold diff: `0.0`; pass `True`

## Final Confirm

- final FAR/FRR: `0.07257799671592775` / `0.07142857142857142`
- balanced error: `0.0720032840722496`
- threshold pass: `True`
- reference EER: `0.06420361247947455`
- allpairs: `0.09015804597701149`

## Stability

- balanced CI95: `[0.05478235859060806, 0.08991127681841966]`
- FAR CI95: `[0.06604219207241968, 0.07901661745575067]`
- FRR CI95: `[0.03754947037597486, 0.10715825123152707]`
- bootstrap pass: `True`
- worst subgroup FAR: `0.15763546798029557`
- worst subgroup FRR: `0.5714285714285714`
- subgroup collapse: `False`

## Security

- unknown_pass: `True`
- stolen_sub7: `True`
- revocation_pass: `True`
- leakage_improved: `True`
- no-key NN top1: `0.0333333333333333`

## Fresh Protocol

- fresh_protocol_available: `False`
- can_form_fresh_confirm_without_leakage: `False`
- recommended plan: No clearly unused held-out protocol was found; use new data or freeze an externally defined split before any formal deploy claim.

## Decision

- phase2d_frozen_confirm_pass: `True`
- phase2d_stability_pass: `True`
- formal_deploy_claim_allowed: `False`
- recommended_next_phase: A. Frozen confirm passes; proceed to fresh held-out/protocol validation.

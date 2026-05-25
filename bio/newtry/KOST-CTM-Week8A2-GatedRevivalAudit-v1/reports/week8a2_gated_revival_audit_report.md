# KOST-CTM Week8A2 Gated Revival Audit Report

## 1. Resource Audit
- stages found: Week8A, Week7B, Week7A, Week6B, Week5A, Week5B, Week5B2, Week3B DB2 guardrail, FinalCandidate, ClaimAudit, SubmissionAssembly
- P1 anchor found: true
- P1 checkpoint found: false
- A2 checkpoint found: true
- DB2 accessed: false
- missing critical: []

## 2. External Gate v2
- default network download: false
- manual approval required: true
- allowed licenses: Apache-2.0, MIT, BSD-2-Clause, BSD-3-Clause, LGPL-2.1, LGPL-3.0
- weights/data separate approval: code, weights, data, generated_samples
- unknown license policy: license_unknown, no_license

## 3. P1 Frozen Anchor Policy
- P1 retained: true
- P1 role: frozen historical absolute anchor
- trainable: false
- overwritten/deleted: false
- future use: if direct P1 checkpoint is later recovered, create a new branch; do not overwrite P1 or A2 policy

## 4. Trainable Baseline Policy
- accepted trainable baseline: A2_local_guided_global_epoch1.5.pth
- A2 equals P1: false
- alternative baseline: rebuild strong global baseline
- comparison requirements: vs trainable baseline, vs P1 frozen anchor

## A2 Frozen Replay
- audit status: completed
- A2 route status: main_trainable_baseline
- export success: true
- DB1 dev EER / balanced: 0.250306 / 0.252735
- DB1 diagnostic EER / balanced: 0.331090 / 0.340217
- gap vs P1 diagnostic EER: 0.206987
- training_run: false
- DB2_accessed: false
- A2_not_P1_equivalent: true

## 5. Local Asset Rescan
- local assets found: 250
- local license files found: 65
- DB2 accessed: false

## 6. External Asset Candidates
| asset | expected_license | priority | risk | approval_needed | recommended_use |
| --- | --- | --- | --- | --- | --- |
| IMPOSE | unknown/to_verify | medium | high | True | synthetic fingerprint generation audit candidate |
| Clarkson Fingerprint Generator | research-only/to_verify | medium | high | True | controlled synthetic sample source if separately approved |
| SynFing / fingerprint-generator | MIT/BSD-family candidate, unverified | high | medium | True | synthetic sample generation after license/hash/notice capture |
| FPGAN-Control | unknown/to_verify | medium | high | True | generator/enhancer reference only unless approved |
| Synthetic Latent Fingerprint Generator | research-only/to_verify | low | high | True | latent synthesis only if separate approval |
| FpEnhancer / ULPrint | unknown/to_verify | medium | high | True | preprocessing/enhancement candidate |
| Fixed-length fingerprint extractors / DeepPrint-compatible repo | Apache-2.0/MIT/BSD candidate, unverified | high | medium | True | external fixed-length representation baseline if separately approved |
| FLARE dense descriptor | unknown/to_verify | medium | medium | True | dense descriptor comparison only if license allows |
| FDD dense descriptor | unknown/to_verify | medium | medium | True | dense descriptor comparison only if license allows |

## Asset Manifest Schema
- asset parts: code, weights, data, generated_samples
- approved assets manifest template written: true
- Week8B runtime source: approved manifest only

## 7. License Policy Audit
- allowed_after_manual_approval: 2
- needs_separate_approval: 2
- rejected_by_default: 0
- unknown: 5

## License Conflict Resolution
- written: true
- strictest interpretation: true
- repo license does not cover weights/data/generated samples automatically

## Privacy / Ethics Review
- privacy_ethics_review_pass: true
- internal_only: true
- release allowed: false
- external API upload allowed: false

## Release Scope Matrix
- release_scope_matrix_written: true
- scopes: internal_only, paper_only, reproducible_no_bundle, redistributable
- redistributable items: 0

## 8. Baseline Rebuild Feasibility
- A2 path: main_trainable_baseline
- rebuild strong baseline path: feasible=true
- recommended baseline: A2_local_guided_global_epoch1.5.pth as fastest non-P1-equivalent trainable start; rebuild strong global baseline as fallback

## 9. Revival Decision
- technical_line_reopen_possible: true
- recommended_technical_next: Week8B gated asset audit only; use approved_assets_manifest, no training until Week8C
- paper_parallel_required: true
- recommended_paper_next: Start Week9A failure-aware paper pack in parallel; do not depend on Week8B success

## 10. Week8B / Week9A Plans
- Week8B: plans/week8b_gated_asset_audit_plan.md
- Week9A: plans/week9a_parallel_paper_pack_plan.md

## Safety
- old directories modified: false
- DB2 accessed/evaluated: false
- training run: false
- external download performed: false
- P1 overwritten: false
- deploy-ready claim: false

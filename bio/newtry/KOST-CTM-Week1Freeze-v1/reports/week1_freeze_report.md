# KOST-CTM Week1Freeze-v1 Report

## A. Final Method Lock

- method: KOST-KG-H2-zNorm-T11
- candidate: H2_KG_shuffle_q8
- score variant: z_norm
- threshold protocol: T11_znorm_imp_far_0p010
- threshold: -2.097459635896624
- deploy_claim_ready: false
- fresh_validation_required: true

## B. Venue Strategy

Primary strategy: Computers & Security. Secondary strategy: Pattern Recognition. Conference backups: ACSAC and ESORICS. Stretch target: IEEE TIFS.

This is a strategy only; it does not claim that the current version already satisfies any venue.

## C. Data Inventory

- candidate dataset rows: 28
- clearly unused local candidates: 6
- matching/eval run: false

## D. Fresh Protocol Pre-registration

- protocol_id: P0_local_unused_fresh
- dataset: FVC2002_DB1
- fresh_protocol_available: true
- external_data_required: false
- preregistered_before_eval: true

## E. Fresh Evaluation Matrix

Required rows: H1_FinalD4_baseline, G2_score_oracle, KOST_v1_H2_hadamard_q8, KOST_KG_H2_zNorm_T11_final

Optional rows: QCTF_SystemB_best, KSP_CTM_best, BioHashing_like_random_orthogonal_sign, RandomProjection_q8, RandomPermutation_CTM

## F. Success Criteria

- primary fresh_reference_EER < 0.070
- threshold balanced <= 0.08
- unknown/stolen/revocation/leakage guardrails must pass
- final/fresh data cannot be used for selection

## G. No-tuning Policy

- no_new_candidate: true
- no_new_threshold: true
- no_z_norm_change: true
- no_final_or_fresh_tuning: true
- policy_written: true

## H. Artifact Hash Audit

- old artifacts hashed: 47
- Week1 source/config hashes: 16
- experiments run: false

## I. Risk Register

| Risk | Severity | Mitigation |
| --- | --- | --- |
| final reference already observed | high | Frame all current results as current-protocol frozen diagnostic evidence. |
| no fresh held-out validation yet | high | Freeze protocol before running any fresh evaluation. |
| strict reject depends on key/tag validation | high | State strict key/tag rejection assumption wherever unknown-key pass is discussed. |
| with-key invertibility risk remains | high | Do not claim protection against a correct-key adversary. |

## J. Decision

- week1_freeze_complete: true
- fresh_protocol_available: true
- external_data_required: false
- ready_for_fresh_validation: true
- ready_for_submission_without_fresh: false
- recommended_next: Manually confirm dataset freshness/licensing, then run the frozen fresh validation harness without tuning.

## Safety

- old directories modified: false
- new experiments run: false
- matcher/evaluator run: false
- candidates/protocols added: false
- final_test used for tuning: false

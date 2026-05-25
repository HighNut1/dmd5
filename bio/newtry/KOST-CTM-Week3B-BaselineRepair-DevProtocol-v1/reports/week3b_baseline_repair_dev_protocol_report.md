# KOST-CTM Week3B Baseline Repair and Dev Protocol Report

## 1. Resource Audit

- Week3A resources: 5 / 5
- Week2 resources: 10 / 10
- H1 artifacts: 10 / 10
- DB1 resources: 2 / 2
- DB2 resources: 1 / 1
- missing required: []

## 2. H1 Replay Gap Audit

- likely issue: selected_dims_or_final_d4_adapter_mismatch, pair_table_or_eer_adapter_mismatch
- high confidence issue found: True
- repair feasible: False
- proposed repair: Do not change H1 exporter. Embedding and full1024 replay match, so the gap most likely lives in Final-D4 selected-dim/evaluator adapter reconstruction. Repair requires exact historical Final-D4 evaluator/seed/selected-dim path evidence before recomputing.
- preprocess mismatch found: False

## 3. H1 Repair / Replay

- repair applied: False
- repair type: none
- expected EER: 0.07242364532019703
- actual EER: 0.07569786535303777
- expected allpairs: 0.09170258620689656
- actual allpairs: 0.09181034482758621
- h1_replay_repaired_pass: False

## 4. H1 DB1 Diagnostic Baseline

- status: not_run
- reason: H1 old-protocol replay is not repaired; DB1 diagnostic H1 baseline cannot be trusted.
- h1_db1_diagnostic_available: False
- diagnostic caveat: DB1_A is observed diagnostic data, not fresh confirm.

## 5. Alternative Baseline Plan

- needed: True
- recommended alternatives: Final-D4 from precomputed embeddings if exact historical evaluator can be verified, G2 oracle diagnostic with raw-exporter caveat, BioHashing-like random orthogonal sign baseline, RandomProjection_q8 baseline, RandomPermutation_CTM baseline, KOST_v1_H2 as method baseline
- limitations: None substitutes H1 deploy-like baseline exactly.; CCF-B still prefers a trusted H1 baseline or equivalent reproducible baseline.; G2 oracle remains diagnostic because raw exact replay is caveated.; KOST_v1_H2 is useful as a method baseline but not a deploy-like H1 baseline.

## 6. DB1 Diagnostic Protocol

- DB1 status: diagnostic_observed_not_fresh
- allowed uses: source feature domain shift analysis, active overlap analysis, threshold failure diagnosis, baseline comparison after repaired exporter, development of a new domain-generalization method only if future confirm uses a separate dataset
- forbidden uses: fresh confirm, final success claim, selecting final threshold for DB1 claim, hiding failure, tuning then reporting DB1 as fresh

## 7. DB2 Confirm Guardrail

- reserved dataset: FVC2002_DB2_A
- protected from eval: True
- manual gate required: True
- one-shot confirm required: True

## 8. Week3C Development Protocol

- development data allowed: current-protocol data, FVC2002_DB1_A diagnostic data
- DB2 excluded: True
- candidate themes: A:upstream feature robustness, B:preprocessing harmonization, C:active-overlap-aware KOST scoring, D:threshold calibration robustness, E:multi-domain calibration, F:alternative backbone/local-region method
- pre-registration requirements: candidate/version/threshold must be frozen before DB2 confirm

## 9. Risk Update

- H1 baseline gap status: unresolved
- risk count: 6

## 10. Decision

- h1_repair_status: blocked
- h1_db1_diagnostic_available: False
- db1_diagnostic_protocol_ready: True
- db2_confirm_guardrail_ready: True
- week3c_dev_protocol_ready: True
- ready_for_week3c: True
- recommended_next: Week3C can proceed, but CCF-B requires alternative trusted baseline or later H1 repair.

# Week2F Fresh Failure Attribution Report

## A. Protocol Integrity

- protocol_integrity_pass: True
- manual_gate_pass: True
- split_hash_unchanged: True
- final_not_used_for_threshold: True
- no_post_hoc_tuning: True
- H1 unavailable caveat present: True
- G2 diagnostic caveat present: True

## B. Fresh Dataset Quality

- image count: 800
- corrupted images: 0
- quality shift: not_obvious
- active count final-dev mean gap: -0.9343749999999318
- active count shift: small
- image size distribution: {'388x374': 800}

## C. Split Distribution

- final harder than dev: True
- final impostor more dangerous than dev: True
- final genuine p50 minus dev p50: -0.02131994197053816
- final impostor p50 minus dev p50: 0.01298227863975204
- pair construction issues: False

## D. Component Failure

| component | final EER |
| --- | --- |
| soft | 0.1233359088827839 |
| ternary | 0.12699461996336997 |
| fusion | 0.12678428342490844 |

- active overlap issue: True
- dominant failure component: source_feature_overlap_after_fusion
- G2 fresh score matches KOST v1: True

## E. Score Distribution

- fresh final method EER: 0.12410285027472528
- current-protocol reference EER: 0.06420361247947455
- fresh minus current EER: 0.059899237795250734
- fresh allpairs: 0.12410285027472528
- current-protocol allpairs: 0.09015804597701149
- score shift: fresh EER substantially higher than current-protocol reference
- hardest genuine pairs: figures_data/top_hardest_genuine_pairs.csv
- dangerous impostor pairs: figures_data/top_dangerous_impostor_pairs.csv

## F. Threshold Failure

- fresh T11 threshold: 0.44214113836081603
- final FAR: 0.017007211538461537
- final FRR: 0.5142857142857142
- balanced: 0.2656464629120879
- final EER threshold diagnostic only: 0.1837320851287878
- threshold gap: 0.25840905323202823
- final genuine accepted / rejected: 544 / 576
- final impostor false accepts: 849
- reason: The T11 impostor-tail threshold sits above a large fraction of final genuine scores; it preserves a low FAR but rejects many genuine pairs.

## G. Exporter / Domain Attribution

- exporter valid for KOST path: True
- preprocessing issue likely: False
- domain/source-feature generalization likely: True
- evidence: KOST-KG and zNorm/T11 old-protocol replay passed.; G2 diagnostic and KOST v1 fresh EER are both about 0.1268, indicating upstream source score overlap on FVC2002_DB1_A.; Final KOST-KG-zNorm only improves fresh EER slightly to about 0.1241.; Threshold FRR is high under the pre-registered T11 operating point.

## H. Security Failure

- unknown-key: True
- stolen-key EER: 0.12410285027472528
- stolen sub7: False
- revocation classification: adapter_limitation_or_unconfirmed_failure
- leakage classification: metric_unavailable_or_unconfirmed_failure
- security failure type: mixed: unknown-key passes; stolen-key is performance-driven; revocation/leakage are unavailable or unconfirmed failures

## I. Baseline Gap

- H1 fresh baseline available: False
- H1 old protocol replay pass: False
- secondary success vs H1 evaluable: False
- impact: Secondary success against H1 cannot be evaluated; do not compare final KOST to an unavailable H1 fresh baseline.
- recommended H1 next step: Repair or independently validate the H1 arbitrary-image exporter, then run a separate trusted H1 baseline report without changing KOST fresh results.

## J. Manuscript Implication

- update file: reports/manuscript_fresh_failure_update.md
- current-protocol result remains a current-protocol diagnostic result.
- fresh validation claim must say the pre-registered FVC2002_DB1_A run failed.
- no cross-dataset validation success or deployment claim is supported.

## K. Decision

- fresh_failure_confirmed: True
- likely_primary_cause: mixed
- threshold_failure_confirmed: True
- can_submit_CCFB_now: False
- recommended_next: Do not tune the current final candidate. Build a Week3 diagnostic plan, then decide whether to collect more fresh datasets or develop a new pre-registered domain-robust protocol.

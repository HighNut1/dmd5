# KOST-CTM Week3A Fresh Failure Response Report

## 1. Resource Audit

- Week2 resources: 12 / 12
- Week2F resources: 12 / 12
- Week1 resources: 7 / 7
- manuscript/final package resources: 4 / 4
- missing required: []

## 2. Fresh Failure Lock

- dataset: FVC2002_DB1_A
- protocol: P0_local_unused_fresh
- fresh failure confirmed: True
- final method fresh EER: 0.12410285027472528
- threshold balanced: 0.2656464629120879
- likely cause: mixed
- DB1 future status: diagnostic_observed_not_fresh

## 3. Claim Update

- current-protocol claim: allowed_with_diagnostic_caveat
- fresh validation claim: failed_on_FVC2002_DB1_A
- forbidden claims: fresh validation pending, fresh validation passed, cross-dataset validation success, deploy-ready, production-ready, formal security proof, generalized across FVC2002, FVC2002_DB1_A supports generalization
- recommended wording: KOST-KG-H2-zNorm-T11 achieves current-protocol frozen diagnostic success, but the first pre-registered fresh validation on FVC2002_DB1_A did not meet the success criteria. We therefore treat FVC2002_DB1_A as diagnostic failure evidence and require a new externally frozen validation protocol before stronger generalization claims.

## 4. CCF-B Readiness Reassessment

| venue | readiness_after_failure | blocker | required_repair | recommendation |
| --- | --- | --- | --- | --- |
| Computers & Security | low-medium | first fresh validation failed; security diagnostics incomplete | failure-aware framing or new passing fresh confirm plus trusted baseline | possible only as failure-aware protected matcher study, not cross-dataset success paper |
| Pattern Recognition | low | recognition generalization failed on FVC2002_DB1_A | new domain-robust method and multi/fresh dataset validation | delay until new confirm passes |
| ACSAC | low-medium | needs stronger threat model and honest fresh failure framing | security threat model, trusted baselines, fresh/failure framing | reframe as security failure-aware design if pursuing |
| ESORICS | low | formal/security contribution not strong enough with failed fresh validation | stronger threat model, broader validation, clearer security claims | delay or pivot substantially |
| IEEE TIFS stretch | very low | fresh generalization and security validation not established | new passing confirm, stronger baselines, broader threat/security analysis | do not submit current state |

## 5. H1 Baseline Repair Plan

- H1 replay issue: expected/actual EER 0.07242364532019703 / 0.07569786535303777
- fresh baseline impact: secondary_success vs H1 remains non-evaluable until trusted H1 replay is repaired
- repair steps: 6 planned steps

## 6. Next Fresh Dataset Reservation

- reserved dataset: FVC2002_DB2_A
- reserved path: data/processed/FVC2002/DB2_A
- not evaluated: True
- manual gate required: True
- why selected: deterministic priority after excluding observed FVC2002_DB1_A

## 7. Domain Generalization Roadmap

- recommended priority order: A, E, C, D, B, F
- options: A:Upstream feature robustness, B:Preprocessing harmonization, C:Active-overlap-aware KOST score, D:Threshold calibration robustness, E:Multi-dataset protocol, F:Alternative protected matcher / backbone

## 8. Manuscript Patch Plan

- patch plan file: manuscript_updates/manuscript_patch_plan_after_fresh_failure.md
- abstract/results/limitations/discussion/future-work updates required.

## 9. Risk Register Update

- high-risk items: 9
- examples: first fresh validation failed; fresh EER > 12%; threshold FRR > 50%; no trusted H1 fresh baseline; DB1_A no longer fresh confirm.

## 10. No-tuning Guardrail

- DB1 final cannot be used for tuning: True
- new confirm required: True
- threshold/candidate changes prohibited for frozen claim: True

## 11. Decision

- ready_for_ccfb_submission_now: False
- recommended next phase: Week3B: repair trusted H1 baseline and prepare domain-generalization development protocol; Week3C: develop pre-registered domain-robust feature/threshold strategy on development data only; Week3D: run new reserved fresh confirm dataset
- paper option recommendation: {'for_CCFB_target': 'B', 'for_lower_risk_workshop_or_technical_report': 'A', 'if_domain_shift_analysis_becomes_central': 'C'}

# ACP-KOST-v1 Week8C Final Report

## Goal
- week8c_goal: prove ACP direction beats A2 recoverable baseline under strict dev-only selection
- week8c_not_required_to_beat_p1: true
- p1_role: frozen absolute anchor only

## Resource / Safety
- phase: train
- blocking issue: false
- approved assets: 0
- DeepPrint/flx approved: false
- DB2 accessed: false
- DB1 final used for training: false
- DB1 final used for selection: false
- P1 used as initialization: false
- network access: false

## E0 Replay Hard Gate
- e0_replay_pass: true
- stop_reason: 
- E0 dev balanced: 0.252735
- E0 diagnostic balanced: 0.340217

## Experiment Registry
| experiment | name | status | training | max_steps |
| --- | --- | --- | --- | --- |
| E0 | A2 replay baseline | registered | False | 0 |
| E1 | A2 + ACP hash head | registered | True | 2000 |
| E2 | DeepPrint/flx baseline if approved | skipped_unapproved_asset | False | 0 |
| E3 | ACP + alignment | registered | True | 2000 |
| E4 | ACP + alignment + local branch | registered | True | 2000 |
| E5 | ACP + protected-domain token consistency | registered | True | 2000 |

## Dev Evaluation
| experiment | dev_balanced | improvement_vs_E0 | status |
| --- | --- | --- | --- |
| E0 | 0.252735 | 0.000000 | a2_replay_baseline |
| E1 | 0.277402 | -0.024666 | evaluated |
| E2 | nan | nan | skipped_unapproved_asset |
| E3 | 0.295214 | -0.042478 | evaluated |
| E4 | 0.287575 | -0.034839 | evaluated |
| E5 | 0.296108 | -0.043373 | evaluated |

## DB1 Diagnostic Evaluation
| experiment | diag_balanced | diagnostic_only | status |
| --- | --- | --- | --- |
| E0 | 0.340217 | True | a2_replay_evidence |
| E1 | 0.000000 | True | evaluated_on_frozen_checkpoint |
| E2 | nan | True | skipped_unapproved_asset |
| E3 | 0.000000 | True | evaluated_on_frozen_checkpoint |
| E4 | 0.000000 | True | evaluated_on_frozen_checkpoint |
| E5 | 0.000000 | True | evaluated_on_frozen_checkpoint |

## Security Audit
- correct/wrong/no-key outputs written: true
- linkability placeholder: non_claim
- MI placeholder: non_claim

## Decision
- stop_current_family: true
- stop_reason: no candidate beats A2 by at least 0.05 balanced on dev
- dev_overfit_warning_any: false
- candidate_ready_for_freeze: false
- candidate_ready_for_db2: false
- freeze_candidate: 

## Verification
- train phase command passed: true
- py_compile passed: true

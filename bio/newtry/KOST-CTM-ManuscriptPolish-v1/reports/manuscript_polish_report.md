# Manuscript Polish Report

## Generated Files

| file |
| --- |
| manuscript/kost_ctm_manuscript_polished.md |
| reports/section_polish_notes.md |
| tables/table_main_performance_with_caption.md |
| tables/table_security_with_caption.md |
| tables/table_threshold_with_caption.md |
| tables/table_ablation_history_with_caption.md |
| tables/table_claim_matrix_with_caption.md |
| figure_plan/figure_plan.md |
| figure_plan/figure_captions.md |
| citation_placeholders/citation_todo.md |
| reports/reviewer_risk_audit.md |
| checklist/submission_checklist.md |
| reports/input_resource_audit.json |
| reports/terminology_normalization_report.json |
| reports/final_consistency_check.json |
| reports/manuscript_polish_report.md |

## Claim Safety

- canonical_metrics_consistent: True
- forbidden_claim_found: False
- fresh_validation_caveat_present: True
- strict_reject_caveat_present: True
- deploy_claim_ready: false

## Reviewer Risks

| risk | level | where addressed | recommended wording | extra evidence |
| --- | --- | --- | --- | --- |
| final reference already observed | high | Abstract, Evaluation Protocol, Limitations | current-protocol frozen diagnostic success only | fresh held-out or external validation with the frozen harness |
| no fresh held-out validation | high | Abstract, Threshold Transfer, Limitations, Conclusion | fresh held-out validation required | pre-registered split or external dataset before viewing results |
| strict reject depends on key/tag validation | high | Method, Security and Leakage Analysis | unknown-key success under strict key/tag rejection | implementation-level key/tag validation tests and failure-mode checks |
| with-key invertibility risk | high | Security and Leakage Analysis, Limitations | with-key access can recover canonical alignment | explicit stolen-key threat model and inversion-risk experiments |
| zNorm/T11 diagnostic protocol was discovered before Phase2D | high | Threshold Transfer, Limitations | frozen current-protocol diagnostic threshold-transfer result | fresh frozen validation with no post-hoc threshold changes |
| no external dataset yet | high | Abstract, Limitations, Conclusion | external validation remains future work | independent fingerprint dataset or externally managed evaluation |

## Citation TODO

- citation placeholder file: citation_placeholders/citation_todo.md
- number of citation topics: 11

## Manuscript Polish Status

- polished manuscript: manuscript/kost_ctm_manuscript_polished.md
- section notes: reports/section_polish_notes.md
- terminology preferred terms: 7
- input audit pass: True
- final consistency pass: True

## Next Human Editing Tasks

| task |
| --- |
| Manually add real citations. |
| Verify venue formatting and page limits. |
| Decide whether the target is workshop, conference, or journal. |
| Add final figures based on the figure plan. |
| Verify every metric table against FinalCandidate-v1. |
| Include a code availability statement. |
| Include the fresh validation limitation. |
| Include no deployment-readiness claim. |
| Include an ethics and security note. |
| Keep final-reference data out of any new tuning or threshold choice. |

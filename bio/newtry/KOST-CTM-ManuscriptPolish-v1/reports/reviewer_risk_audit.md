# Reviewer Risk Audit

| risk | level | where addressed | recommended wording | extra evidence |
| --- | --- | --- | --- | --- |
| final reference already observed | high | Abstract, Evaluation Protocol, Limitations | current-protocol frozen diagnostic success only | fresh held-out or external validation with the frozen harness |
| no fresh held-out validation | high | Abstract, Threshold Transfer, Limitations, Conclusion | fresh held-out validation required | pre-registered split or external dataset before viewing results |
| strict reject depends on key/tag validation | high | Method, Security and Leakage Analysis | unknown-key success under strict key/tag rejection | implementation-level key/tag validation tests and failure-mode checks |
| with-key invertibility risk | high | Security and Leakage Analysis, Limitations | with-key access can recover canonical alignment | explicit stolen-key threat model and inversion-risk experiments |
| no formal cryptographic proof | medium | Security and Leakage Analysis, Limitations | diagnostic security evidence rather than cryptographic guarantee | formal threat model, leakage bounds, or cryptographic analysis |
| subgroup sample size small | medium | Evaluation Protocol, Limitations | subgroup warnings are diagnostic and sample-size limited | larger subgroup-balanced evaluation |
| zNorm/T11 diagnostic protocol was discovered before Phase2D | high | Threshold Transfer, Limitations | frozen current-protocol diagnostic threshold-transfer result | fresh frozen validation with no post-hoc threshold changes |
| no external dataset yet | high | Abstract, Limitations, Conclusion | external validation remains future work | independent fingerprint dataset or externally managed evaluation |

Recommended stance: present the work as a claim-safe current-protocol manuscript and keep fresh validation as the primary next step.

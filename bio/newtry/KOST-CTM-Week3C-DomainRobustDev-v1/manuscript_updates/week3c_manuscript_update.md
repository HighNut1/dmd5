# Week3C Manuscript Update

Week3C is development on the already observed FVC2002_DB1_A diagnostic set. It must not be described as a fresh validation result.

Required wording:

- FVC2002_DB1_A remains an observed diagnostic failure set.
- Week3C candidates change only score aggregation, normalization, or thresholding behavior; the KOST-KG storage wrapper and H2 Hadamard q8 template base are unchanged.
- Candidate selection used DB1 calibration/validation development metrics only.
- DB1 final is reported only as diagnostic-observed evaluation, not as a fresh success claim.
- FVC2002_DB2_A remains untouched and requires a future manual gate plus one-shot frozen confirm.

Current Week3C selection:

- dev selected candidate: `C4_active_overlap_dynamic_zNorm_T11`
- candidate ready to freeze for DB2: `false`
- DB2 evaluated: `false`

CCF-B implication:

Without a passing DB2 confirm or another untouched confirm dataset, the paper should remain framed as current-protocol diagnostic success plus failure-aware/domain-robust development. It cannot claim cross-dataset validation success.

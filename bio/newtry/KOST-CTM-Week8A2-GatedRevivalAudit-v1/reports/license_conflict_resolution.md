# License Conflict Resolution

- README / paper / model card / LICENSE conflicts are interpreted by the strictest applicable restriction.
- Repo code license does not automatically approve weights, data, or generated samples.
- Unknown or no-license defaults to rejected_by_default.
- Non-commercial/research-only requires separate explicit approval and does not enter the permissive gate.
- LGPL defaults to external library/tool use only; no vendoring or source modification unless separately approved.

| asset | expected_license | resolution | use_now |
| --- | --- | --- | --- |
| IMPOSE | unknown/to_verify | blocked_until_source_license_files_captured | False |
| Clarkson Fingerprint Generator | research-only/to_verify | separate_approval_required | False |
| SynFing / fingerprint-generator | MIT/BSD-family candidate, unverified | manual_approval_possible_after_four_part_manifest | False |
| FPGAN-Control | unknown/to_verify | blocked_until_source_license_files_captured | False |
| Synthetic Latent Fingerprint Generator | research-only/to_verify | separate_approval_required | False |
| FpEnhancer / ULPrint | unknown/to_verify | blocked_until_source_license_files_captured | False |
| Fixed-length fingerprint extractors / DeepPrint-compatible repo | Apache-2.0/MIT/BSD candidate, unverified | manual_approval_possible_after_four_part_manifest | False |
| FLARE dense descriptor | unknown/to_verify | blocked_until_source_license_files_captured | False |
| FDD dense descriptor | unknown/to_verify | blocked_until_source_license_files_captured | False |

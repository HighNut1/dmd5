# External Asset Gate v2

- default_network_download: false
- manual_approval_required: true
- allowed_license_families_after_approval: Apache-2.0, MIT, BSD-2-Clause, BSD-3-Clause, LGPL-2.1, LGPL-3.0
- LGPL: external library/tool use only unless separately approved
- code license does not automatically approve weights/data/generated samples
- weights/data/generated samples require separate approval
- no-license/license-unknown: rejected_by_default
- BY-NC/research-only: explicit separate approval required
- every asset must record source_url, commit_or_version, sha256, license, notice, asset_type, approval record
- DB2 access: forbidden
- release redistribution: forbidden unless explicitly permitted
- runtime auto-download: fail_closed
- external API upload: forbidden

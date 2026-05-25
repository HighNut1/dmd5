# Security Implication Audit

- Storage multiplier estimate: `16`
- KG wrapper applicable per token: `true`
- Leakage risk: higher_surface_area_than_single_global_template; requires per-token key gating, permutation, and leakage audit
- Revocation implication: requires per-token versioned salts/keys and cross-version region unlinkability audit

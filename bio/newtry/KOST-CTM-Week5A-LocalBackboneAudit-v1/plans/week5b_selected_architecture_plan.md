# Week5B Selected Architecture Plan

Selected direction: `Backbone-DG-KOST`

Why:

- Week4A/Week4B ruled out lightweight score/dim/block-token rescue.
- DB1 failure is clean and cannot be hidden.
- DB2 remains untouched and must stay a future confirm set.

Next implementation summary:

Week5B should pre-register a domain-robust upstream training/smoke protocol: use current-protocol data plus DB1 diagnostic data only, keep DB2 untouched, export continuous vectors, then verify whether KOST-KG can wrap the new representation.

Guardrails:

- No DB2 access.
- No deploy-ready claim.
- No old-result modification.
- Any training must be separately pre-registered before execution.

from __future__ import annotations


def build() -> str:
    return """## 5. Evaluation Protocol

All numbers in this draft are copied from the frozen FinalCandidate-v1 and ClaimAudit-v1 packages. No new experiment, candidate, score variant, or threshold protocol is introduced here.

The evaluation separates:

- Reference optimal-threshold EER.
- Allpairs EER guardrail.
- Frozen-threshold FAR, FRR, balanced error, and FAR/FRR gap.
- Unknown-key strict reject diagnostics.
- Stolen-key EER.
- Revocation and linkability diagnostics.
- No-key leakage and nearest-neighbor identification.
- Bootstrap and subgroup stability.

The final-reference protocol has already been observed during method development. Therefore the result is a current-protocol frozen diagnostic success and must not be presented as validation on fresh held-out data.
"""

from __future__ import annotations


def build() -> str:
    return """## 2. Background and Problem Setting

The project starts from a 1024-dimensional prebinary fingerprint representation. Earlier Final-D4 / CTM baselines used selected dimensions and protected-template evaluation protocols, including unknown-key, stolen-key, revocation, leakage, and allpairs checks. A G2 score oracle later combined selected-dimension soft and ternary scores:

```text
score = 0.05 * g2_soft_b10_sel + 0.95 * g2_ternary_t02_sel
```

This oracle achieved sub-7 reference EER but was score-level only. The goal of KOST-KG is to package comparable score geometry into a cancelable protected matcher with explicit evaluation on:

- Reference EER and allpairs EER.
- Unknown-key behavior.
- Stolen-key behavior.
- Revocation and unlinkability diagnostics.
- No-key leakage and nearest-neighbor identification.
- Frozen threshold transfer from development data to the final-reference protocol.

The final-reference set is used only for reporting the frozen protocol result in this manuscript draft. It is not used for new candidate or threshold selection.
"""

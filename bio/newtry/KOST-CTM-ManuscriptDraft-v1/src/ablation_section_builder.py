from __future__ import annotations


def build() -> str:
    return """## 3. Failure-driven Development

The final method emerged from a sequence of controlled failures:

- H1-start threshold-aware distillation was stopped because improvements were tiny, paired-delta evidence failed, and score-distribution gains were not meaningful.
- QCTF-SystemB reproduced the G2 score oracle but protected quantization lost the score geometry; the best protected variant stayed around EER 0.076.
- KSP-CTM with CountSketch partially preserved scores but even float sketching damaged tail ranking enough to miss sub-7.
- KOST v1 used orthogonal transforms to preserve inner products and reached sub-7, but unknown-key, leakage, and threshold transfer failed.
- Phase2B added key-gated storage alignment, preserving correct-key scores and repairing unknown-key strict rejection and no-key leakage.
- Phase2C/2D froze the H2/z-norm/T11 protocol and confirmed threshold transfer diagnostically under the current protocol.
"""

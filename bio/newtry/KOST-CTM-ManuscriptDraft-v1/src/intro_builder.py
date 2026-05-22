from __future__ import annotations

from . import FINAL_PAPER, read_text


def build_abstract() -> str:
    source = read_text(FINAL_PAPER / "abstract_draft.md").replace("# Abstract Draft", "").strip()
    caveat = (
        "This is a current-protocol frozen diagnostic success, not a formal deploy-ready claim; "
        "fresh held-out or externally frozen validation is required before deployment-oriented claims."
    )
    return f"## Abstract\n\n{source}\n\n{caveat}"


def build_intro() -> str:
    return """## 1. Introduction

Cancelable fingerprint authentication aims to preserve the utility of biometric matching while reducing the risk of exposing reusable biometric templates. Conventional accuracy-centered evaluation is insufficient: a system can improve equal-error rate (EER) while failing unknown-key behavior, revocation, leakage, or threshold transfer. This work therefore treats protected matching as a joint performance, security-diagnostic, and calibration problem.

We develop KOST-KG, a keyed orthogonal score-preserving template that retains the score geometry of a strong G2 score oracle while adding key-gated storage alignment, revocation support, leakage diagnostics, and a frozen threshold-transfer protocol. The final frozen candidate is KOST-KG-H2-zNorm-T11. Under the current protocol it achieves reference EER 0.0642036125, allpairs 0.0901580460, and a frozen-threshold balanced error of 0.0720032841.

The contributions are:

1. A score-preserving orthogonal template construction for the G2 soft/ternary sufficient statistics.
2. A key-gated storage wrapper that preserves correct-key scores while repairing unknown-key strict rejection and no-key nearest-neighbor leakage.
3. A frozen z-norm T11 impostor-tail threshold protocol that transfers under the current final-reference protocol.
4. A claim-hygiene package that explicitly separates current-protocol diagnostic success from formal deployment readiness.
"""

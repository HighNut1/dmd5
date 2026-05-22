from __future__ import annotations


def build() -> str:
    return """## 8. Threshold Transfer

Threshold transfer was the final blocker after key-gated storage repaired unknown-key and leakage behavior.

The raw development EER threshold failed badly, producing final FAR 0.000328 and FRR 0.961905. The Phase2C primary raw T4 impostor-tail protocol improved balance but failed the FAR cap: FAR 0.096880, FRR 0.052381, balanced error 0.074631.

The diagnostic z-norm T11 protocol passed and was frozen for Phase2D. In the frozen confirm run, T11 produced final FAR 0.0725779967, FRR 0.0714285714, balanced error 0.0720032841, and FAR/FRR gap 0.001149.

Because this protocol was frozen after an observed diagnostic success, the result is a current-protocol diagnostic transfer result. A formal threshold claim requires fresh held-out or externally frozen validation before viewing results.
"""

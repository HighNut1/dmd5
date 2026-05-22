from __future__ import annotations


def build() -> str:
    return """## 7. Security and Leakage Analysis

The final candidate passes the project diagnostic security checks:

- unknown-key pass: true
- stolen-key sub7: true
- revocation pass: true
- leakage improved: true
- no-key NN top1: 0.033333

These claims require careful caveats. The unknown-key result is evaluated under strict key/tag validation; it depends on rejecting templates when validation fails. It should not be read as a proof that arbitrary numeric wrong-key scores are always safe without key/tag validation.

No-key leakage is substantially improved, but this does not mean zero leakage. With-key invertibility risk remains: a stolen correct key can recover canonical alignment. Revocation is a diagnostic metric and not a formal security proof.
"""

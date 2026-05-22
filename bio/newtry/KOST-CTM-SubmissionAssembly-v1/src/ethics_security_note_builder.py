from __future__ import annotations

from . import PACKAGE_DIR, write_text


def run() -> str:
    text = """# Ethics and Security Note Draft

This work is framed as biometric template protection research. It studies a key-gated orthogonal score-preserving template under a frozen current protocol and reports diagnostic evidence for accuracy, threshold transfer, unknown-key behavior, revocation, and leakage reduction.

The method should not be presented as deploy-ready. Fresh held-out or external validation is required before any deployment-oriented claim. The unknown-key diagnostic assumes strict key/tag rejection: templates with invalid key/tag validation are rejected rather than matched as normal correct-key templates.

The package does not remove all risk. No-key leakage is improved but not zero, and with-key access can recover canonical alignment. Human review should ensure that the manuscript keeps these caveats visible in the abstract, security discussion, limitations, and any camera-ready version.
"""
    return write_text(PACKAGE_DIR / "ethics_security_note.md", text)

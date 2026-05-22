from __future__ import annotations

from . import PACKAGE_DIR, write_text


def run() -> str:
    text = """# Code Availability Statement Draft

The submission package is assembled from frozen project artifacts and does not introduce new experiments, candidates, threshold protocols, or model training. Reproduction materials can be described through the project scripts and frozen reports, subject to institutional policy and removal of sensitive paths or private data.

The authors do not commit to releasing sensitive biometric images, private checkpoints, or any data that cannot be shared safely. Any public release should include only approved code, configuration files, non-sensitive summaries, and instructions for running the frozen validation harness on authorized data.

Fresh held-out validation remains required before deployment-oriented claims. The current package supports manuscript preparation for a current-protocol frozen diagnostic result only, not deploy-ready use.
"""
    return write_text(PACKAGE_DIR / "code_availability_statement.md", text)

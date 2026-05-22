from __future__ import annotations

from . import NOTICE, PAPER_DIR, REPORTS_DIR, markdown_table, write_text


def run() -> dict[str, str]:
    rows = [
        {"stage": "H1 distill", "finding": "Improvement was tiny; paired_delta_pass=false; score_distribution_pass=false.", "decision": "Stop Phase1B."},
        {"stage": "QCTF-SystemB", "finding": "G2 oracle was sub-7, but protected quantization lost score geometry; best protected was around 0.076.", "decision": "Stop V1-V5 small fixes."},
        {"stage": "KSP-CTM", "finding": "CountSketch float already lost oracle tail ranking; best protected around 0.071756.", "decision": "Stop CountSketch direction."},
        {"stage": "KOST v1", "finding": "Orthogonal transform preserved score geometry and reached sub-7, but unknown-key, leakage, and threshold transfer failed.", "decision": "Add key-gated storage."},
        {"stage": "Phase2B", "finding": "Key-gated storage fixed unknown-key and no-key leakage while preserving H2 scores.", "decision": "Threshold remained blocker."},
        {"stage": "Phase2C/2D", "finding": "z_norm T11 transferred threshold and was frozen/confirmed under the current protocol.", "decision": "Package final candidate; require fresh validation."},
    ]
    table = markdown_table(rows)
    report = f"""# Failure History

{NOTICE}

{table}

The trajectory matters: the final candidate is not the result of continuing to tune the final set. It is a frozen packaging of the already confirmed H2 key-gated z-norm T11 protocol, and it still requires fresh held-out validation for any formal deploy claim.
"""
    write_text(REPORTS_DIR / "failure_history.md", report)
    write_text(PAPER_DIR / "table_failure_history.md", "# Failure History Table\n\n" + table)
    return {"report": str(REPORTS_DIR / "failure_history.md"), "table": str(PAPER_DIR / "table_failure_history.md")}

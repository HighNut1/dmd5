from __future__ import annotations

from pathlib import Path

from . import DRAFT_TABLES, TABLES_DIR, read_text, write_text


CAPTIONS = {
    "table_main_performance.md": (
        "Table 1. Main current-protocol performance for the frozen KOST-KG-H2-zNorm-T11 candidate. "
        "The table reports copied final-candidate metrics only; no deployment-readiness claim is made, "
        "and fresh held-out validation remains required."
    ),
    "table_security.md": (
        "Table 2. Diagnostic security and leakage checks under the current protocol. Unknown-key success "
        "depends on strict key/tag rejection; leakage improvement is not zero leakage, and fresh validation "
        "remains required."
    ),
    "table_threshold.md": (
        "Table 3. Frozen diagnostic threshold-transfer history. zNorm/T11 is reported as a current-protocol "
        "frozen diagnostic pass, not as external validation; fresh held-out validation remains required."
    ),
    "table_ablation_history.md": (
        "Table 4. Failure-driven ablation history. The table motivates the final orthogonal score-preserving "
        "and key-gated design under the current protocol; no deployment-readiness claim is made."
    ),
    "table_claim_matrix.md": (
        "Table 5. Claim-audit matrix used to keep manuscript language within the supported evidence. "
        "Rows marked false identify claims that require future evidence or should be avoided."
    ),
}


def _with_caption(src: Path, caption: str) -> str:
    body = read_text(src).strip()
    return f"**Caption.** {caption}\n\n{body}\n"


def run() -> list[str]:
    outputs: list[str] = []
    for filename, caption in CAPTIONS.items():
        src = DRAFT_TABLES / filename
        if not src.exists():
            continue
        dest_name = filename.replace(".md", "_with_caption.md")
        outputs.append(write_text(TABLES_DIR / dest_name, _with_caption(src, caption)))
    return outputs

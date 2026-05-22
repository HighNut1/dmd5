from __future__ import annotations

from . import FIGPREP_CITATION_MAP, PACKAGE_DIR, read_text, write_text


SECTION_TODOS = [
    ("Introduction", "Cancelable biometrics; biometric template protection; template leakage risk."),
    ("Background and Problem Setting", "Fingerprint benchmarks/FVC; EER, FAR, FRR evaluation; biometric threat models."),
    ("Failure-driven Development", "Prior random projection, BioHashing, protected quantization, and sketching/template-protection work."),
    ("Method", "Orthogonal transforms, score-preserving embeddings, cohort normalization / z-norm."),
    ("Evaluation Protocol", "Biometric verification metrics and threshold-transfer practice."),
    ("Security and Leakage Analysis", "Unlinkability metrics, template inversion/leakage risk, unknown-key/stolen-key threat models."),
    ("Limitations", "Deployment and validation caveats in biometric security evaluation."),
]


def run() -> str:
    mapping = read_text(FIGPREP_CITATION_MAP / "citation_mapping.md")
    lines = [
        "# Citation TODO Embedded",
        "",
        "No real citation is fabricated here. Replace each TODO with manually verified references before submission.",
        "",
    ]
    for section, todo in SECTION_TODOS:
        lines.append(f"- **{section}**: [CITATION TODO] {todo}")
    lines.extend(["", "## Source Citation Mapping", "", mapping])
    return write_text(PACKAGE_DIR / "citation_todo_embedded.md", "\n".join(lines))

from __future__ import annotations

from . import CITATION_DIR, write_text


TOPICS = [
    "Cancelable biometrics",
    "Biometric template protection",
    "Fuzzy vault and fuzzy commitment",
    "BioHashing",
    "Random projection templates",
    "Orthogonal transform security",
    "Cohort normalization and z-norm",
    "Fingerprint datasets and FVC-style benchmarks",
    "EER, FAR, and FRR biometric evaluation",
    "Unlinkability metrics",
    "Template inversion and leakage risk",
]


def run() -> dict[str, object]:
    lines = [
        "# Citation TODO",
        "",
        "Replace each placeholder with real, manually verified references before submission. Do not fabricate citations.",
        "",
    ]
    for index, topic in enumerate(TOPICS, start=1):
        lines.append(f"{index}. {topic}")
    path = write_text(CITATION_DIR / "citation_todo.md", "\n".join(lines))
    return {"path": path, "topics": TOPICS, "count": len(TOPICS)}

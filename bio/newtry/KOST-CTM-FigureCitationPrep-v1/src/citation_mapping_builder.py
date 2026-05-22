from __future__ import annotations

from . import CITATION_DIR, markdown_table, write_text


TOPICS = [
    {
        "topic": "cancelable biometrics",
        "why needed": "Frames the overall problem of revocable biometric templates.",
        "section": "Introduction / Related Work",
        "keywords": "cancelable biometrics revocable biometric template fingerprint authentication",
        "role": "Problem framing and prior-art positioning.",
    },
    {
        "topic": "biometric template protection",
        "why needed": "Supports the template-protection motivation and threat surface.",
        "section": "Introduction / Background",
        "keywords": "biometric template protection survey fingerprint template security",
        "role": "General template-protection background.",
    },
    {
        "topic": "fuzzy commitment",
        "why needed": "Classic helper-data construction relevant to protected biometric systems.",
        "section": "Related Work",
        "keywords": "fuzzy commitment biometric template protection",
        "role": "Contrast with cryptographic helper-data approaches.",
    },
    {
        "topic": "fuzzy vault",
        "why needed": "Classic biometric cryptosystem often compared with fingerprint protection.",
        "section": "Related Work",
        "keywords": "fuzzy vault fingerprint biometric cryptosystem",
        "role": "Contrast with vault-style protection.",
    },
    {
        "topic": "BioHashing",
        "why needed": "Keyed projection family directly related to cancelable biometrics.",
        "section": "Related Work / Method Motivation",
        "keywords": "BioHashing cancelable biometrics random projection fingerprint",
        "role": "Position KOST against keyed projection baselines.",
    },
    {
        "topic": "random projection / orthogonal transforms in template protection",
        "why needed": "Supports the score-preserving transform discussion.",
        "section": "Related Work / Method",
        "keywords": "orthogonal transform biometric template protection random projection score preserving",
        "role": "Prior art for transforms and score preservation.",
    },
    {
        "topic": "fingerprint recognition benchmark / FVC",
        "why needed": "Supports dataset and protocol description.",
        "section": "Evaluation Protocol",
        "keywords": "FVC fingerprint verification benchmark FVC2004 protocol",
        "role": "Dataset/protocol provenance.",
    },
    {
        "topic": "EER FAR FRR biometric evaluation",
        "why needed": "Defines core evaluation metrics.",
        "section": "Evaluation Protocol / Results",
        "keywords": "biometric verification EER FAR FRR evaluation metrics",
        "role": "Metric definitions and reporting convention.",
    },
    {
        "topic": "cohort normalization / z-norm",
        "why needed": "Supports zNorm threshold-transfer design.",
        "section": "Method / Threshold Transfer",
        "keywords": "z-norm cohort normalization speaker verification biometric score normalization",
        "role": "Score normalization background.",
    },
    {
        "topic": "unlinkability metrics",
        "why needed": "Supports revocation and cross-version diagnostic framing.",
        "section": "Security and Leakage Analysis",
        "keywords": "biometric template unlinkability metric revocation evaluation",
        "role": "Security diagnostic metric background.",
    },
    {
        "topic": "template inversion / leakage risk",
        "why needed": "Supports leakage and with-key invertibility caveats.",
        "section": "Security and Leakage Analysis / Limitations",
        "keywords": "biometric template inversion leakage attack fingerprint template reconstruction",
        "role": "Threat and limitation context.",
    },
    {
        "topic": "biometric security threat models",
        "why needed": "Clarifies no-key, unknown-key, stolen-key, and revocation threat models.",
        "section": "Background / Security and Leakage Analysis",
        "keywords": "biometric security threat model stolen key unknown key template protection",
        "role": "Threat-model vocabulary and comparison framing.",
    },
]


def run() -> dict[str, object]:
    rows = []
    for topic in TOPICS:
        rows.append({**topic, "warning not to overclaim": "Use only to support context; do not convert diagnostic evidence into deployment or formal-security claims."})
    mapping = "# Citation Mapping\n\nNo real citation is fabricated here. Each row is a human search task.\n\n" + markdown_table(rows)
    mapping_path = write_text(CITATION_DIR / "citation_mapping.md", mapping)

    lines = ["# Citation Queries For Human", "", "Use these queries in Google Scholar, DBLP, IEEE Xplore, ACM DL, or venue bibliographies. Verify every citation manually.", ""]
    for topic in TOPICS:
        lines.append(f"## {topic['topic']}")
        lines.append(f"- Suggested search keywords: {topic['keywords']}")
        lines.append(f"- Manuscript section: {topic['section']}")
        lines.append(f"- Citation role: {topic['role']}")
        lines.append("- Warning: do not overclaim beyond current-protocol diagnostic evidence.")
        lines.append("")
    query_path = write_text(CITATION_DIR / "citation_queries_for_human.md", "\n".join(lines))
    return {"mapping_file": mapping_path, "queries_file": query_path, "topics": TOPICS, "count": len(TOPICS)}

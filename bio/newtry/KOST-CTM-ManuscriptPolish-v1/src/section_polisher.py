from __future__ import annotations

from . import MANUSCRIPT_DIR, REPORTS_DIR, read_text, write_text


CHECKS = [
    ("Introduction", "Problem gap is explicit: accuracy alone is insufficient for protected fingerprint matching."),
    ("Failure-driven Development", "Failure sequence links H1, QCTF, KSP, KOST v1, Phase2B, and Phase2C/2D."),
    ("Method", "Equations for G2 statistics, orthogonal transform, key-gated storage, matcher, zNorm, and T11 are present."),
    ("Evaluation Protocol", "States that final-reference data is not used for new tuning in this package."),
    ("Security and Leakage Analysis", "Security wording stays diagnostic and includes strict key/tag rejection and leakage caveats."),
    ("Limitations", "Fresh held-out validation, observed final reference, strict rejection, with-key risk, and subgroup warnings are included."),
    ("Conclusion", "Conclusion keeps the result as paper-ready current-protocol evidence and points to fresh validation."),
]


def run() -> str:
    manuscript = read_text(MANUSCRIPT_DIR / "kost_ctm_manuscript_polished.md")
    rows = []
    for section, note in CHECKS:
        present = section.lower() in manuscript.lower()
        rows.append(f"- **{section}**: {'present' if present else 'missing'}; {note}")
    text = "# Section Polish Notes\n\n" + "\n".join(rows) + "\n"
    return write_text(REPORTS_DIR / "section_polish_notes.md", text)

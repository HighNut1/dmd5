from __future__ import annotations

from . import CHECKLIST_DIR, write_text


MUST = [
    "Add real references.",
    "Draw figures from the five figure specifications.",
    "Decide venue formatting and page limits.",
    "Verify table numbering and references after formatting.",
    "Add code availability statement.",
    "Add ethics/security note.",
    "Optionally add an external validation plan.",
]

SHOULD = [
    "Shorten abstract if venue page limits are tight.",
    "Polish introduction for target audience.",
    "Add related work around cancelable biometrics and template protection.",
    "Add appendix with reproduction scripts.",
    "Add a threat model box.",
]

DO_NOT = [
    "Do not claim deploy-ready.",
    "Do not tune final protocol.",
    "Do not add new results after manuscript freeze unless clearly separated.",
]


def run() -> dict[str, object]:
    lines = ["# Final Submission TODO", "", "## Must do before submission", ""]
    lines.extend(f"- [ ] {item}" for item in MUST)
    lines.extend(["", "## Should do", ""])
    lines.extend(f"- [ ] {item}" for item in SHOULD)
    lines.extend(["", "## Do not do", ""])
    lines.extend(f"- [ ] {item}" for item in DO_NOT)
    path = write_text(CHECKLIST_DIR / "final_submission_todo.md", "\n".join(lines))
    return {"file": path, "must": MUST, "should": SHOULD, "do_not": DO_NOT}

from __future__ import annotations

from . import CHECKLIST_DIR, write_text


TASKS = [
    "Manually add real citations.",
    "Verify venue formatting and page limits.",
    "Decide whether the target is workshop, conference, or journal.",
    "Add final figures based on the figure plan.",
    "Verify every metric table against FinalCandidate-v1.",
    "Include a code availability statement.",
    "Include the fresh validation limitation.",
    "Include no deployment-readiness claim.",
    "Include an ethics and security note.",
    "Keep final-reference data out of any new tuning or threshold choice.",
]


def run() -> dict[str, object]:
    lines = ["# Submission Checklist", "", "## Before Submission", ""]
    for task in TASKS:
        lines.append(f"- [ ] {task}")
    path = write_text(CHECKLIST_DIR / "submission_checklist.md", "\n".join(lines))
    return {"path": path, "tasks": TASKS, "count": len(TASKS)}

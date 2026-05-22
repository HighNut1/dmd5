from __future__ import annotations

from . import PACKAGE_DIR, POLISH_MANUSCRIPT, read_text, write_text
from .citation_todo_inserter import SECTION_TODOS
from .figure_placeholder_inserter import build_text as build_figure_text


def _insert_after_section(text: str, section_heading: str, insertion: str) -> str:
    marker = f"\n## {section_heading}\n"
    idx = text.find(marker)
    if idx == -1:
        return text + "\n\n" + insertion
    next_idx = text.find("\n## ", idx + len(marker))
    if next_idx == -1:
        return text.rstrip() + "\n\n" + insertion + "\n"
    return text[:next_idx].rstrip() + "\n\n" + insertion + "\n\n" + text[next_idx:].lstrip()


def run() -> str:
    manuscript = read_text(POLISH_MANUSCRIPT).strip()
    figure_text = build_figure_text()
    table_refs = """### Table References For Final Layout

- Table 1: Main performance.
- Table 2: Security diagnostics.
- Table 3: Threshold transfer.
- Table 4: Failure history / ablation.
- Table 5: Claim matrix.
"""
    citation_todos = ["### Citation TODO Markers", "", "No real citation is fabricated here. Replace these markers manually before submission.", ""]
    for section, todo in SECTION_TODOS:
        citation_todos.append(f"- {section}: [CITATION TODO] {todo}")
    assembled = _insert_after_section(manuscript, "6. Results", table_refs)
    assembled = _insert_after_section(assembled, "4. Method", figure_text)
    assembled = assembled.rstrip() + "\n\n" + "\n".join(citation_todos) + "\n"
    assembled += "\n## Submission Notes\n\n"
    assembled += "- Fresh held-out validation required before deployment-oriented claims.\n"
    assembled += "- Unknown-key diagnostics assume strict key/tag rejection.\n"
    assembled += "- Do not claim deploy-ready status.\n"
    return write_text(PACKAGE_DIR / "kost_ctm_submission_draft.md", assembled)

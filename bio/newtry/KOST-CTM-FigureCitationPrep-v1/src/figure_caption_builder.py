from __future__ import annotations

from . import FIGURES_DIR, write_text
from .figure_spec_builder import FIGURE_SPECS


def run() -> str:
    lines = ["# Final Figure Caption Drafts", ""]
    for idx, spec in enumerate(FIGURE_SPECS, start=1):
        lines.append(f"**Figure {idx}.** {spec['caption']} Caveat: {spec['caveat']}")
        lines.append("")
    return write_text(FIGURES_DIR / "figure_caption_drafts.md", "\n".join(lines))

from __future__ import annotations

from . import FIGURES, PACKAGE_DIR, write_text


def build_text() -> str:
    lines = ["# Figure Placeholders", ""]
    for figure_id, title, caption in FIGURES:
        lines.extend(
            [
                f"## [{figure_id}: {title}]",
                "",
                f"Caption draft: {caption}",
                "",
                "Claim caveat: current-protocol frozen diagnostic evidence only; fresh held-out validation remains required.",
                "",
            ]
        )
    return "\n".join(lines)


def run() -> str:
    return write_text(PACKAGE_DIR / "figure_placeholders.md", build_text())

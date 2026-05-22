from __future__ import annotations

from . import PACKAGE_DIR, POLISH_TABLES, TABLES, read_text, write_text


def run() -> str:
    lines = ["# Numbered Tables", ""]
    for table_id, title, filename in TABLES:
        body = read_text(POLISH_TABLES / filename).strip()
        lines.extend([f"## {table_id}. {title}", "", body, ""])
    return write_text(PACKAGE_DIR / "tables_numbered.md", "\n".join(lines))

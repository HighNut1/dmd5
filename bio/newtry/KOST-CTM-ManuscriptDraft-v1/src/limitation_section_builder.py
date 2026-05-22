from __future__ import annotations

from . import FINAL_PAPER, read_text


def build() -> str:
    limitations = read_text(FINAL_PAPER / "limitations.md").replace("# Limitations", "").strip()
    return f"""## 9. Limitations

{limitations}

Additional manuscript interpretation:

- The final-reference protocol has already been observed.
- No fresh held-out protocol is currently available.
- Formal deployment claims are not allowed from this package.
- Fresh external validation is required.
- Strict reject depends on key/tag validation.
- With-key invertibility risk remains.
- Subgroup stability contains small-sample warnings.
- The current result should be described as current-protocol frozen diagnostic success only.
"""

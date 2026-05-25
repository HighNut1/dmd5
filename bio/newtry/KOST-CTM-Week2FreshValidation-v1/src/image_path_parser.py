"""FVC image path parser."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from . import IMAGE_EXTS


FVC_RE = re.compile(r"^(?P<finger>[A-Za-z]*\d+)[_-](?P<impression>\d+)$")


def parse_image_path(path: Path) -> dict[str, Any]:
    stem = path.stem
    match = FVC_RE.match(stem)
    if match:
        return {
            "path": path,
            "finger_id": match.group("finger"),
            "impression_id": match.group("impression"),
            "parser_confidence": "high",
            "parse_ok": True,
            "parse_rule": "fvc_finger_impression_stem",
        }
    parts = path.parts
    for i, part in enumerate(parts):
        if re.match(r"^[A-Za-z]*\d+$", part) and i + 1 < len(parts):
            imp_match = re.match(r"^(\d+)", Path(parts[i + 1]).stem)
            if imp_match:
                return {
                    "path": path,
                    "finger_id": part,
                    "impression_id": imp_match.group(1),
                    "parser_confidence": "medium",
                    "parse_ok": True,
                    "parse_rule": "directory_finger_impression",
                }
    return {
        "path": path,
        "finger_id": "",
        "impression_id": "",
        "parser_confidence": "none",
        "parse_ok": False,
        "parse_rule": "unparsed",
    }


def is_image(path: Path) -> bool:
    return path.suffix.lower() in IMAGE_EXTS

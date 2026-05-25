"""Optional minutiae extractor wrapper with manual licensing gate."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from . import ROOT, write_json
from .db1_image_loader import image_inventory


def _parse_xyt(path: Path) -> list[dict[str, float | str]]:
    points: list[dict[str, float | str]] = []
    if not path.exists():
        return points
    for line in path.read_text(errors="ignore").splitlines():
        parts = line.split()
        if len(parts) < 3:
            continue
        try:
            x = float(parts[0])
            y = float(parts[1])
            theta = float(parts[2])
            quality = float(parts[3]) if len(parts) > 3 else math.nan
        except ValueError:
            continue
        points.append({"x": x, "y": y, "theta": theta, "quality": quality, "type": "unknown"})
    return points


def _run_mindtct(image_path: Path, out_base: Path, mindtct_path: str) -> tuple[bool, str]:
    cmd = [mindtct_path, str(image_path), str(out_base)]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)
    except Exception as exc:
        return False, str(exc)
    if proc.returncode != 0:
        return False, (proc.stderr or proc.stdout or f"returncode={proc.returncode}")[:500]
    return True, ""


def run(config: dict[str, Any], tool_audit: dict[str, Any], gate: dict[str, Any]) -> dict[str, Any]:
    max_images = config.get("_runtime", {}).get("max_images")
    images = image_inventory(config, max_images=max_images)
    output = ROOT / "local_features/minutiae_db1.jsonl"
    output.parent.mkdir(parents=True, exist_ok=True)

    extractor_used = "none"
    license_gate_passed = False
    failures: list[dict[str, str]] = []
    counts: list[int] = []
    records_written = 0

    allow_mindtct = bool(gate.get("allow_local_nbis_mindtct") and tool_audit.get("mindtct_available"))
    if allow_mindtct:
        extractor_used = "mindtct"
        license_gate_passed = True
        mindtct_path = tool_audit.get("mindtct_path") or shutil.which("mindtct")
        with tempfile.TemporaryDirectory(prefix="week6a_mindtct_") as tmp:
            tmpdir = Path(tmp)
            with output.open("w") as f:
                for item in images:
                    out_base = tmpdir / Path(item["rel_path"]).stem
                    ok, err = _run_mindtct(item["path"], out_base, str(mindtct_path))
                    points = _parse_xyt(out_base.with_suffix(".xyt")) if ok else []
                    if not ok:
                        failures.append({"image": item["rel_path"], "error": err})
                    counts.append(len(points))
                    f.write(json.dumps({"image_path": item["rel_path"], "extractor": extractor_used, "minutiae": points}) + "\n")
                    records_written += 1
    else:
        extractor_used = "gated_off_or_unavailable"
        with output.open("w") as f:
            for item in images:
                f.write(json.dumps({"image_path": item["rel_path"], "extractor": extractor_used, "minutiae": []}) + "\n")
                counts.append(0)
                records_written += 1

    mean_count = float(sum(counts) / max(len(counts), 1))
    payload = {
        "extractor_used": extractor_used,
        "images_processed": records_written,
        "failures": failures[:100],
        "failure_count": len(failures),
        "mean_minutiae_count": mean_count,
        "minutiae_count_min": min(counts) if counts else 0,
        "minutiae_count_max": max(counts) if counts else 0,
        "quality_distribution": "not_available" if extractor_used != "mindtct" else "parsed_from_xyt_when_present",
        "license_gate_passed": license_gate_passed,
        "bozorth3_used": False,
        "sourceafis_used": False,
        "fallback_to_keypoints": extractor_used != "mindtct",
    }
    write_json(ROOT / "results/minutiae_extractor_report.json", payload)
    return payload


"""Audit checkpoint availability without loading checkpoints."""

from __future__ import annotations

from typing import Any

from . import BIO_ROOT, ROOT, rel, write_csv, write_json


def run() -> dict[str, Any]:
    rows = []
    for p in BIO_ROOT.rglob("*"):
        if not p.is_file() or p.suffix.lower() not in {".pth", ".pt", ".ckpt"}:
            continue
        s = rel(p)
        low = s.lower()
        if not any(k in low for k in ["rab", "auxiliary", "local", "bqct", "ctm", "stageb", "rawbinary", "h1", "g2", "resnet"]):
            continue
        branch = s.split("/")[0]
        rows.append(
            {
                "checkpoint_path": s,
                "branch": branch,
                "model_type": "rab" if "rab" in low else "auxiliary" if "auxiliary" in low else "backbone",
                "modified_time": int(p.stat().st_mtime),
                "size": int(p.stat().st_size),
                "associated_report": "",
                "likely_best": "best" in p.name.lower(),
                "can_load_smoke": "not_attempted_read_only_audit",
                "notes": "checkpoint not modified or loaded",
            }
        )
    rows.sort(key=lambda r: (-int(r["size"]), r["checkpoint_path"]))
    fieldnames = ["checkpoint_path", "branch", "model_type", "modified_time", "size", "associated_report", "likely_best", "can_load_smoke", "notes"]
    write_csv(ROOT / "results/checkpoint_availability_audit.csv", rows, fieldnames)
    payload = {"checkpoint_count": len(rows), "promising_checkpoints": rows[:20], "DB2_accessed": False}
    write_json(ROOT / "results/checkpoint_availability_audit.json", payload)
    return payload

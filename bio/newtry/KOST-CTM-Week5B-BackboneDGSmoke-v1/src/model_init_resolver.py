"""Resolve initialization source for the smoke adapter."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from . import BIO_ROOT, ROOT, sha256_file, write_json


def _find_first(patterns: list[str]) -> Path | None:
    for pat in patterns:
        matches = sorted(BIO_ROOT.glob(pat))
        for p in matches:
            if p.is_file():
                return p
    return None


def run(config: dict[str, Any]) -> dict[str, Any]:
    aux = _find_first(["Auxiliary-Enhanced-Global-Representation/v1/checkpoints/*.pth"])
    h1 = _find_first(["**/*H1*checkpoint*.pth", "**/*h1*checkpoint*.pth"])
    g2 = _find_first(["**/*G2*.pth", "**/*g2*.pth"])
    selected = aux or h1 or g2
    if selected is not None:
        selected_init = "auxiliary_global_checkpoint" if "Auxiliary-Enhanced" in str(selected) else "checkpoint_candidate"
        path = selected
        load_success = "not_loaded_in_feature_level_smoke"
    else:
        selected_init = "feature_level_identity_replay"
        path = None
        load_success = False
    payload = {
        "selected_init": selected_init,
        "checkpoint_path": str(path.relative_to(BIO_ROOT)) if path else None,
        "checkpoint_hash": sha256_file(path) if path else None,
        "architecture": "Week5B feature-level KOST-compatible 1024-d adapter",
        "load_success": load_success,
        "missing_keys": [],
        "unexpected_keys": [],
        "reason": "Smoke uses a local 1024-d adapter over exported prebinary features; no old checkpoint is modified.",
        "DB2_accessed": False,
    }
    write_json(ROOT / "results/model_init_resolver_report.json", payload)
    return payload

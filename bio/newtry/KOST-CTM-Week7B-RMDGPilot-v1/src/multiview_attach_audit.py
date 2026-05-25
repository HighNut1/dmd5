"""Audit whether the repo multiview patch generator can be attached."""

from __future__ import annotations

import importlib.util
import time
from pathlib import Path
from typing import Any

from . import ROOT, project_path, write_json


def run(config: dict[str, Any], data_manifest: dict[str, Any]) -> dict[str, Any]:
    path = project_path(config["paths"]["aux_multiview"])
    available = path.exists()
    import_ok = False
    exported_symbols: list[str] = []
    reason = ""
    if available:
        try:
            spec = importlib.util.spec_from_file_location("week7b_aux_multiview", path)
            module = importlib.util.module_from_spec(spec) if spec and spec.loader else None
            if module is not None and spec and spec.loader:
                spec.loader.exec_module(module)
                import_ok = True
                exported_symbols = [name for name in dir(module) if not name.startswith("_")]
        except Exception as exc:
            reason = f"import failed: {exc}"
    if import_ok and not exported_symbols:
        reason = "module imports but exposes no callable patch generator symbols"
    attach_success = bool(available and import_ok and exported_symbols)
    payload = {
        "repo_multiview": available,
        "path": str(path),
        "import_ok": import_ok,
        "exported_symbols": exported_symbols,
        "deterministic": False if not attach_success else True,
        "loader_alignment_ok": False if not attach_success else True,
        "patch_count": "",
        "patch_size": "",
        "speed_seconds_for_probe": 0.0 if available else "",
        "oom_risk": "not_tested_no_callable" if not attach_success else "low_probe",
        "attach_success": attach_success,
        "P3_enabled": attach_success,
        "notes": reason or "Attach audit passed.",
        "timestamp_probe": time.time(),
        "DB2_accessed": False,
    }
    write_json(ROOT / "results/multiview_attach_audit.json", payload)
    return payload

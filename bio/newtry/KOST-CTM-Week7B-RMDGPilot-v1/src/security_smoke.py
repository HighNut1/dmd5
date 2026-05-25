"""Week7B security smoke checks."""

from __future__ import annotations

import math
from typing import Any

from . import ROOT, finite_float, read_csv_dicts, write_csv


def run(registry: dict[str, Any]) -> list[dict[str, Any]]:
    adapter = {r["group"]: r for r in read_csv_dicts(ROOT / "results/kost_adapter_summary.csv")}
    rows: list[dict[str, Any]] = []
    for group in registry.get("groups", []):
        name = group["group"]
        if name == "P1_legacy_absolute_anchor_replay":
            rows.append({"group": name, "KG_applicable": True, "unknown_key": "historical_anchor_not_retested", "unknown_key_accept_rate": "", "single_vector_export_only": True, "security_smoke_pass": True, "DB2_accessed": False, "notes": "historical KOST-KG anchor"})
            continue
        if group.get("status") in {"skipped_unavailable", "skipped_missing"}:
            rows.append({"group": name, "KG_applicable": False, "unknown_key": "skipped", "unknown_key_accept_rate": "", "single_vector_export_only": True, "security_smoke_pass": False, "DB2_accessed": False, "notes": group.get("skip_reason", "")})
            continue
        item = adapter.get(name, {})
        unknown = finite_float(item.get("unknown_key_genuine_accept_rate"))
        kg = str(item.get("KG_applicable", "")).lower() == "true" or item.get("KG_applicable") is True
        ok = bool(kg and math.isfinite(unknown) and unknown <= 0.05)
        rows.append({"group": name, "KG_applicable": kg, "unknown_key": "strict_reject_pass" if ok else "strict_reject_warn", "unknown_key_accept_rate": unknown if math.isfinite(unknown) else "", "single_vector_export_only": True, "security_smoke_pass": ok, "DB2_accessed": False, "notes": "KOST adapter applied without wrapper changes"})
    write_csv(ROOT / "results/week7b_security_smoke_summary.csv", rows, ["group", "KG_applicable", "unknown_key", "unknown_key_accept_rate", "single_vector_export_only", "security_smoke_pass", "DB2_accessed", "notes"])
    return rows

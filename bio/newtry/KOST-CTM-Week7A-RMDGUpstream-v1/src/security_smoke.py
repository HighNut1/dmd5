"""Light security smoke checks for Week7A KOST adapter outputs."""

from __future__ import annotations

import math
from typing import Any

from . import ROOT, finite_float, read_csv_dicts, write_csv


def run(registry: dict[str, Any]) -> list[dict[str, Any]]:
    adapter = {r["group"]: r for r in read_csv_dicts(ROOT / "results/kost_adapter_summary.csv")}
    rows: list[dict[str, Any]] = []
    for group in registry.get("groups", []):
        name = group["group"]
        if group.get("status") == "skipped_unavailable":
            rows.append(
                {
                    "group": name,
                    "KG_applicable": False,
                    "unknown_key": "skipped",
                    "unknown_key_accept_rate": "",
                    "no_key_proxy": "not_run",
                    "local_token_deploy_export_disabled": True,
                    "security_smoke_pass": False,
                    "DB2_accessed": False,
                    "notes": group.get("skip_reason", ""),
                }
            )
            continue
        item = adapter.get(name, {})
        unknown = finite_float(item.get("unknown_key_genuine_accept_rate"))
        kg = str(item.get("KG_applicable", "")).lower() == "true" or item.get("KG_applicable") is True
        unknown_pass = bool(math.isfinite(unknown) and unknown <= 0.05)
        rows.append(
            {
                "group": name,
                "KG_applicable": kg,
                "unknown_key": "strict_reject_pass" if unknown_pass else "strict_reject_warn",
                "unknown_key_accept_rate": unknown if math.isfinite(unknown) else "",
                "no_key_proxy": "not_feasible_in_smoke",
                "local_token_deploy_export_disabled": True,
                "security_smoke_pass": bool(kg and unknown_pass),
                "DB2_accessed": False,
                "notes": "single 1024-d vector export only; local tokens remain diagnostic-disabled",
            }
        )
    write_csv(
        ROOT / "results/week7a_security_smoke_summary.csv",
        rows,
        [
            "group",
            "KG_applicable",
            "unknown_key",
            "unknown_key_accept_rate",
            "no_key_proxy",
            "local_token_deploy_export_disabled",
            "security_smoke_pass",
            "DB2_accessed",
            "notes",
        ],
    )
    return rows

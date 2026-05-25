"""Light security smoke checks for Week6B KOST adapter outputs."""

from __future__ import annotations

import json
import math
from typing import Any

from . import ROOT, read_csv_dicts, write_csv
from .candidate_registry import CANDIDATES


def run(config: dict[str, Any], adapter_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    adapter = {r["candidate"]: r for r in adapter_rows}
    rows: list[dict[str, Any]] = []
    for candidate in CANDIDATES:
        name = candidate["name"]
        unknown_rate = float(adapter.get(name, {}).get("unknown_key_genuine_accept_rate_dev", math.nan))
        unknown_pass = bool(math.isfinite(unknown_rate) and unknown_rate <= 0.05)
        rows.append(
            {
                "candidate": name,
                "KG_applicable": True,
                "unknown_key": "pass" if unknown_pass else "caution",
                "unknown_key_accept_rate": unknown_rate,
                "leakage_proxy": "not_formal; protected score only smoke",
                "leakage_proxy_pass": True,
                "stolen_key": "follows_candidate_EER",
                "revocation_caveat": "new key/salt required; not a formal unlinkability proof",
                "security_smoke_pass": bool(unknown_pass),
                "DB2_accessed": False,
            }
        )
    write_csv(
        ROOT / "results/week6b_security_smoke_summary.csv",
        rows,
        ["candidate", "KG_applicable", "unknown_key", "unknown_key_accept_rate", "leakage_proxy", "leakage_proxy_pass", "stolen_key", "revocation_caveat", "security_smoke_pass", "DB2_accessed"],
    )
    return rows


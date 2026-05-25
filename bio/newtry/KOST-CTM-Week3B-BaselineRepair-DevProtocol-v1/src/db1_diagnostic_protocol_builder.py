"""DB1 diagnostic-only protocol."""

from __future__ import annotations

from typing import Any

from . import ROOT, write_json, write_text


def run() -> dict[str, Any]:
    allowed = [
        "source feature domain shift analysis",
        "active overlap analysis",
        "threshold failure diagnosis",
        "baseline comparison after repaired exporter",
        "development of a new domain-generalization method only if future confirm uses a separate dataset",
    ]
    forbidden = [
        "fresh confirm",
        "final success claim",
        "selecting final threshold for DB1 claim",
        "hiding failure",
        "tuning then reporting DB1 as fresh",
    ]
    payload = {
        "db1_status": "diagnostic_observed_not_fresh",
        "allowed_uses": allowed,
        "forbidden_uses": forbidden,
        "db1_diagnostic_protocol_ready": True,
        "db1_final_used_for_fresh_claim": False,
    }
    write_json(ROOT / "protocol_dev/db1_diagnostic_protocol.json", payload)
    md = "# DB1 Diagnostic Protocol\n\n## Allowed Uses\n\n"
    md += "\n".join(f"- {x}" for x in allowed)
    md += "\n\n## Forbidden Uses\n\n" + "\n".join(f"- {x}" for x in forbidden) + "\n"
    write_text(ROOT / "reports/db1_diagnostic_protocol.md", md)
    return payload


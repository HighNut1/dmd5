from __future__ import annotations

from pathlib import Path
from typing import Any

from . import CANONICAL, POLISH_TABLES, TABLES_CHECKED_DIR, TABLE_FILES, forbidden_hits, read_text, write_csv, write_json


def _caption_text(text: str) -> str:
    lines = text.splitlines()
    return "\n".join(lines[:3]).lower()


def run() -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    combined_text = "\n\n".join(read_text(POLISH_TABLES / filename) for filename in TABLE_FILES)
    combined_metric_checks = {
        "eer": CANONICAL["eer"] in combined_text,
        "allpairs": CANONICAL["allpairs"] in combined_text or "0.090158045977" in combined_text,
        "far": CANONICAL["far"] in combined_text,
        "frr": CANONICAL["frr"] in combined_text,
        "balanced": CANONICAL["balanced"] in combined_text,
        "threshold": CANONICAL["threshold"] in combined_text,
        "no_key_nn_top1": CANONICAL["no_key_nn_top1"] in combined_text,
    }
    for filename in TABLE_FILES:
        path = POLISH_TABLES / filename
        text = read_text(path)
        lower_caption = _caption_text(text)
        lower = text.lower()
        if filename == "table_main_performance_with_caption.md":
            metric_checks = {
                "eer": CANONICAL["eer"] in text,
                "allpairs": CANONICAL["allpairs"] in text,
                "far": CANONICAL["far"] in text,
                "frr": CANONICAL["frr"] in text,
                "balanced": CANONICAL["balanced"] in text,
                "threshold": CANONICAL["threshold"] in text,
            }
        elif filename == "table_security_with_caption.md":
            metric_checks = {
                "no_key_nn_top1": CANONICAL["no_key_nn_top1"] in text,
                "allpairs_rounded": "0.090158" in text,
                "stolen_sub7_rounded": "0.064204" in text,
            }
        elif filename == "table_threshold_with_caption.md":
            metric_checks = {
                "far_rounded": "0.072578" in text,
                "frr_rounded": "0.071429" in text,
                "balanced_rounded": "0.072003" in text,
            }
        elif filename == "table_ablation_history_with_caption.md":
            metric_checks = {
                "eer": CANONICAL["eer"] in text or "0.064203612479" in text,
                "allpairs": CANONICAL["allpairs"] in text or "0.090158045977" in text,
            }
        else:
            metric_checks = {
                "eer": CANONICAL["eer"] in text,
                "no_key_nn_top1": CANONICAL["no_key_nn_top1"] in text,
            }
        hits = forbidden_hits(text)
        forbidden_failures = [hit for hit in hits if not hit["allowed_negative"]]
        current_protocol = "current-protocol" in lower_caption or "current protocol" in lower_caption
        fresh_or_claim_caveat = any(token in lower_caption for token in ["fresh", "future evidence", "deployment-readiness", "avoid"])
        caption_ok = current_protocol or fresh_or_claim_caveat
        row = {
            "table": filename,
            "found": path.exists(),
            "metric_consistent": all(metric_checks.values()),
            "caption_caveat_ok": caption_ok,
            "current_protocol_caption": current_protocol,
            "fresh_or_claim_caveat": fresh_or_claim_caveat,
            "forbidden_claim_found": bool(forbidden_failures),
            "notes": "claim-matrix forbidden terms are allowed only in false/avoidance rows" if "claim_matrix" in filename else "",
        }
        rows.append(row)
    csv_path = write_csv(TABLES_CHECKED_DIR / "table_metric_consistency.csv", rows)
    payload = {
        "tables_checked": rows,
        "combined_metric_checks": combined_metric_checks,
        "metric_consistency": all(combined_metric_checks.values()) and all(row["metric_consistent"] for row in rows),
        "caption_caveats": all(row["caption_caveat_ok"] for row in rows),
        "forbidden_claim": any(row["forbidden_claim_found"] for row in rows),
        "csv": csv_path,
        "pass": all(row["metric_consistent"] and row["caption_caveat_ok"] and not row["forbidden_claim_found"] for row in rows),
    }
    write_json(TABLES_CHECKED_DIR / "table_check_report.json", payload)
    return payload

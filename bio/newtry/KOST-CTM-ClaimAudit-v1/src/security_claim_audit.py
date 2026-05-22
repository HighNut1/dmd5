from __future__ import annotations

from typing import Any

from . import FINAL_PAPER, FINAL_REPORTS, PHASE2D_RESULTS, RESULTS_DIR, as_bool, load_json, text_files, write_csv, write_json


def run() -> dict[str, Any]:
    security = load_json(PHASE2D_RESULTS / "security_confirm_summary.json")
    combined = "\n".join(path.read_text(encoding="utf-8", errors="replace").lower() for path in text_files([FINAL_REPORTS, FINAL_PAPER]))
    required_caveats = {
        "with_key_invertibility_risk_remains": "with-key invertibility" in combined,
        "no_key_leakage_not_zero_leakage": "no-key leakage improved" in combined and ("zero leakage" not in combined or "does not mean zero leakage" in combined),
        "strict_reject_key_tag_validation": "strict reject" in combined or "key/tag validation" in combined or "key checks" in combined,
        "formal_security_proof_not_provided": "formal security proof" in combined or "not a formal deploy-ready claim" in combined,
    }
    rows = [
        {"claim": "unknown-key pass under strict reject mode", "evidence": security.get("unknown_pass"), "wording_ok": as_bool(security.get("unknown_pass")), "required_caveat": "strict reject relies on key/tag validation"},
        {"claim": "stolen-key sub7", "evidence": security.get("stolen_key_EER"), "wording_ok": as_bool(security.get("stolen_sub7")), "required_caveat": "with-key attacker remains an upper-bound risk model"},
        {"claim": "revocation pass", "evidence": security.get("revocation"), "wording_ok": as_bool(security.get("revocation_pass")), "required_caveat": "revocation metric, not formal unlinkability proof"},
        {"claim": "no-key leakage improved", "evidence": security.get("no_key_NN_top1"), "wording_ok": as_bool(security.get("leakage_improved")), "required_caveat": "improved does not mean zero leakage"},
    ]
    payload = {
        "rows": rows,
        "required_caveats": required_caveats,
        "pass": all(row["wording_ok"] for row in rows) and all(required_caveats.values()),
    }
    write_csv(RESULTS_DIR / "security_claim_audit.csv", rows)
    write_json(RESULTS_DIR / "security_claim_audit.json", payload)
    return payload

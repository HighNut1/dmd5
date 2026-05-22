from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


SCHEME_ROOT = Path(__file__).resolve().parent
if str(SCHEME_ROOT) not in sys.path:
    sys.path.insert(0, str(SCHEME_ROOT))

from src import RESULTS_DIR, SCHEME, ensure_dirs, write_json  # noqa: E402
from src.candidate_registry import stamp_eval_start, write_candidate_registry  # noqa: E402
from src.g2_score_replay import run_g2_score_replay  # noqa: E402
from src.leakage_audit import run_leakage_audit  # noqa: E402
from src.qctf_matcher import score_all_qctf_variants  # noqa: E402
from src.reporting import decide, write_report  # noqa: E402
from src.resource_audit import run_resource_audit  # noqa: E402
from src.security_revocation import run_revocation_eval  # noqa: E402
from src.security_stolen_key import run_stolen_key_eval  # noqa: E402
from src.security_unknown_key import run_unknown_key_eval  # noqa: E402
from src.systemb_eval import run_systemb_eval  # noqa: E402
from src.template_builder import build_templates  # noqa: E402
from src.template_spec import systemb_variants, write_template_spec  # noqa: E402
from src.threshold_protocol import run_threshold_protocol  # noqa: E402
from src.unlinkability_audit import run_unlinkability_audit  # noqa: E402


MODE_LINE = (
    "QCTF-SystemB-v1 MODE: protected score-level matcher scaffold/eval; "
    "fixed G2 fusion weights; no final-test config selection; no old-directory writes."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run QCTF-SystemB-v1 protected matcher.")
    parser.add_argument("--config", type=Path, default=SCHEME_ROOT / "configs/systemb_qctf_v1_smoke.json")
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--run-eval", action="store_true")
    parser.add_argument("--max-pairs", type=int, default=None)
    parser.add_argument("--allow-cpu", action="store_true")
    parser.add_argument("--force-rebuild-cache", action="store_true")
    parser.add_argument("--skip-security", action="store_true")
    parser.add_argument("--skip-allpairs", action="store_true")
    return parser.parse_args()


def load_config(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def variant_names() -> list[str]:
    return [row["variant"] for row in systemb_variants()]


def run_smoke(args: argparse.Namespace, config: dict[str, Any]) -> dict[str, Any]:
    audit = run_resource_audit()
    if not audit["all_critical_found"]:
        raise RuntimeError(f"missing critical resources: {audit['missing_critical']}")
    replay = run_g2_score_replay(force_rebuild=bool(args.force_rebuild_cache))
    if not replay["g2_replay_pass"]:
        raise RuntimeError("G2 replay failed; not continuing smoke.")
    spec = write_template_spec()
    write_candidate_registry()
    smoke_variants = ["V0_replay_float_oracle", "V1_q8_conf_t02"]
    build_templates(smoke_variants, max_templates=int(config.get("max_templates", 64)))
    score_all_qctf_variants(max_pairs=int(args.max_pairs or config.get("max_pairs", 2048)), variant_names=smoke_variants)
    summary = {
        "scheme": SCHEME,
        "mode": "smoke_only",
        "resource_audit_pass": bool(audit["all_critical_found"]),
        "g2_replay_pass": bool(replay["g2_replay_pass"]),
        "template_spec_written": True,
        "smoke_variants": smoke_variants,
        "final_test_used_for_selection": False,
        "old_directories_modified": False,
        "h1_checkpoint_modified": False,
        "ready_for_full_eval": True,
    }
    write_json(RESULTS_DIR / "smoke_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return summary


def run_eval(args: argparse.Namespace, config: dict[str, Any]) -> dict[str, Any]:
    audit = run_resource_audit()
    if not audit["all_critical_found"]:
        raise RuntimeError(f"missing critical resources: {audit['missing_critical']}")
    replay = run_g2_score_replay(force_rebuild=bool(args.force_rebuild_cache))
    if not replay["g2_replay_pass"]:
        raise RuntimeError("G2 replay failed; not continuing eval.")
    spec = write_template_spec()
    registry = stamp_eval_start(write_candidate_registry())
    names = variant_names()
    build_templates(names)
    score_all_qctf_variants(variant_names=names)
    threshold = run_threshold_protocol(names)
    eval_summary = run_systemb_eval(names, threshold_rows=threshold["rows"])
    if args.skip_security:
        unknown = {"rows": []}
        stolen = {"rows": []}
        revocation = {"rows": []}
        unlink = {"rows": []}
        leakage = {"rows": []}
    else:
        unknown = run_unknown_key_eval(names)
        stolen = run_stolen_key_eval(names)
        revocation = run_revocation_eval(names)
        unlink = run_unlinkability_audit(names)
        leakage = run_leakage_audit(names)
    decision = decide(
        eval_rows=eval_summary["rows"],
        threshold_rows=threshold["rows"],
        unknown_rows=unknown["rows"],
        stolen_rows=stolen["rows"],
        revocation_rows=revocation["rows"],
        unlink_rows=unlink["rows"],
        leakage_rows=leakage["rows"],
    )
    decision.update(
        {
            "registry_written_before_eval": registry.get("registry_written_before_eval"),
            "no_candidates_added_after_eval": registry.get("no_candidates_added_after_eval"),
            "old_directories_modified": False,
            "h1_checkpoint_modified": False,
        }
    )
    write_json(RESULTS_DIR / "systemb_decision.json", decision)
    write_report(
        audit=audit,
        replay=replay,
        spec=spec,
        eval_rows=eval_summary["rows"],
        threshold_rows=threshold["rows"],
        unknown_rows=unknown["rows"],
        stolen_rows=stolen["rows"],
        revocation_rows=revocation["rows"],
        unlink_rows=unlink["rows"],
        leakage_rows=leakage["rows"],
        decision=decision,
    )
    print(json.dumps(decision, ensure_ascii=False, indent=2), flush=True)
    return decision


def main() -> None:
    ensure_dirs()
    args = parse_args()
    config = load_config(args.config)
    print(MODE_LINE, flush=True)
    if args.smoke_only:
        run_smoke(args, config)
        return
    if args.run_eval:
        run_eval(args, config)
        return
    raise RuntimeError("Pass --smoke-only or --run-eval.")


if __name__ == "__main__":
    main()

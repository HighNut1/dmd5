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
from src.eval_protocol import run_eval_protocol  # noqa: E402
from src.g2_component_replay import run_component_replay  # noqa: E402
from src.kost_matcher import score_all_kost_candidates  # noqa: E402
from src.leakage_audit import run_leakage_audit  # noqa: E402
from src.orthogonal_keygen import run_orthogonal_selftest  # noqa: E402
from src.orthogonal_template_builder import build_templates  # noqa: E402
from src.reporting import decide, write_report  # noqa: E402
from src.resource_audit import run_resource_audit  # noqa: E402
from src.score_closeness_audit import run_score_closeness  # noqa: E402
from src.security_revocation import run_revocation_eval  # noqa: E402
from src.security_stolen_key import run_stolen_key_eval  # noqa: E402
from src.security_unknown_key import run_unknown_key_eval  # noqa: E402
from src.template_spec import kost_candidates, write_template_spec  # noqa: E402
from src.threshold_protocol import run_threshold_protocol  # noqa: E402
from src.unlinkability_audit import run_unlinkability_audit  # noqa: E402


MODE_LINE = (
    "KOST-CTM-v1 MODE: keyed orthogonal score-preserving template CTM; "
    "fixed G2 oracle weights; no final-test selection; no old-directory writes."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run KOST-CTM v1.")
    parser.add_argument("--config", type=Path, default=SCHEME_ROOT / "configs/kost_ctm_v1_smoke.json")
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


def candidate_names() -> list[str]:
    return [row["candidate"] for row in kost_candidates()]


def run_smoke(args: argparse.Namespace, config: dict[str, Any]) -> dict[str, Any]:
    audit = run_resource_audit()
    if not audit["all_critical_found"]:
        raise RuntimeError(f"missing critical resources: {audit['missing_critical']}")
    replay = run_component_replay(force_rebuild=bool(args.force_rebuild_cache))
    if not replay["component_replay_pass"]:
        raise RuntimeError("G2 component replay failed; not continuing smoke.")
    selftest = run_orthogonal_selftest()
    if not selftest["selftest_pass"]:
        raise RuntimeError("orthogonal selftest failed; not continuing smoke.")
    write_template_spec()
    registry = write_candidate_registry()
    smoke_names = ["O0_G2_oracle_reference", "I0_identity_float_components", "R1_signedperm_float_m768", "H1_hadamard_float_m768", "H2_hadamard_q8_m768"]
    build_templates(smoke_names, max_templates=int(config.get("max_templates", 64)))
    score_all_kost_candidates(candidate_names=smoke_names, max_pairs=int(args.max_pairs or config.get("max_pairs", 4096)))
    threshold = run_threshold_protocol(smoke_names)
    eval_summary = run_eval_protocol(smoke_names, threshold_rows=threshold["rows"])
    closeness = run_score_closeness(smoke_names)
    summary = {
        "scheme": SCHEME,
        "mode": "smoke_only",
        "resource_audit_pass": bool(audit["all_critical_found"]),
        "component_replay_pass": bool(replay["component_replay_pass"]),
        "orthogonal_selftest_pass": bool(selftest["selftest_pass"]),
        "smoke_candidates": smoke_names,
        "ready_for_full_eval": True,
        "old_directories_modified": False,
        "h1_g2_checkpoint_modified": False,
        "final_test_used_for_selection": False,
    }
    write_json(RESULTS_DIR / "smoke_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return summary


def run_eval(args: argparse.Namespace, config: dict[str, Any]) -> dict[str, Any]:
    audit = run_resource_audit()
    if not audit["all_critical_found"]:
        raise RuntimeError(f"missing critical resources: {audit['missing_critical']}")
    replay = run_component_replay(force_rebuild=bool(args.force_rebuild_cache))
    if not replay["component_replay_pass"]:
        raise RuntimeError("G2 component replay failed; not continuing eval.")
    selftest = run_orthogonal_selftest()
    if not selftest["selftest_pass"]:
        raise RuntimeError("orthogonal selftest failed; not continuing eval.")
    write_template_spec()
    registry = stamp_eval_start(write_candidate_registry())
    names = candidate_names()
    build_templates(names)
    score_all_kost_candidates(candidate_names=names)
    threshold = run_threshold_protocol(names)
    eval_summary = run_eval_protocol(names, threshold_rows=threshold["rows"])
    closeness = run_score_closeness(names)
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
        closeness_rows=closeness["rows"],
        threshold_rows=threshold["rows"],
        unknown_rows=unknown["rows"],
        stolen_rows=stolen["rows"],
        revocation_rows=revocation["rows"],
        unlink_rows=unlink["rows"],
        leakage_rows=leakage["rows"],
    )
    write_report(
        audit=audit,
        replay=replay,
        registry=registry,
        closeness_rows=closeness["rows"],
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


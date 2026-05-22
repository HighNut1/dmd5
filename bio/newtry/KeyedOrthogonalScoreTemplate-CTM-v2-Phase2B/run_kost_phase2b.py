from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


SCHEME_ROOT = Path(__file__).resolve().parent
if str(SCHEME_ROOT) not in sys.path:
    sys.path.insert(0, str(SCHEME_ROOT))

from src import ensure_dirs  # noqa: E402
from src.correct_key_equivalence import run_correct_key_equivalence  # noqa: E402
from src.dropout_ablation import run_dropout_ablation  # noqa: E402
from src.frozen_candidate_registry import write_frozen_registry  # noqa: E402
from src.key_gated_matcher import write_all_scores  # noqa: E402
from src.key_gated_storage import run_key_gated_selftest  # noqa: E402
from src.leakage_eval import run_leakage_eval  # noqa: E402
from src.phase2b_decision import run_phase2b_decision  # noqa: E402
from src.reporting import write_report  # noqa: E402
from src.resource_audit import run_resource_audit  # noqa: E402
from src.revocation_eval import run_revocation_eval  # noqa: E402
from src.stolen_key_eval import run_stolen_key_eval  # noqa: E402
from src.template_wrap_builder import build_wrapped_templates  # noqa: E402
from src.threshold_eval import run_threshold_eval  # noqa: E402
from src.unknown_key_eval import run_unknown_key_eval  # noqa: E402


MODE_LINE = "KOST Phase2B MODE: frozen key-gated storage alignment; no final-test tuning; no old-directory writes."


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run KOST Phase2B key-gated storage repair diagnostic.")
    parser.add_argument("--config", type=Path, default=SCHEME_ROOT / "configs/kost_phase2b_key_gated_storage.json")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--allow-cpu", action="store_true")
    parser.add_argument("--force-rebuild", action="store_true")
    parser.add_argument("--skip-dropout", action="store_true")
    parser.add_argument("--max-pairs", type=int, default=None)
    return parser.parse_args()


def load_config(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def run_all(args: argparse.Namespace, config: dict[str, Any]) -> dict[str, Any]:
    audit = run_resource_audit()
    if not audit["all_critical_found"]:
        raise RuntimeError(f"missing critical resources: {audit['missing_critical']}")
    registry = write_frozen_registry()
    selftest = run_key_gated_selftest()
    build_wrapped_templates()
    write_all_scores(max_pairs=args.max_pairs)
    run_correct_key_equivalence()
    run_unknown_key_eval()
    run_leakage_eval()
    run_stolen_key_eval()
    run_revocation_eval()
    run_threshold_eval()
    if not args.skip_dropout and bool(config.get("run_dropout_ablation", True)):
        run_dropout_ablation()
    else:
        from src import RESULTS_DIR, write_csv  # local import keeps normal flow tidy

        write_csv(RESULTS_DIR / "dropout_ablation_summary.csv", [])
    decision = run_phase2b_decision()
    write_report(selftest=selftest, decision=decision)
    print(json.dumps(decision, ensure_ascii=False, indent=2), flush=True)
    return {"registry": registry, "decision": decision}


def main() -> None:
    ensure_dirs()
    args = parse_args()
    config = load_config(args.config)
    print(MODE_LINE, flush=True)
    if not args.run:
        raise RuntimeError("Pass --run.")
    run_all(args, config)


if __name__ == "__main__":
    main()

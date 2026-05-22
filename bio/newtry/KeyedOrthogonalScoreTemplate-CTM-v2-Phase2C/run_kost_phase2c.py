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
from src.cohort_normalization import run_cohort_normalization  # noqa: E402
from src.frozen_candidate_registry import write_frozen_candidate_registry  # noqa: E402
from src.impostor_tail_thresholds import run_impostor_tail_thresholds  # noqa: E402
from src.phase2c_decision import run_phase2c_decision  # noqa: E402
from src.quality_conditioned_normalization import run_quality_conditioned_normalization  # noqa: E402
from src.reporting import write_report  # noqa: E402
from src.resource_audit import run_resource_audit  # noqa: E402
from src.score_replay import run_score_replay  # noqa: E402
from src.security_recheck import run_security_recheck  # noqa: E402
from src.split_shift_audit import run_split_shift_audit  # noqa: E402
from src.threshold_eval import run_threshold_eval  # noqa: E402
from src.threshold_protocol_registry import write_threshold_protocol_registry  # noqa: E402


MODE_LINE = "KOST Phase2C MODE: frozen threshold-transfer refinement for key-gated KOST; no final-test threshold/config selection; no old-directory writes."


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run KOST Phase2C threshold refinement.")
    parser.add_argument("--config", type=Path, default=SCHEME_ROOT / "configs/kost_phase2c_threshold_refinement.json")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--allow-cpu", action="store_true")
    parser.add_argument("--force-rebuild", action="store_true")
    parser.add_argument("--max-pairs", type=int, default=None)
    parser.add_argument("--skip-quality-norm", action="store_true")
    return parser.parse_args()


def load_config(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def run_all(args: argparse.Namespace, config: dict[str, Any]) -> dict[str, Any]:
    audit = run_resource_audit()
    if not audit["all_critical_found"]:
        raise RuntimeError(f"missing critical resources: {audit['missing_critical']}")
    write_frozen_candidate_registry()
    run_score_replay()
    run_split_shift_audit()
    write_threshold_protocol_registry()
    run_impostor_tail_thresholds()
    run_cohort_normalization()
    run_quality_conditioned_normalization(skip=args.skip_quality_norm)
    run_threshold_eval()
    run_security_recheck()
    decision = run_phase2c_decision()
    write_report(decision)
    print(json.dumps(decision, ensure_ascii=False, indent=2), flush=True)
    return decision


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

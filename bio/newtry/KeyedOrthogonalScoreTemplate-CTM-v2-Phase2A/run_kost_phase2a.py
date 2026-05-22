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
from src.frozen_candidate_registry import write_frozen_registry  # noqa: E402
from src.leakage_diagnosis import run_leakage_diagnosis  # noqa: E402
from src.reporting import decide_phase2a, write_report  # noqa: E402
from src.reproduce_v1_scores import run_reproduce_v1  # noqa: E402
from src.resource_audit import run_resource_audit  # noqa: E402
from src.revocation_diagnosis import run_revocation_diagnosis  # noqa: E402
from src.security_failure_attribution import run_security_failure_attribution  # noqa: E402
from src.threshold_shift_diagnosis import run_threshold_shift_diagnosis  # noqa: E402
from src.unknown_key_diagnosis import run_unknown_key_diagnosis  # noqa: E402


MODE_LINE = "KOST Phase2A MODE: frozen H2/H3/B2 confirm + security failure localization; no final-test tuning; no old-directory writes."


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run KOST Phase2A frozen confirm/security diagnosis.")
    parser.add_argument("--config", type=Path, default=SCHEME_ROOT / "configs/kost_phase2a_confirm_security.json")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--allow-cpu", action="store_true")
    parser.add_argument("--force-rebuild", action="store_true")
    parser.add_argument("--max-pairs", type=int, default=None)
    return parser.parse_args()


def load_config(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def run_all(args: argparse.Namespace, config: dict[str, Any]) -> dict[str, Any]:
    audit = run_resource_audit()
    if not audit["all_critical_found"]:
        raise RuntimeError(f"missing critical resources: {audit['missing_critical']}")
    registry = write_frozen_registry()
    reproduce = run_reproduce_v1()
    unknown = run_unknown_key_diagnosis()
    threshold = run_threshold_shift_diagnosis()
    leakage = run_leakage_diagnosis()
    revocation = run_revocation_diagnosis()
    attribution = run_security_failure_attribution(reproduce=reproduce, unknown=unknown, threshold=threshold, leakage=leakage, revocation=revocation)
    decision = decide_phase2a(reproduce=reproduce, attribution=attribution)
    write_report(registry=registry, reproduce=reproduce, unknown=unknown, threshold=threshold, leakage=leakage, revocation=revocation, attribution=attribution, decision=decision)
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


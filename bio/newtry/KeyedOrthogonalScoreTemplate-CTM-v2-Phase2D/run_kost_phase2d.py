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
from src.artifact_hash_audit import run_artifact_hash_audit  # noqa: E402
from src.bootstrap_stability import run_bootstrap_stability  # noqa: E402
from src.final_confirm_eval import run_final_confirm_eval  # noqa: E402
from src.fresh_protocol_feasibility import run_fresh_protocol_feasibility  # noqa: E402
from src.frozen_protocol_registry import write_frozen_protocol_registry  # noqa: E402
from src.phase2d_decision import run_phase2d_decision  # noqa: E402
from src.reporting import write_report  # noqa: E402
from src.resource_audit import run_resource_audit  # noqa: E402
from src.score_replay import run_score_replay  # noqa: E402
from src.security_confirm import run_security_confirm  # noqa: E402
from src.subgroup_stability import run_subgroup_stability  # noqa: E402
from src.threshold_replay import run_threshold_replay  # noqa: E402
from src.z_norm_replay import run_znorm_replay  # noqa: E402


MODE_LINE = "KOST Phase2D MODE: frozen H2/z_norm/T11 confirm; no final-test tuning; no old-directory writes."


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run KOST Phase2D frozen confirm.")
    parser.add_argument("--config", type=Path, default=SCHEME_ROOT / "configs/kost_phase2d_frozen_h2_znorm_t11.json")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--allow-cpu", action="store_true")
    parser.add_argument("--force-rebuild", action="store_true")
    parser.add_argument("--bootstrap-n", type=int, default=1000)
    return parser.parse_args()


def load_config(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def run_all(args: argparse.Namespace, config: dict[str, Any]) -> dict[str, Any]:
    audit = run_resource_audit()
    if not audit["all_critical_found"]:
        raise RuntimeError(f"missing critical resources: {audit['missing_critical']}")
    registry = write_frozen_protocol_registry()
    run_artifact_hash_audit(args.config)
    score = run_score_replay()
    znorm = run_znorm_replay()
    threshold = run_threshold_replay()
    final_eval = run_final_confirm_eval(float(threshold["actual_threshold_phase2d"]))
    bootstrap = run_bootstrap_stability(float(threshold["actual_threshold_phase2d"]), n_bootstrap=int(args.bootstrap_n), seed=int(config.get("bootstrap_seed", 20260521)))
    subgroup = run_subgroup_stability(float(threshold["actual_threshold_phase2d"]))
    security = run_security_confirm(final_eval)
    fresh = run_fresh_protocol_feasibility()
    decision = run_phase2d_decision(registry, score, znorm, threshold, final_eval, bootstrap, subgroup, security, fresh)
    write_report(registry, score, znorm, threshold, final_eval, bootstrap, subgroup, security, fresh, decision)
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

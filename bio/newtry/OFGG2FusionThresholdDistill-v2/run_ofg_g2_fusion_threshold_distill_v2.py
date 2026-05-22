from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


SCHEME_ROOT = Path(__file__).resolve().parent
if str(SCHEME_ROOT) not in sys.path:
    sys.path.insert(0, str(SCHEME_ROOT))

from src import RESULTS_DIR, SCHEME, ensure_v2_dirs, write_csv, write_json  # noqa: E402
from src.common_eval_runner import run_evaluator_scaffold  # noqa: E402
from src.distill_trainer import run_trainer_scaffold_smoke  # noqa: E402
from src.hard_pair_miner import run_hard_pair_mining  # noqa: E402
from src.loss_activation_audit import run_loss_activation_audit  # noqa: E402
from src.micro_matrix_runner import run_micro_matrix  # noqa: E402
from src.phase1a_confirm_a1_runner import run_phase1a_confirm_a1  # noqa: E402
from src.phase1a_runner import run_phase1a  # noqa: E402
from src.reporting import RECOMMENDED_NEXT_MATRIX, write_smoke_report  # noqa: E402
from src.reporting import write_phase0b_report  # noqa: E402
from src.resource_audit import run_resource_audit  # noqa: E402
from src.smoke_checks import compute_ready_for_training  # noqa: E402
from src.student_score_probe import run_student_score_probe  # noqa: E402
from src.teacher_score_builder import FORMULA, build_teacher_scores  # noqa: E402
from src.threshold_aware_losses import run_loss_smoke  # noqa: E402
from src.threshold_boundary import (  # noqa: E402
    EXPECTED_ALLPAIRS_EER,
    EXPECTED_CALIBRATION_THRESHOLD,
    EXPECTED_FINAL_EER,
    reconstruct_threshold_boundary,
)


MODE_LINE = (
    "OFGG2-FUSION-THRESHOLD-DISTILL-V2 MODE: H1-start threshold-aware distillation scaffold; "
    "smoke-only; no final-test training; no old-directory writes."
)
H1_BASELINE_EER = 0.07242364532019703


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="OFGG2 fusion threshold distill v2 smoke scaffold.")
    parser.add_argument("--config", type=Path, default=SCHEME_ROOT / "configs/threshold_distill_v2_smoke.json")
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--no-train", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--allow-cpu", action="store_true")
    parser.add_argument("--force-rebuild-cache", action="store_true")
    parser.add_argument("--max-smoke-pairs", type=int, default=512)
    parser.add_argument("--phase0b-loss-activation", action="store_true")
    parser.add_argument("--run-micro-matrix", action="store_true")
    parser.add_argument("--no-final-reference-eval", action="store_true")
    parser.add_argument("--max-candidates", type=int, default=None)
    parser.add_argument("--candidate-registry", type=Path, default=None)
    parser.add_argument("--hard-k", type=int, default=None)
    parser.add_argument("--run-phase1a", action="store_true")
    parser.add_argument("--phase1a-config", type=Path, default=None)
    parser.add_argument("--skip-final-reference-eval", action="store_true")
    parser.add_argument("--run-phase1a-confirm-a1", action="store_true")
    parser.add_argument("--confirm-config", type=Path, default=None)
    parser.add_argument("--confirm-repeats", type=int, default=3)
    parser.add_argument("--skip-repeat-seeds", default="")
    return parser.parse_args()


def load_config(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def relative_files() -> list[str]:
    files = [path for path in SCHEME_ROOT.rglob("*") if path.is_file()]
    return sorted(str(path.relative_to(SCHEME_ROOT)) for path in files)


def main() -> None:
    args = parse_args()
    ensure_v2_dirs()
    config = load_config(args.config)
    print(MODE_LINE, flush=True)

    if args.run_phase1a_confirm_a1:
        confirm_config = load_config(args.confirm_config) if args.confirm_config else config
        skip_seeds = [
            int(item)
            for item in str(args.skip_repeat_seeds or "").replace(",", " ").split()
            if item.strip()
        ]
        decision = run_phase1a_confirm_a1(
            device=str(args.device),
            allow_cpu=bool(args.allow_cpu),
            confirm_repeats=int(args.confirm_repeats),
            skip_repeat_seeds=skip_seeds,
            batch_pairs=int(confirm_config.get("batch_pairs", 32)),
        )
        print(json.dumps(decision, ensure_ascii=False, indent=2), flush=True)
        return

    if args.run_phase1a:
        phase1_config = load_config(args.phase1a_config) if args.phase1a_config else config
        decision = run_phase1a(
            device=str(args.device),
            allow_cpu=bool(args.allow_cpu),
            max_candidates=args.max_candidates,
            candidate_registry=args.candidate_registry,
            skip_final_reference_eval=bool(args.skip_final_reference_eval),
            batch_pairs=int(phase1_config.get("batch_pairs", 32)),
        )
        print(json.dumps(decision, ensure_ascii=False, indent=2), flush=True)
        return

    if args.phase0b_loss_activation:
        audit = run_resource_audit()
        if not audit["all_critical_found"]:
            raise RuntimeError(f"missing critical resources: {audit['missing']}")
        build_teacher_scores(force_rebuild_cache=bool(args.force_rebuild_cache))
        probe_cfg = dict(config.get("student_score_probe", {}))
        hard_cfg = dict(config.get("hard_pair_mining", {}))
        loss_cfg = dict(config.get("loss_activation", {}))
        probe_report = run_student_score_probe(beta=float(probe_cfg.get("beta", 1.0)), force=bool(args.force_rebuild_cache))
        k_values = tuple(int(item) for item in hard_cfg.get("k_values", [64, 128, 256]))
        hard_report = run_hard_pair_mining(k_values=k_values, force=bool(args.force_rebuild_cache))
        loss_report = run_loss_activation_audit(
            device=str(args.device),
            allow_cpu=bool(args.allow_cpu),
            max_pairs=int(loss_cfg.get("max_pairs", 64)),
            lambda_reg=float(loss_cfg.get("lambda_reg", 1.0)),
            lambda_boundary=float(loss_cfg.get("lambda_boundary", 0.1)),
            lambda_hard=float(loss_cfg.get("lambda_hard", 0.2)),
            lambda_preserve=float(loss_cfg.get("lambda_preserve", 5.0)),
            selected_preserve_multiplier=float(loss_cfg.get("selected_preserve_multiplier", 2.0)),
        )
        write_phase0b_report(probe_report=probe_report, hard_report=hard_report, loss_report=loss_report)
        summary = {
            "scheme": SCHEME,
            "mode": "phase0b_loss_activation",
            "student_score_probe_pass": not bool(probe_report.get("final_test_used")),
            "hard_pair_mining_pass": bool(hard_report.get("hard_pair_mining_pass")),
            "loss_activation_pass": bool(loss_report.get("loss_activation_pass")),
            "phase0b_pass": bool(hard_report.get("hard_pair_mining_pass"))
            and bool(loss_report.get("loss_activation_pass"))
            and not bool(probe_report.get("final_test_used"))
            and not bool(hard_report.get("final_test_used"))
            and not bool(loss_report.get("final_test_used")),
            "final_test_used": False,
            "old_directories_modified": False,
            "training_started": False,
        }
        write_json(RESULTS_DIR / "phase0b" / "phase0b_summary.json", summary)
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
        return

    if args.run_micro_matrix:
        batch_pairs = int(config.get("batch_pairs", 32))
        decision = run_micro_matrix(
            device=str(args.device),
            allow_cpu=bool(args.allow_cpu),
            max_candidates=args.max_candidates,
            candidate_registry=args.candidate_registry,
            no_final_reference_eval=bool(args.no_final_reference_eval),
            batch_pairs=batch_pairs,
        )
        print(json.dumps(decision, ensure_ascii=False, indent=2), flush=True)
        return

    if not args.smoke_only:
        raise RuntimeError("This stage only supports --smoke-only.")
    if not args.no_train:
        raise RuntimeError("This stage requires --no-train.")

    audit = run_resource_audit()
    if not audit["all_critical_found"]:
        raise RuntimeError(f"missing critical resources: {audit['missing']}")

    teacher_report = build_teacher_scores(force_rebuild_cache=bool(args.force_rebuild_cache))
    threshold_report = reconstruct_threshold_boundary()
    loss_cfg = dict(config.get("loss", {}))
    teacher_dev_threshold = float(config.get("teacher_dev_threshold", EXPECTED_CALIBRATION_THRESHOLD))
    loss_report = run_loss_smoke(
        teacher_dev_threshold=teacher_dev_threshold,
        max_smoke_pairs=int(args.max_smoke_pairs or config.get("max_smoke_pairs", 512)),
        lambda_reg=float(loss_cfg.get("lambda_reg", 1.0)),
        lambda_boundary=float(loss_cfg.get("lambda_boundary", 0.1)),
        lambda_hard=float(loss_cfg.get("lambda_hard", 0.2)),
        margin_g=float(loss_cfg.get("margin_g", 0.05)),
        margin_i=float(loss_cfg.get("margin_i", 0.05)),
        hard_window=float(loss_cfg.get("hard_window", 3.0)),
    )
    trainer_cfg = dict(config.get("trainer", {}))
    trainer_report = run_trainer_scaffold_smoke(
        device=str(args.device),
        allow_cpu=bool(args.allow_cpu),
        teacher_dev_threshold=teacher_dev_threshold,
        max_smoke_pairs=int(args.max_smoke_pairs or config.get("max_smoke_pairs", 512)),
        trainable_scope=str(trainer_cfg.get("trainable_scope", "head_only")),
    )
    evaluator_report = run_evaluator_scaffold(candidate_name="future_candidate")

    final_split = threshold_report.get("splits", {}).get("final_test", {})
    allpairs_split = threshold_report.get("splits", {}).get("final_allpairs", {})
    frozen = threshold_report.get("frozen_threshold_recheck", [{}])[0]
    summary = {
        "scheme": SCHEME,
        "mode": "smoke_only",
        "old_directories_modified": False,
        "training_started": False,
        "checkpoint_saved": False,
        "final_test_used_for_training": False,
        "h1_checkpoint_found": bool(audit["groups"]["h1_real_model"]["h1_checkpoint"]["found"]),
        "h1_baseline_eer": H1_BASELINE_EER,
        "teacher_formula": FORMULA,
        "teacher_final_eer_reconstructed": final_split.get("EER"),
        "teacher_final_eer_expected": EXPECTED_FINAL_EER,
        "teacher_allpairs_eer_reconstructed": allpairs_split.get("EER"),
        "teacher_allpairs_eer_expected": EXPECTED_ALLPAIRS_EER,
        "frozen_threshold": float(EXPECTED_CALIBRATION_THRESHOLD),
        "final_optimal_threshold": final_split.get("threshold"),
        "frozen_final_far": frozen.get("FAR_at_threshold"),
        "frozen_final_frr": frozen.get("FRR_at_threshold"),
        "teacher_reconstruction_pass": bool(threshold_report.get("smoke_teacher_reconstruction_pass")),
        "threshold_failure_reproduced": bool(threshold_report.get("threshold_failure_reproduced")),
        "loss_smoke_pass": bool(loss_report.get("finite")) and not bool(loss_report.get("final_test_used_for_loss")),
        "trainer_scaffold_pass": bool(trainer_report.get("model_loaded"))
        and bool(trainer_report.get("one_batch_forward_ok"))
        and bool(trainer_report.get("one_batch_loss_finite"))
        and bool(trainer_report.get("no_checkpoint_saved")),
        "evaluator_scaffold_pass": bool(evaluator_report.get("common_evaluator_readable"))
        and bool(evaluator_report.get("h1_train_embeddings", {}).get("readable"))
        and bool(evaluator_report.get("h1_test_embeddings", {}).get("readable"))
        and bool(evaluator_report.get("no_full_eval_run")),
        "ready_for_training": False,
        "recommended_next_matrix": RECOMMENDED_NEXT_MATRIX,
        "teacher_score_builder_rebuilt": bool(teacher_report.get("rebuilt")),
    }
    summary["ready_for_training"] = compute_ready_for_training(summary)
    write_json(RESULTS_DIR / "smoke_summary.json", summary)
    write_csv(RESULTS_DIR / "smoke_summary.csv", [summary])
    files_written = relative_files()
    write_smoke_report(
        summary,
        audit=audit,
        threshold_report=threshold_report,
        loss_report=loss_report,
        trainer_report=trainer_report,
        evaluator_report=evaluator_report,
        files_written=files_written,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()

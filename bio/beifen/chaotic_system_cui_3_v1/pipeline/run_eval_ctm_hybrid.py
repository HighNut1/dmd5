from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch


CURRENT_DIR = Path(__file__).resolve().parent
CHAOTIC_ROOT = CURRENT_DIR.parent
BIO_ROOT = CHAOTIC_ROOT.parent
REPO_ROOT = BIO_ROOT.parent

if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from bio.chaotic_system_cui_3_v1.config import DEFAULT_EXPERIMENT_NAME, EvalConfig, checkpoint_path, eval_report_path
from bio.chaotic_system_cui_3_v1.eval.ctm_hybrid import evaluate_kcnct_ctm_checkpoint
from bio.chaotic_system_cui_3_v1.pipeline.common import save_json


def default_checkpoint(experiment_name: str) -> Path:
    for stage in ("stage3", "stage2", "stage1"):
        path = checkpoint_path(stage, experiment_name)
        if path.exists():
            return path
    return checkpoint_path("stage3", experiment_name)


def parse_args() -> argparse.Namespace:
    defaults = EvalConfig()
    parser = argparse.ArgumentParser(description="Evaluate KC-NCT + CTM hybrid templates.")
    parser.add_argument("--experiment-name", type=str, default=DEFAULT_EXPERIMENT_NAME)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--embeddings-path", type=Path, default=None)
    parser.add_argument("--select-bits", type=int, default=384)
    parser.add_argument(
        "--template-mode",
        type=str,
        default="nct_binary",
        choices=("nct_binary", "raw_binary", "raw_xor_key_mask", "raw_xor_nct_mask"),
    )
    parser.add_argument(
        "--distance-mode",
        type=str,
        default="hamming",
        choices=("hamming", "confidence_hamming"),
    )
    parser.add_argument(
        "--selector-mode",
        type=str,
        default="random",
        choices=(
            "random",
            "reliable_pool",
            "reliable_weighted",
            "discriminative_pool",
            "discriminative_weighted",
            "pareto_pool",
            "pareto_weighted",
        ),
    )
    parser.add_argument("--selector-score-path", type=Path, default=None)
    parser.add_argument("--selector-train-embeddings-path", type=Path, default=None)
    parser.add_argument(
        "--selector-score-kind",
        type=str,
        default="reliability",
        choices=("reliability", "discriminability"),
    )
    parser.add_argument("--selector-pool-factor", type=float, default=2.0)
    parser.add_argument("--confidence-power", type=float, default=1.0)
    parser.add_argument("--bit-weight-path", type=Path, default=None)
    parser.add_argument("--chaos-master-key", type=str, default=defaults.master_key)
    parser.add_argument("--ctm-master-key", type=str, default=f"{defaults.master_key}::ctm")
    parser.add_argument("--version-id", type=str, default=defaults.version_id)
    parser.add_argument("--revocation-version-id", type=str, default=defaults.revocation_version_id)
    parser.add_argument("--device", type=str, default="")
    parser.add_argument("--max-records", type=int, default=defaults.max_records)
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    checkpoint = args.checkpoint or default_checkpoint(args.experiment_name)
    if not checkpoint.exists():
        raise FileNotFoundError(f"checkpoint not found: {checkpoint}")
    device = torch.device(args.device) if args.device else None
    summary = evaluate_kcnct_ctm_checkpoint(
        checkpoint=checkpoint,
        embeddings_path=args.embeddings_path,
        select_bits=args.select_bits,
        chaos_master_key=args.chaos_master_key,
        ctm_master_key=args.ctm_master_key,
        version_id=args.version_id,
        revocation_version_id=args.revocation_version_id,
        device=device,
        max_records=args.max_records,
        template_mode=args.template_mode,
        distance_mode=args.distance_mode,
        selector_mode=args.selector_mode,
        selector_score_path=args.selector_score_path,
        selector_train_embeddings_path=args.selector_train_embeddings_path,
        selector_score_kind=args.selector_score_kind,
        selector_pool_factor=args.selector_pool_factor,
        confidence_power=args.confidence_power,
        bit_weight_path=args.bit_weight_path,
    )
    output = args.output or eval_report_path(
        f"ctm_{args.template_mode}_{args.distance_mode}_{args.selector_mode}_p{args.confidence_power:g}_G{int(args.select_bits)}",
        args.experiment_name,
    )
    save_json(summary, output)
    print(f"ctm eval: {output}")
    print(f"template mode={summary['template_mode']}")
    print(f"distance mode={summary['distance_mode']}")
    print(f"selector mode={summary['selector_mode']}")
    print(f"selector score kind={summary['selector_score_kind']}")
    print(f"confidence power={summary['confidence_power']}")
    print(f"bit weight path={summary['bit_weight_path']}")
    print(f"basic CTM EER={summary['ctm']['basic_ctm']['eer']:.4f}")
    print(f"same-key EER={summary['ctm']['same_key']['eer']:.4f}")
    print(f"unknown-key EER={summary['ctm']['unknown_key']['eer']:.4f}")
    print(f"stolen-key EER={summary['ctm']['stolen_key']['eer']:.4f}")
    print(f"genuine hamming mean={summary['ctm']['same_key']['positive']['mean']:.6f}")
    print(f"impostor hamming mean={summary['ctm']['same_key']['impostor']['mean']:.6f}")


if __name__ == "__main__":
    main()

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
from bio.chaotic_system_cui_3_v1.embedding.eval_raw_embedding import evaluate_raw_embeddings
from bio.chaotic_system_cui_3_v1.eval.common import evaluate_checkpoint
from bio.chaotic_system_cui_3_v1.pipeline.common import save_json


def default_checkpoint(experiment_name: str) -> Path:
    for stage in ("stage3", "stage2", "stage1"):
        path = checkpoint_path(stage, experiment_name)
        if path.exists():
            return path
    return checkpoint_path("stage3", experiment_name)


def parse_args() -> argparse.Namespace:
    defaults = EvalConfig()
    parser = argparse.ArgumentParser(description="Run all KC-NCT evaluations.")
    parser.add_argument("--experiment-name", type=str, default=DEFAULT_EXPERIMENT_NAME)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--embeddings-path", type=Path, default=None)
    parser.add_argument("--master-key", type=str, default=defaults.master_key)
    parser.add_argument("--version-id", type=str, default=defaults.version_id)
    parser.add_argument("--revocation-version-id", type=str, default=defaults.revocation_version_id)
    parser.add_argument("--device", type=str, default="")
    parser.add_argument("--max-records", type=int, default=defaults.max_records)
    parser.add_argument("--max-key-sensitivity-records", type=int, default=defaults.max_key_sensitivity_records)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    checkpoint = args.checkpoint or default_checkpoint(args.experiment_name)
    if not checkpoint.exists():
        raise FileNotFoundError(f"checkpoint not found: {checkpoint}")

    device = torch.device(args.device) if args.device else None
    full = evaluate_checkpoint(
        checkpoint=checkpoint,
        embeddings_path=args.embeddings_path,
        master_key=args.master_key,
        version_id=args.version_id,
        revocation_version_id=args.revocation_version_id,
        device=device,
        max_records=args.max_records,
        max_key_sensitivity_records=args.max_key_sensitivity_records,
    )

    full_path = eval_report_path("all", args.experiment_name)
    save_json(full, full_path)
    save_json(
        {"checkpoint": full["checkpoint"], "continuous": full["continuous"]["same_key"], "binary": full["binary"]["same_key"]},
        eval_report_path("same_key", args.experiment_name),
    )
    save_json(
        {"checkpoint": full["checkpoint"], "continuous": full["continuous"]["unknown_key"], "binary": full["binary"]["unknown_key"]},
        eval_report_path("unknown_key", args.experiment_name),
    )
    save_json(
        {"checkpoint": full["checkpoint"], "continuous": full["continuous"]["stolen_key"], "binary": full["binary"]["stolen_key"]},
        eval_report_path("stolen_key", args.experiment_name),
    )
    save_json(
        {"checkpoint": full["checkpoint"], "continuous": full["continuous"]["revocation"], "binary": full["binary"]["revocation"]},
        eval_report_path("revocation", args.experiment_name),
    )
    save_json(
        {"checkpoint": full["checkpoint"], "key_sensitivity": full["key_sensitivity"]},
        eval_report_path("trajectory", args.experiment_name),
    )

    embeddings_path = Path(full["embeddings_path"])
    raw = evaluate_raw_embeddings(embeddings_path)
    save_json(raw, eval_report_path("raw_embedding", args.experiment_name))

    print(f"full eval: {full_path}")
    print(f"same-key EER={full['continuous']['same_key']['eer']:.4f}")
    print(f"unknown-key EER={full['continuous']['unknown_key']['eer']:.4f}")
    print(f"stolen-key EER={full['continuous']['stolen_key']['eer']:.4f}")


if __name__ == "__main__":
    main()


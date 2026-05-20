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

from bio.chaotic_system_cui_3_v1.config import EvalConfig, checkpoint_path, eval_report_path
from bio.chaotic_system_cui_3_v1.eval.common import evaluate_checkpoint
from bio.chaotic_system_cui_3_v1.pipeline.common import save_json


def parse_args() -> argparse.Namespace:
    defaults = EvalConfig()
    parser = argparse.ArgumentParser(description="Evaluate trajectory/key sensitivity statistics.")
    parser.add_argument("--checkpoint", type=Path, default=checkpoint_path("stage3"))
    parser.add_argument("--embeddings-path", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=eval_report_path("trajectory"))
    parser.add_argument("--master-key", type=str, default=defaults.master_key)
    parser.add_argument("--version-id", type=str, default=defaults.version_id)
    parser.add_argument("--revocation-version-id", type=str, default=defaults.revocation_version_id)
    parser.add_argument("--device", type=str, default="")
    parser.add_argument("--max-records", type=int, default=defaults.max_records)
    parser.add_argument("--max-key-sensitivity-records", type=int, default=defaults.max_key_sensitivity_records)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device) if args.device else None
    full = evaluate_checkpoint(
        args.checkpoint,
        args.embeddings_path,
        args.master_key,
        args.version_id,
        args.revocation_version_id,
        device=device,
        max_records=args.max_records,
        max_key_sensitivity_records=args.max_key_sensitivity_records,
    )
    report = {
        "checkpoint": full["checkpoint"],
        "stage": full.get("stage"),
        "key_sensitivity": full["key_sensitivity"],
    }
    save_json(report, args.output)
    flip1 = report["key_sensitivity"].get("flip_1_bit", {})
    lya = flip1.get("lyapunov_proxy", {}).get("mean", float("nan"))
    print(f"trajectory lyapunov proxy={lya:.4f}")
    print(f"report: {args.output}")


if __name__ == "__main__":
    main()


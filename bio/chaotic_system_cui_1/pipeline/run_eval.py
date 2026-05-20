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

from bio.chaotic_system_cui_1.config import EvalConfig, checkpoint_path, eval_report_path
from bio.chaotic_system_cui_1.pipeline.eval_utils import (
    build_model_from_checkpoint,
    default_eval_beta_from_payload,
    evaluate_transform_model,
    payload_to_metadata,
    save_json,
    set_seed,
)


def parse_args() -> argparse.Namespace:
    defaults = EvalConfig()
    parser = argparse.ArgumentParser(description="Evaluate keyed neural chaos transform on cached embeddings.")
    parser.add_argument("--checkpoint", type=Path, default=checkpoint_path())
    parser.add_argument("--embeddings-path", type=Path, default=None)
    parser.add_argument("--master-key", type=str, default=defaults.master_key)
    parser.add_argument("--version-id", type=str, default=defaults.version_id)
    parser.add_argument("--revocation-version-id", type=str, default=defaults.revocation_version_id)
    parser.add_argument("--output", type=Path, default=eval_report_path())
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="")
    parser.add_argument("--beta-eval", type=float, default=0.0)
    parser.add_argument(
        "--max-key-sensitivity-records",
        type=int,
        default=defaults.max_key_sensitivity_records,
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    device = torch.device(args.device) if args.device else None
    model, payload, runtime_device = build_model_from_checkpoint(args.checkpoint, device=device)

    if args.embeddings_path is None:
        embeddings_path = Path(payload["embedding_config"]["test_embeddings_path"])
    else:
        embeddings_path = Path(args.embeddings_path)
    beta_eval = float(args.beta_eval) if float(args.beta_eval) > 0.0 else default_eval_beta_from_payload(payload)

    summary = evaluate_transform_model(
        model=model,
        embeddings_path=embeddings_path,
        device=runtime_device,
        key_dim=int(payload["chaos_config"]["key_dim"]),
        master_key=args.master_key,
        version_id=args.version_id,
        revocation_version_id=args.revocation_version_id,
        beta=beta_eval,
        max_key_sensitivity_records=args.max_key_sensitivity_records,
    )
    summary["checkpoint"] = str(args.checkpoint)
    summary["device"] = str(runtime_device)
    summary["checkpoint_meta"] = payload_to_metadata(payload)

    save_json(summary, args.output)
    print(f"📄 eval summary: {args.output}")
    print(
        "📌 binary same-key EER="
        f"{summary['binary']['same_key']['eer']:.4f}, "
        f"continuous same-key EER={summary['continuous']['same_key']['eer']:.4f}"
    )


if __name__ == "__main__":
    main()

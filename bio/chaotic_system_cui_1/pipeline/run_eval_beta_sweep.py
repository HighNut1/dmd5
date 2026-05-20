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

from bio.chaotic_system_cui_1.config import REPORT_RESULT_DIR, EvalConfig, checkpoint_path
from bio.chaotic_system_cui_1.pipeline.eval_utils import (
    build_model_from_checkpoint,
    default_eval_beta_from_payload,
    evaluate_transform_model,
    payload_to_metadata,
    save_json,
    set_seed,
)


def parse_beta_list(raw: str) -> list[float]:
    values = []
    for token in str(raw).split(","):
        token = token.strip()
        if not token:
            continue
        values.append(float(token))
    if not values:
        raise ValueError("beta list is empty")
    return values


def sanitize(value: float) -> str:
    return str(value).replace(".", "p")


def parse_args() -> argparse.Namespace:
    defaults = EvalConfig()
    parser = argparse.ArgumentParser(description="Sweep eval beta for a trained keyed neural chaos checkpoint.")
    parser.add_argument("--checkpoint", type=Path, default=checkpoint_path())
    parser.add_argument("--embeddings-path", type=Path, default=None)
    parser.add_argument("--master-key", type=str, default=defaults.master_key)
    parser.add_argument("--version-id", type=str, default=defaults.version_id)
    parser.add_argument("--revocation-version-id", type=str, default=defaults.revocation_version_id)
    parser.add_argument("--betas", type=str, default="1,2,4,8,12")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Defaults to results/reports/<checkpoint_stem>_eval_beta_sweep.json",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="")
    parser.add_argument("--max-key-sensitivity-records", type=int, default=16)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    device = torch.device(args.device) if args.device else None
    model, payload, runtime_device = build_model_from_checkpoint(args.checkpoint, device=device)
    embeddings_path = (
        Path(payload["embedding_config"]["test_embeddings_path"])
        if args.embeddings_path is None
        else Path(args.embeddings_path)
    )
    betas = parse_beta_list(args.betas)

    results = []
    for beta in betas:
        summary = evaluate_transform_model(
            model=model,
            embeddings_path=embeddings_path,
            device=runtime_device,
            key_dim=int(payload["chaos_config"]["key_dim"]),
            master_key=args.master_key,
            version_id=args.version_id,
            revocation_version_id=args.revocation_version_id,
            beta=float(beta),
            max_key_sensitivity_records=args.max_key_sensitivity_records,
        )
        row = {
            "beta_eval": float(beta),
            "binary_same_key_eer": float(summary["binary"]["same_key"]["eer"]),
            "binary_same_key_auc": float(summary["binary"]["same_key"]["auc"]),
            "binary_genuine_mean": float(summary["binary"]["same_key"]["positive"]["mean"]),
            "binary_impostor_mean": float(summary["binary"]["same_key"]["impostor"]["mean"]),
            "binary_unknown_key_eer": float(summary["binary"]["unknown_key"]["eer"]),
            "binary_stolen_key_eer": float(summary["binary"]["stolen_key"]["eer"]),
            "continuous_same_key_eer": float(summary["continuous"]["same_key"]["eer"]),
            "continuous_same_key_auc": float(summary["continuous"]["same_key"]["auc"]),
            "full_summary": summary,
        }
        results.append(row)
        print(
            f"beta={beta:.2f} | "
            f"binary_eer={row['binary_same_key_eer']:.4f} | "
            f"cont_eer={row['continuous_same_key_eer']:.4f}"
        )

    best_binary = min(results, key=lambda item: item["binary_same_key_eer"])
    best_continuous = min(results, key=lambda item: item["continuous_same_key_eer"])

    output_path = (
        args.output
        if args.output is not None
        else REPORT_RESULT_DIR / f"{args.checkpoint.stem}_eval_beta_sweep.json"
    )
    payload_out = {
        "checkpoint": str(args.checkpoint),
        "embeddings_path": str(embeddings_path),
        "device": str(runtime_device),
        "default_eval_beta": default_eval_beta_from_payload(payload),
        "checkpoint_meta": payload_to_metadata(payload),
        "betas": [float(beta) for beta in betas],
        "best_binary_same_key": {
            "beta_eval": float(best_binary["beta_eval"]),
            "eer": float(best_binary["binary_same_key_eer"]),
            "auc": float(best_binary["binary_same_key_auc"]),
        },
        "best_continuous_same_key": {
            "beta_eval": float(best_continuous["beta_eval"]),
            "eer": float(best_continuous["continuous_same_key_eer"]),
            "auc": float(best_continuous["continuous_same_key_auc"]),
        },
        "results": results,
    }
    save_json(payload_out, output_path)
    print(f"📄 eval beta sweep: {output_path}")


if __name__ == "__main__":
    main()

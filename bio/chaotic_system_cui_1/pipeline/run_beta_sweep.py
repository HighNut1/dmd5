from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


CURRENT_DIR = Path(__file__).resolve().parent
CHAOTIC_ROOT = CURRENT_DIR.parent
BIO_ROOT = CHAOTIC_ROOT.parent
REPO_ROOT = BIO_ROOT.parent

if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from bio.chaotic_system_cui_1.config import REPORT_RESULT_DIR, report_path


def parse_list(raw: str) -> list[float]:
    values = []
    for token in str(raw).split(","):
        token = token.strip()
        if not token:
            continue
        values.append(float(token))
    if not values:
        raise ValueError("empty sweep list")
    return values


def sanitize(value: float) -> str:
    return str(value).replace(".", "p")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch multiple beta schedule training runs.")
    parser.add_argument("--experiment-prefix", type=str, required=True)
    parser.add_argument(
        "--mode",
        type=str,
        choices=("fixed", "hold_then_linear"),
        default="fixed",
    )
    parser.add_argument("--beta-values", type=str, default="1,2,4,8")
    parser.add_argument("--beta-start", type=float, default=1.0)
    parser.add_argument("--beta-end", type=float, default=12.0)
    parser.add_argument("--hold-ratios", type=str, default="0.7,0.85")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Defaults to results/reports/<experiment_prefix>_beta_sweep.json",
    )
    parser.add_argument(
        "train_args",
        nargs=argparse.REMAINDER,
        help="Extra args forwarded to run_train.py. Use `--` before forwarded args.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_script = CHAOTIC_ROOT / "pipeline" / "run_train.py"
    forwarded = list(args.train_args)
    if forwarded and forwarded[0] == "--":
        forwarded = forwarded[1:]

    variants = []
    if args.mode == "fixed":
        for beta in parse_list(args.beta_values):
            variants.append(
                {
                    "label": f"fixed_b{sanitize(beta)}",
                    "argv": [
                        "--beta-schedule",
                        "fixed",
                        "--beta-fixed-value",
                        str(beta),
                        "--beta-start",
                        str(beta),
                        "--beta-end",
                        str(beta),
                    ],
                }
            )
    else:
        for hold_ratio in parse_list(args.hold_ratios):
            variants.append(
                {
                    "label": f"hold_{sanitize(hold_ratio)}",
                    "argv": [
                        "--beta-schedule",
                        "hold_then_linear",
                        "--beta-hold-ratio",
                        str(hold_ratio),
                        "--beta-start",
                        str(args.beta_start),
                        "--beta-end",
                        str(args.beta_end),
                    ],
                }
            )

    results = []
    for variant in variants:
        experiment_name = f"{args.experiment_prefix}_{variant['label']}"
        cmd = [
            sys.executable,
            "-u",
            str(train_script),
            "--experiment-name",
            experiment_name,
            *variant["argv"],
            *forwarded,
        ]
        print("🚀", " ".join(cmd))
        subprocess.run(cmd, check=True)

        train_report_path = report_path(experiment_name)
        report_obj = json.loads(train_report_path.read_text())
        results.append(
            {
                "experiment_name": experiment_name,
                "mode": args.mode,
                "variant": variant["label"],
                "report_path": str(train_report_path),
                "best_binary_same_key_eer": float(report_obj["best_binary_same_key_eer"]),
                "best_eval": report_obj["best_eval"],
            }
        )

    best = min(results, key=lambda item: item["best_binary_same_key_eer"])
    output_path = args.output or REPORT_RESULT_DIR / f"{args.experiment_prefix}_beta_sweep.json"
    payload = {
        "experiment_prefix": args.experiment_prefix,
        "mode": args.mode,
        "forwarded_train_args": forwarded,
        "best": best,
        "results": results,
    }
    output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"📄 train beta sweep: {output_path}")


if __name__ == "__main__":
    main()

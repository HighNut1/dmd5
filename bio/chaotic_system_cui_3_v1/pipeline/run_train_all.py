from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


CURRENT_DIR = Path(__file__).resolve().parent
CHAOTIC_ROOT = CURRENT_DIR.parent
BIO_ROOT = CHAOTIC_ROOT.parent
REPO_ROOT = BIO_ROOT.parent

if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from bio.chaotic_system_cui_3_v1.config import DEFAULT_EXPERIMENT_NAME, TrainConfig, checkpoint_path


def parse_args() -> tuple[argparse.Namespace, list[str]]:
    defaults = TrainConfig()
    parser = argparse.ArgumentParser(description="Run all KC-NCT training stages.", add_help=True)
    parser.add_argument("--experiment-name", type=str, default=DEFAULT_EXPERIMENT_NAME)
    parser.add_argument("--epochs-stage1", type=int, default=defaults.epochs_stage1)
    parser.add_argument("--epochs-stage2", type=int, default=defaults.epochs_stage2)
    parser.add_argument("--epochs-stage3", type=int, default=defaults.epochs_stage3)
    parser.add_argument("--skip-stage1", action="store_true")
    parser.add_argument("--skip-stage2", action="store_true")
    parser.add_argument("--skip-stage3", action="store_true")
    return parser.parse_known_args()


def run_module(module: str, args: list[str]) -> None:
    cmd = [sys.executable, "-m", module, *args]
    print("running:", " ".join(cmd))
    subprocess.run(cmd, cwd=REPO_ROOT, check=True)


def main() -> None:
    args, unknown = parse_args()
    base = ["--experiment-name", args.experiment_name, *unknown]

    if not args.skip_stage1:
        run_module(
            "bio.chaotic_system_cui_3_v1.train.train_stage1_base",
            [*base, "--epochs", str(args.epochs_stage1)],
        )

    if not args.skip_stage2:
        run_module(
            "bio.chaotic_system_cui_3_v1.train.train_stage2_key_sep",
            [
                *base,
                "--epochs",
                str(args.epochs_stage2),
                "--resume-from",
                str(checkpoint_path("stage1", args.experiment_name)),
            ],
        )

    if not args.skip_stage3:
        run_module(
            "bio.chaotic_system_cui_3_v1.train.train_stage3_lya",
            [
                *base,
                "--epochs",
                str(args.epochs_stage3),
                "--resume-from",
                str(checkpoint_path("stage2", args.experiment_name)),
            ],
        )


if __name__ == "__main__":
    main()


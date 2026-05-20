from __future__ import annotations

import sys
from pathlib import Path


CURRENT_DIR = Path(__file__).resolve().parent
NEW2_DIR = CURRENT_DIR.parent
if str(NEW2_DIR) not in sys.path:
    sys.path.append(str(NEW2_DIR))

import config
from model import build_model
from train_utils import build_train_argparser, train_experiment


def parse_args():
    parser = build_train_argparser("Train the dual_resnet_interact experiment.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_experiment(
        config=config,
        args=args,
        build_model=build_model,
        experiment_dir=CURRENT_DIR,
    )


if __name__ == "__main__":
    main()


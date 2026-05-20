from __future__ import annotations

import sys
from pathlib import Path

CHAOTIC_ROOT = Path(__file__).resolve().parents[1]
if str(CHAOTIC_ROOT) not in sys.path:
    sys.path.append(str(CHAOTIC_ROOT))

from config import TrainConfig
from train.common import run_training_stage


def main() -> None:
    run_training_stage(
        stage_name="stage1",
        enable_key_sensitivity=False,
        enable_lyapunov=False,
        default_epochs=TrainConfig().epochs_stage1,
    )


if __name__ == "__main__":
    main()

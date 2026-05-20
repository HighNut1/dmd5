from __future__ import annotations

import sys

from bio.chaotic_system_cui_2.config import DEFAULT_EXPERIMENT_NAME, TrainConfig, checkpoint_path
from bio.chaotic_system_cui_2.train.common import run_training_stage


def main() -> None:
    argv = sys.argv[1:]
    if "--resume-from" not in argv:
        argv = ["--resume-from", str(checkpoint_path("stage1", DEFAULT_EXPERIMENT_NAME)), *argv]
    run_training_stage(
        stage_name="stage2",
        enable_key_sensitivity=True,
        enable_lyapunov=False,
        default_epochs=TrainConfig().epochs_stage2,
        argv=argv,
    )


if __name__ == "__main__":
    main()


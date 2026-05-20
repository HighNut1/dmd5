from __future__ import annotations

from bio.chaotic_system_cui_3_v1.config import TrainConfig
from bio.chaotic_system_cui_3_v1.train.common import run_training_stage


def main() -> None:
    run_training_stage(
        stage_name="stage1",
        enable_key_sensitivity=False,
        enable_lyapunov=False,
        default_epochs=TrainConfig().epochs_stage1,
    )


if __name__ == "__main__":
    main()


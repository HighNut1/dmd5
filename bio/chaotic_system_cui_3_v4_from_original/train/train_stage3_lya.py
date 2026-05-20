from __future__ import annotations

import sys
from pathlib import Path

CHAOTIC_ROOT = Path(__file__).resolve().parents[1]
if str(CHAOTIC_ROOT) not in sys.path:
    sys.path.append(str(CHAOTIC_ROOT))

from config import DEFAULT_EXPERIMENT_NAME, TrainConfig, checkpoint_path
from train.common import run_training_stage


def _experiment_name(argv: list[str]) -> str:
    if "--experiment-name" in argv:
        idx = argv.index("--experiment-name")
        if idx + 1 < len(argv):
            return argv[idx + 1]
    for item in argv:
        if item.startswith("--experiment-name="):
            return item.split("=", 1)[1]
    return DEFAULT_EXPERIMENT_NAME


def _has_resume(argv: list[str]) -> bool:
    return "--resume-from" in argv or any(item.startswith("--resume-from=") for item in argv)


def main() -> None:
    argv = sys.argv[1:]
    if not _has_resume(argv):
        argv = ["--resume-from", str(checkpoint_path("stage2", _experiment_name(argv))), *argv]
    run_training_stage(
        stage_name="stage3",
        enable_key_sensitivity=True,
        enable_lyapunov=True,
        default_epochs=TrainConfig().epochs_stage3,
        argv=argv,
    )


if __name__ == "__main__":
    main()

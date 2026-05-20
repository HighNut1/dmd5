import os
os.environ["OMP_NUM_THREADS"] = "1"

import argparse
import sys
from pathlib import Path

CURRENT_DIR = Path(__file__).resolve().parent
BIO_ROOT = CURRENT_DIR.parent
sys.path.append(str(CURRENT_DIR))

from stage_margin_decorr_test import main as eval_main


DEFAULT_MODEL_WEIGHTS = BIO_ROOT / "checkpoints" / "stage_margin_decorr" / "stage_margin_decorr_v2_best.pth"
DEFAULT_TEST_DIR = BIO_ROOT / "data" / "processed" / "FVC2004core" / "test"
DEFAULT_RESULT_DIR = BIO_ROOT / "results" / "stage_margin_decorr_v2_eval"


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate stage+margin+decorrelation v2 checkpoint.")
    parser.add_argument("--model-weights", type=Path, default=DEFAULT_MODEL_WEIGHTS)
    parser.add_argument("--test-dir", type=Path, default=DEFAULT_TEST_DIR)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULT_DIR)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    eval_main(
        model_weights=args.model_weights,
        test_dir=args.test_dir,
        result_dir=args.results_dir,
    )

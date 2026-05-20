from __future__ import annotations

import sys
from pathlib import Path


CURRENT_DIR = Path(__file__).resolve().parent
NEW2_DIR = CURRENT_DIR.parent
BIO_ROOT = NEW2_DIR.parent
if str(NEW2_DIR) not in sys.path:
    sys.path.append(str(NEW2_DIR))

import config
from eval_utils import build_eval_argparser, run_test_evaluation
from model import build_model


DEFAULT_WEIGHTS = config.CHECKPOINT_DIR / f"{config.EXPERIMENT_NAME}_best.pth"
DEFAULT_TEST_DIR = BIO_ROOT / "data" / "processed" / "FVC2004core" / "test"


def parse_args():
    parser = build_eval_argparser(
        "Evaluate the dual_resnet_interact checkpoint.",
        default_weights=DEFAULT_WEIGHTS,
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = run_test_evaluation(
        args=args,
        build_model=build_model,
        default_test_dir=DEFAULT_TEST_DIR,
        default_results_dir=config.RESULT_DIR,
        scheme_name=config.EXPERIMENT_NAME,
    )
    print(f"[test] EER={summary['raw_hash']['eer']:.4%}")
    print(f"[test] AUC={summary['raw_hash']['auc']:.6f}")


if __name__ == "__main__":
    main()

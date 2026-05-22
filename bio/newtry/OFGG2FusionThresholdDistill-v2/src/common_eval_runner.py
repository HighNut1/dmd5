from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

from . import BIO_ROOT, RESULTS_DIR, write_json
from .embedding_exporter import inspect_embedding_inputs


COMMON_EVALUATOR = BIO_ROOT / "newtry/common/evaluate_embeddings.py"


def planned_eval_dir(candidate_name: str) -> Path:
    return RESULTS_DIR / f"{candidate_name}_100seed"


def run_evaluator_scaffold(candidate_name: str = "candidate_placeholder") -> dict[str, Any]:
    embedding_report = inspect_embedding_inputs(candidate_name)
    report = {
        **embedding_report,
        "common_evaluator_path": str(COMMON_EVALUATOR),
        "common_evaluator_readable": COMMON_EVALUATOR.exists() and COMMON_EVALUATOR.is_file(),
        "future_eval_dir": str(planned_eval_dir(candidate_name)),
        "v2_results_dir_exists": RESULTS_DIR.exists(),
        "full_100seed_eval_run": False,
        "no_full_eval_run": True,
        "final_test_used_for_training": False,
    }
    write_json(RESULTS_DIR / "evaluator_scaffold_report.json", report)
    return report


def load_common_evaluator() -> Any:
    spec = importlib.util.spec_from_file_location("v2_common_evaluate_embeddings", COMMON_EVALUATOR)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load common evaluator from {COMMON_EVALUATOR}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_common_eval(train_npz: Path, test_npz: Path, output_dir: Path, *, num_seeds: int = 100) -> dict[str, Any]:
    module = load_common_evaluator()
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = module.evaluate_embeddings(Path(train_npz), Path(test_npz), Path(output_dir), num_seeds=int(num_seeds))
    write_json(output_dir / "eval_summary.json", summary)
    return json.loads(json.dumps(summary, default=str))

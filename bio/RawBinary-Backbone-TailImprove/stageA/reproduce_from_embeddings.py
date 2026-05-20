from __future__ import annotations

from pathlib import Path
from typing import Any

from embedding_loader import build_input_resource_audit, load_embedding_npz
from eval_d4_stageA import run_d4_eval
from eval_full1024 import run_full1024_eval
from safety_utils import RESULTS_DIR, load_stage_config, write_json


def run_reproduction(config: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = config or load_stage_config()
    paths = cfg["input_paths"]
    targets = cfg["target_metrics"]
    tolerances = cfg["tolerances"]

    train_split = load_embedding_npz(paths["train_embedding_path"], "train")
    test_split = load_embedding_npz(paths["test_embedding_path"], "test")
    input_audit = build_input_resource_audit(train_split, test_split)
    write_json(Path(RESULTS_DIR) / "input_resource_audit.json", input_audit)

    warnings = list(input_audit["warnings"])
    full1024_eval = None
    d4_eval = None

    if input_audit["stageA_valid"]:
        full1024_eval = run_full1024_eval(
            train_split,
            test_split,
            results_dir=RESULTS_DIR,
            full1024_target=float(targets["full1024_gate_eer"]),
            full1024_tolerance=float(tolerances["full1024_eer_tolerance"]),
            allpairs_target=float(targets["allpairs_full1024_eer"]),
            allpairs_tolerance=float(tolerances["allpairs_eer_tolerance"]),
        )
        d4_eval = run_d4_eval(
            train_split,
            test_split,
            full1024_eval["train_bit_arrays"],
            full1024_eval["test_bits"],
            results_dir=RESULTS_DIR,
            final_d4_config_json=paths.get("final_d4_config_json"),
            final_d4_results_json=paths.get("final_d4_results_json"),
            final_d4_selected_bits_audit_csv=paths.get("final_d4_selected_bits_audit_csv"),
        )
    else:
        warnings.append("embedding loading failed; evaluation loop not executed")

    reproduction_flags = {
        "embedding_loaded": bool(input_audit["stageA_valid"]),
        "full1024_reproduced": bool(full1024_eval and full1024_eval["gate_row"]["reproduced"]),
        "allpairs_reproduced": bool(full1024_eval and full1024_eval["allpairs_row"]["reproduced"]),
        "frozen_d4_reproduced": bool(d4_eval and d4_eval["frozen_row"].get("reproduced")),
        "recomputed_d4_available": bool(d4_eval and d4_eval["recomputed_row"]["status"] == "ok"),
    }
    summary = {
        "input_embeddings": {
            "train_embedding_path": train_split.path,
            "test_embedding_path": test_split.path,
            "train_sha256": train_split.sha256,
            "test_sha256": test_split.sha256,
        },
        "target_metrics": targets,
        "observed_full1024": None if full1024_eval is None else full1024_eval["gate_row"],
        "observed_allpairs": None if full1024_eval is None else full1024_eval["allpairs_row"],
        "observed_frozen_d4": None if d4_eval is None else d4_eval["frozen_row"],
        "observed_recomputed_d4": None if d4_eval is None else d4_eval["recomputed_row"],
        "reproduction_flags": reproduction_flags,
        "warnings": warnings,
    }
    write_json(Path(RESULTS_DIR) / "baseline_reproduction_summary.json", summary)
    return {
        "config": cfg,
        "train_split": train_split,
        "test_split": test_split,
        "input_audit": input_audit,
        "full1024_eval": full1024_eval,
        "d4_eval": d4_eval,
        "baseline_summary": summary,
    }


def main() -> None:
    run_reproduction()


if __name__ == "__main__":
    main()

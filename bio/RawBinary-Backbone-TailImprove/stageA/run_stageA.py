from __future__ import annotations

from pathlib import Path
from typing import Any

from inspect_training_resources import run_training_resource_audit
from reproduce_from_embeddings import run_reproduction
from safety_utils import MODE_LINE, RESULTS_DIR, ensure_stage_dirs, list_stage_files, load_stage_config, remove_local_pycache, set_no_bytecode
from summarize_stageA import build_stageA_outputs
from train_smoke_original_loss import run_train_smoke


def _print_terminal_summary(
    reproduction_payload: dict[str, Any],
    training_audit: dict[str, Any],
    smoke_report: dict[str, Any],
    summary_payload: dict[str, Any],
) -> None:
    input_audit = reproduction_payload["input_audit"]
    gate_row = (reproduction_payload["full1024_eval"] or {}).get("gate_row", {})
    allpairs_row = (reproduction_payload["full1024_eval"] or {}).get("allpairs_row", {})
    frozen_row = (reproduction_payload["d4_eval"] or {}).get("frozen_row", {})
    recomputed_row = (reproduction_payload["d4_eval"] or {}).get("recomputed_row", {})
    flags = summary_payload["decision_flags"]

    print(MODE_LINE)
    print("\n新增文件列表:")
    for path in list_stage_files():
        print(f"- {path}")

    print(
        f"\ntrain/test samples/users/dim: "
        f"{input_audit.get('train_num_samples')}/{input_audit.get('test_num_samples')} | "
        f"{input_audit.get('train_num_users')}/{input_audit.get('test_num_users')} | "
        f"{input_audit.get('embedding_dim')}"
    )
    print(
        "full1024 gate observed/target/reproduced: "
        f"{gate_row.get('eer')} / {gate_row.get('target_eer')} / {gate_row.get('reproduced')}"
    )
    print(
        "all-pairs EER observed/target/reproduced: "
        f"{allpairs_row.get('eer')} / {allpairs_row.get('target_eer')} / {allpairs_row.get('reproduced')}"
    )
    print(f"overlap_proxy: {allpairs_row.get('overlap_proxy')}")
    print(
        "frozen D4 observed/target/reproduced: "
        f"{frozen_row.get('large_100_stolen_key_eer')} / {frozen_row.get('large_100_stolen_key_eer_target')} / {frozen_row.get('reproduced')}"
    )
    print(f"recomputed D4 result: {recomputed_row.get('large_100_stolen_key_eer')}")
    print(f"unknown-key EER: {frozen_row.get('unknown_key_eer')}")
    print(f"revocation: {frozen_row.get('revocation')}")
    print(f"training_resources_found: {training_audit.get('training_resources_found')}")
    print(f"train_smoke_status: {smoke_report.get('train_smoke_status')}")
    print(f"stageB_ready: {flags.get('stageB_ready')}")
    conclusion = "Stage A passed and Stage B can start." if flags.get("stageB_ready") else "Stage A did not fully clear Stage B readiness."
    print(f"结论: {conclusion}")


def main() -> None:
    set_no_bytecode()
    ensure_stage_dirs()
    config = load_stage_config()
    print(MODE_LINE, flush=True)

    reproduction_payload = run_reproduction(config)
    training_audit = run_training_resource_audit(config)
    smoke_report = run_train_smoke(config, training_audit)
    summary_payload = build_stageA_outputs(reproduction_payload, training_audit, smoke_report)

    removed = remove_local_pycache()
    if removed:
        print(f"removed local __pycache__: {removed}")

    _print_terminal_summary(reproduction_payload, training_audit, smoke_report, summary_payload)


if __name__ == "__main__":
    main()

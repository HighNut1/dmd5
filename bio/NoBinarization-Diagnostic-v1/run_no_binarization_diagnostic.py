from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

from src.checkpoint_exporter import export_missing_embeddings_if_needed
from src.compare_methods import compare_methods
from src.embedding_loader import load_all_embeddings
from src.eval_confidence_weighted import write_weighted_hamming_sweep
from src.eval_final_d4_selected import write_selected_dim_eval
from src.eval_soft_ctm import write_soft_ctm_sweep
from src.eval_ternary_ctm import write_ternary_ctm_sweep
from src.eval_verification import evaluate_all_representations
from src.reporting import build_report, write_json, write_security_scope_note
from src.representation_builder import build_representation_specs, write_representation_inventory
from src.resource_audit import run_resource_audit


def load_config(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def prepare_outputs(root: Path) -> None:
    for name in ["cache", "results", "reports"]:
        path = root / name
        if path.exists():
            shutil.rmtree(path)
        path.mkdir(parents=True, exist_ok=True)


def invalid_report(config: dict[str, Any], reason: str, resource: dict[str, Any] | None = None) -> None:
    root = Path(config["experiment_root"])
    payload = {
        "actually_trained": False,
        "actually_evaluated": False,
        "invalid_report": True,
        "deploy_candidate": False,
        "stop_reason": reason,
        "resource_audit": resource or {},
    }
    write_json(root / "results" / "no_binarization_decision_report.json", payload)
    write_json(root / "results" / "security_scope_note.json", {"deploy_candidate": False, "security_eval_mode": "not_evaluated", "notes": [reason]})
    (root / "reports" / "no_binarization_diagnostic_report.md").write_text(f"# NoBinarization-Diagnostic-v1 Report\n\nInvalid report: {reason}\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/no_binarization_default.json")
    args = parser.parse_args()
    config = load_config(Path(args.config))
    root = Path(config["experiment_root"])
    prepare_outputs(root)

    print("[NoBin] resource audit")
    resource = run_resource_audit(config)
    if not resource.get("gate_passed"):
        invalid_report(config, "Input resource gate failed.", resource)
        return

    export_info = export_missing_embeddings_if_needed(config)
    write_json(root / "results" / "checkpoint_exporter_trace.json", export_info)

    print("[NoBin] load embeddings")
    embeddings = load_all_embeddings(config)
    if not embeddings:
        invalid_report(config, "All embeddings were unavailable or invalid.", resource)
        return

    selected_available = bool(resource.get("final_d4_selected_resources_available"))
    print(f"[NoBin] build representations for {len(embeddings)} embeddings; selected={selected_available}")
    specs = build_representation_specs(config, embeddings, selected_available=selected_available)

    print(f"[NoBin] evaluate {len(specs)} representations")
    verification_rows = evaluate_all_representations(config, embeddings, specs)
    write_representation_inventory(config, specs)

    print("[NoBin] write diagnostic sweeps")
    selected_rows = write_selected_dim_eval(config, verification_rows, selected_available=selected_available)
    write_soft_ctm_sweep(config, verification_rows)
    write_ternary_ctm_sweep(config, verification_rows)
    write_weighted_hamming_sweep(config, verification_rows)

    print("[NoBin] compare methods and report")
    decision = compare_methods(config, verification_rows, resource)
    security_note = write_security_scope_note(config)
    build_report(config, embeddings, verification_rows, selected_rows, decision, security_note, resource)
    print("[NoBin] done")


if __name__ == "__main__":
    main()

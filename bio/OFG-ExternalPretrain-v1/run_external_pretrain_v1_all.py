from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.datahub_loader import run_dataloader_smoke_test
from src.drift_guardrails import evaluate_drift
from src.eval_frozen_d4 import evaluate_frozen_d4
from src.eval_full1024 import evaluate_full1024
from src.eval_unknown_revocation import evaluate_security
from src.export_embeddings import export_split_embeddings
from src.fa_fr_analysis import append_fa_fr_summary
from src.label_remap import build_label_remaps
from src.model_loader import (
    group_architecture,
    initialize_finetune_from_external,
    initialize_from_r0,
    loader_mode_for_group,
    torch_load,
    write_initialization_audit,
)
from src.reporting import append_checkpoint_trace, append_prior_diagnostic, average_diagnostics, finalize_reports, write_json
from src.resource_audit import run_resource_audit
from src.train_external import train_external_pretrain
from src.train_finetune import train_finetune


G1 = "G1_RGB_External_Pretrain"
G2 = "G2_RGB_External_Pretrain_FVC2004_Finetune"
G3 = "G3_OFG_Multichannel_External_Pretrain_FVC2004_Finetune"
G4 = "G4_OFG_Dualstream_External_Pretrain_FVC2004_Finetune"


def load_config(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def prepare_runtime_outputs(root: Path) -> None:
    for name in ["checkpoints", "embeddings", "cache", "results", "reports"]:
        path = root / name
        if path.exists():
            shutil.rmtree(path)
        path.mkdir(parents=True, exist_ok=True)
    (root / "checkpoints" / "external_pretrain").mkdir(parents=True, exist_ok=True)
    (root / "checkpoints" / "fvc2004_finetune").mkdir(parents=True, exist_ok=True)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device(config: dict[str, Any]) -> torch.device:
    requested = str(config.get("device", "cuda")).lower()
    if requested == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def evaluate_checkpoint(
    group: str,
    checkpoint_tag: str,
    model: torch.nn.Module,
    config: dict[str, Any],
    fvc_label_map: dict[str, int],
    device: torch.device,
    baseline_test_npz: Path | None,
    checkpoint_path: str | None = None,
) -> tuple[dict[str, Any], Path]:
    mode = loader_mode_for_group(group)
    train_npz, _train_export = export_split_embeddings(
        group,
        checkpoint_tag,
        model,
        config,
        fvc_label_map,
        device,
        "train",
        config["fvc2004_train_manifest"],
        mode,
    )
    test_npz, test_export = export_split_embeddings(
        group,
        checkpoint_tag,
        model,
        config,
        fvc_label_map,
        device,
        "test",
        config["fvc2004_test_manifest"],
        mode,
    )
    full = evaluate_full1024(group, checkpoint_tag, test_npz, config)
    d4 = evaluate_frozen_d4(group, checkpoint_tag, test_npz, config, baseline_npz=baseline_test_npz)
    security = evaluate_security(group, checkpoint_tag, config)
    if baseline_test_npz is None:
        drift = evaluate_drift(group, checkpoint_tag, test_npz, test_npz, config)
    else:
        drift = evaluate_drift(group, checkpoint_tag, test_npz, baseline_test_npz, config)
    append_fa_fr_summary(config, d4)
    diag = average_diagnostics(test_export.get("diagnostics", []))
    append_prior_diagnostic(config, group, checkpoint_tag, diag)
    trace = {
        "group": group,
        "checkpoint_tag": checkpoint_tag,
        "checkpoint_path": checkpoint_path or "",
        "architecture": group_architecture(group),
        "train_embeddings": str(train_npz),
        "test_embeddings": str(test_npz),
        "full1024_eer": full.get("EER"),
        "full1024_auc": full.get("AUC"),
        "frozen_d4_eer": d4.get("frozen_d4_eer"),
        "frozen_d4_auc": d4.get("AUC"),
        "allpairs_eer": full.get("allpairs_eer"),
        "allpairs_auc": full.get("allpairs_auc"),
        "overlap_proxy": full.get("overlap_proxy"),
        "corrected_FA_count": d4.get("corrected_FA_count"),
        "new_FA_count": d4.get("new_FA_count"),
        "corrected_FR_count": d4.get("corrected_FR_count"),
        "new_FR_count": d4.get("new_FR_count"),
        "bit_flip_vs_R0": drift.get("bit_flip_vs_R0"),
        "selected_bit_flip_vs_R0": drift.get("selected_bit_flip_vs_R0"),
        "z_cosine_vs_R0": drift.get("z_cosine_vs_R0"),
        "near_zero_ratio": drift.get("near_zero_ratio"),
        "selected_near_zero_ratio": drift.get("selected_near_zero_ratio"),
        "bit_balance": drift.get("bit_balance"),
        "selected_bit_balance": drift.get("selected_bit_balance"),
        "security_eval_mode": security.get("security_eval_mode"),
        "unknown_key_eer": security.get("unknown_key_eer"),
        "revocation": security.get("revocation"),
        **diag,
    }
    return append_checkpoint_trace(config, trace), test_npz


def run_rgb_external(config: dict[str, Any], external_map: dict[str, int], device: torch.device, init_audits: list[dict[str, Any]]) -> dict[str, Any]:
    model, audit = initialize_from_r0(G1, config, num_classes=len(external_map), load_classifier=False)
    model.to(device)
    init_audits.append(audit)
    return train_external_pretrain(G1, model, config, external_map, device)


def run_external_then_finetune(
    group: str,
    config: dict[str, Any],
    external_map: dict[str, int],
    fvc_map: dict[str, int],
    device: torch.device,
    init_audits: list[dict[str, Any]],
    traces: list[dict[str, Any]],
    baseline_test_npz: Path,
    external_checkpoint: Path | None = None,
) -> dict[str, Any] | None:
    external_result = None
    if external_checkpoint is None:
        model, audit = initialize_from_r0(group, config, num_classes=len(external_map), load_classifier=False)
        model.to(device)
        init_audits.append(audit)
        external_result = train_external_pretrain(group, model, config, external_map, device)
        external_checkpoint = Path(external_result["best_checkpoint_path"])
    finetune_model, ft_audit = initialize_finetune_from_external(group, config, Path(external_checkpoint), len(fvc_map), device)
    init_audits.append(ft_audit)
    curves = train_finetune(group, finetune_model, config, fvc_map, device)
    for curve in curves:
        ckpt_path = Path(curve["checkpoint_path"])
        payload = torch_load(ckpt_path, map_location=device)
        finetune_model.load_state_dict(payload["model_state_dict"], strict=True)
        trace, _ = evaluate_checkpoint(group, str(curve["checkpoint_tag"]), finetune_model, config, fvc_map, device, baseline_test_npz, checkpoint_path=str(ckpt_path))
        traces.append(trace)
    return external_result


def write_gate_failed(root: Path, payload: dict[str, Any], report_name: str = "external_pretrain_v1_final_report.md") -> None:
    write_json(root / "results" / "external_pretrain_v1_decision_report.json", payload)
    write_json(root / "results" / "best_external_pretrain_candidate.json", payload)
    (root / "reports" / report_name).write_text("# OFG-ExternalPretrain-v1 Final Report\n\nInput gate failed; experiment stopped.\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/external_pretrain_v1_default.json")
    args = parser.parse_args()
    config = load_config(Path(args.config))
    root = Path(config["experiment_root"])
    prepare_runtime_outputs(root)
    set_seed(int(config.get("seed", 0)))
    device = choose_device(config)

    resource = run_resource_audit(config)
    if not resource.get("gate_passed"):
        write_gate_failed(
            root,
            {
                "actually_trained": False,
                "actually_evaluated": False,
                "r0_replay_valid": False,
                "gate_failed": True,
                "gate_reasons": resource.get("gate_reasons", []),
                "stop_reason": "Input resource gate failed.",
            },
        )
        return

    remaps = build_label_remaps(config)
    external_map = remaps["external_mapping"]
    fvc_map = remaps["fvc2004_mapping"]
    smoke = run_dataloader_smoke_test(config, external_map, fvc_map)
    if not remaps["audit"].get("gate_passed") or not smoke.get("passed"):
        write_gate_failed(
            root,
            {
                "actually_trained": False,
                "actually_evaluated": False,
                "r0_replay_valid": False,
                "gate_failed": True,
                "label_gate_passed": remaps["audit"].get("gate_passed"),
                "dataloader_smoke_passed": smoke.get("passed"),
                "stop_reason": "Label remap or dataloader smoke gate failed.",
            },
        )
        return

    groups = list(config.get("groups", []))
    traces: list[dict[str, Any]] = []
    init_audits: list[dict[str, Any]] = []
    external_runs: dict[str, Any] = {}

    r0_model, r0_audit = initialize_from_r0("G0_R0_DataHub_Replay", config, num_classes=0, load_classifier=True)
    r0_model.to(device)
    init_audits.append(r0_audit)
    r0_trace, baseline_test_npz = evaluate_checkpoint("G0_R0_DataHub_Replay", "r0_replay", r0_model, config, fvc_map, device, None, checkpoint_path=config["r0_checkpoint"])
    traces.append(r0_trace)

    if G1 in groups or G2 in groups:
        external_runs[G1] = run_rgb_external(config, external_map, device, init_audits)

    if G2 in groups:
        external_checkpoint = Path(external_runs[G1]["best_checkpoint_path"])
        run_external_then_finetune(G2, config, external_map, fvc_map, device, init_audits, traces, baseline_test_npz, external_checkpoint=external_checkpoint)

    if G3 in groups:
        result = run_external_then_finetune(G3, config, external_map, fvc_map, device, init_audits, traces, baseline_test_npz)
        if result is not None:
            external_runs[G3] = result

    if G4 in groups:
        result = run_external_then_finetune(G4, config, external_map, fvc_map, device, init_audits, traces, baseline_test_npz)
        if result is not None:
            external_runs[G4] = result

    write_initialization_audit(config, init_audits)
    finalize_reports(config, traces, {"resource": resource, "label": remaps["audit"], "smoke": smoke}, external_runs)


if __name__ == "__main__":
    main()

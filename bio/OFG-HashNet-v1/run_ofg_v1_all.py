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
from src.label_remap import build_label_remap
from src.model_loader import initialize_model, write_initialization_audit
from src.reporting import append_checkpoint_trace, append_prior_diagnostic, average_diagnostics, finalize_reports, write_json
from src.resource_audit import run_resource_audit
from src.train_ofg import train_group


def load_config(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def prepare_outputs(root: Path) -> None:
    for name in ["checkpoints", "embeddings", "cache", "results", "reports"]:
        path = root / name
        if path.exists():
            shutil.rmtree(path)
        path.mkdir(parents=True, exist_ok=True)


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


def mode_for_group(group: str) -> str:
    return "rgb" if group in {"G0_R0_replay", "G1_RGB_train_control"} else "ofg"


def evaluate_checkpoint(
    group: str,
    checkpoint_tag: str,
    model: torch.nn.Module,
    config: dict[str, Any],
    label_map: dict[str, int],
    device: torch.device,
    baseline_test_npz: Path | None,
) -> tuple[dict[str, Any], Path]:
    mode = mode_for_group(group)
    train_npz, _train_export = export_split_embeddings(group, checkpoint_tag, model, config, label_map, device, "train", config["train_manifest"], mode)
    test_npz, test_export = export_split_embeddings(group, checkpoint_tag, model, config, label_map, device, "test", config["test_manifest"], mode)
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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/ofg_v1_default.json")
    args = parser.parse_args()
    config = load_config(Path(args.config))
    root = Path(config["experiment_root"])
    prepare_outputs(root)
    set_seed(int(config.get("seed", 0)))
    device = choose_device(config)

    resource = run_resource_audit(config)
    if not resource.get("gate_passed"):
        payload = {
            "actually_trained": False,
            "actually_evaluated": False,
            "r0_replay_valid": False,
            "gate_failed": True,
            "gate_reasons": resource.get("gate_reasons", []),
            "stop_reason": "Input resource gate failed.",
        }
        write_json(root / "results" / "ofg_v1_decision_report.json", payload)
        write_json(root / "results" / "best_ofg_v1_candidate.json", payload)
        (root / "reports" / "ofg_v1_final_report.md").write_text("# OFG-HashNet-v1 Clean Ablation\n\nInput resource gate failed.\n", encoding="utf-8")
        return

    remap = build_label_remap(config)
    label_map = remap["mapping"]
    smoke = run_dataloader_smoke_test(config, label_map)
    if not remap["audit"].get("gate_passed") or not smoke.get("passed"):
        payload = {
            "actually_trained": False,
            "actually_evaluated": False,
            "r0_replay_valid": False,
            "gate_failed": True,
            "label_gate_passed": remap["audit"].get("gate_passed"),
            "dataloader_smoke_passed": smoke.get("passed"),
            "stop_reason": "Label remap or dataloader smoke gate failed.",
        }
        write_json(root / "results" / "ofg_v1_decision_report.json", payload)
        write_json(root / "results" / "best_ofg_v1_candidate.json", payload)
        return

    traces: list[dict[str, Any]] = []
    init_audits: list[dict[str, Any]] = []
    baseline_test_npz: Path | None = None
    for group in config["groups"]:
        model, init_audit = initialize_model(group, config, num_train_classes=remap["audit"]["num_train_classes"])
        model.to(device)
        init_audits.append(init_audit)
        if group == "G0_R0_replay":
            trace, baseline_test_npz = evaluate_checkpoint(group, "r0_replay", model, config, label_map, device, baseline_test_npz=None)
            traces.append(trace)
            continue

        curves = train_group(group, model, config, label_map, device)
        if not curves:
            continue
        # Default config has one epoch. For multi-epoch configs, reload each saved checkpoint before evaluating it.
        for curve in curves:
            tag = str(curve["checkpoint_tag"])
            ckpt_path = root / "checkpoints" / group / f"{tag}.pth"
            payload = torch.load(ckpt_path, map_location=device)
            model.load_state_dict(payload["model_state_dict"], strict=True)
            trace, _test_npz = evaluate_checkpoint(group, tag, model, config, label_map, device, baseline_test_npz=baseline_test_npz)
            traces.append(trace)
    write_initialization_audit(config, init_audits)
    finalize_reports(config, traces, {"resource": resource, "label": remap["audit"], "smoke": smoke})


if __name__ == "__main__":
    main()


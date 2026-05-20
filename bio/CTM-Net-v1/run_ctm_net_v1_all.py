#!/usr/bin/env python3
"""CTM-Net-v1 orchestration entrypoint.

This entrypoint supports resource audit and dummy-only smoke tests. It does
not run formal training or metric evaluation in Phase 2.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

from src.reporting import write_json_report
from src.resource_audit import run_resource_audit


def load_config(config_path: Path) -> Dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as f:
        config = json.load(f)
    config["_config_path"] = str(config_path.resolve())
    return config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run CTM-Net-v1 stages.")
    parser.add_argument(
        "--config",
        required=True,
        type=Path,
        help="Path to a CTM-Net-v1 JSON config.",
    )
    parser.add_argument(
        "--stage",
        required=True,
        choices=[
            "audit",
            "smoke",
            "r0_replay",
            "train_e1_quick",
            "train_e1_e2",
            "train_e3_rab",
            "summarize",
        ],
        help="Stage to run.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config_path = args.config
    if not config_path.is_absolute():
        config_path = Path.cwd() / config_path
    config = load_config(config_path)

    if args.stage == "audit":
        report_path = run_resource_audit(config)
        print(f"CTM-Net-v1 audit report written: {report_path}")
        return
    if args.stage == "smoke":
        report_path = run_phase2_smoke(config)
        print(f"CTM-Net-v1 Phase 2 smoke report written: {report_path}")
        return
    if args.stage == "r0_replay":
        report_path = run_r0_replay(config)
        print(f"CTM-Net-v1 R0 replay report written: {report_path}")
        return
    if args.stage == "train_e1_quick":
        from src.train_ctm_net import run_train_e1_quick

        report_path = run_train_e1_quick(config)
        print(f"CTM-Net-v1 E1 quick training report written: {report_path}")
        return
    if args.stage == "train_e1_e2":
        from src.train_ctm_net import run_train_e1_e2

        report_path = run_train_e1_e2(config)
        print(f"CTM-Net-v1 E1/E2 training report written: {report_path}")
        return
    if args.stage == "train_e3_rab":
        from src.train_ctm_net import run_train_e3_rab

        report_path = run_train_e3_rab(config)
        print(f"CTM-Net-v1 E3 RAB training report written: {report_path}")
        return
    if args.stage == "summarize":
        from src.train_ctm_net import run_summarize

        report_path = run_summarize(config)
        print(f"CTM-Net-v1 summary report written: {report_path}")
        return

    raise ValueError(f"Unsupported stage: {args.stage}")


def run_phase2_smoke(config: Dict[str, Any]) -> Path:
    """Run a dummy-only smoke test for Phase 2 components."""

    import torch

    from src.ctm_losses import CTMNativeLoss
    from src.ctm_native_head import build_hash_head
    from src.ctm_selector import (
        build_selector,
        deterministic_probe_logits_from_reference,
        load_selected_bits_from_audit,
    )
    from src.pair_sampler import CTMPairSampler

    write_root = Path(config["write_root"]).resolve()
    output_path = write_root / "results" / "phase2_smoke_test.json"
    smoke_cfg = config.get("smoke", {})
    selector_cfg = config.get("selector", {})
    seed = int(smoke_cfg.get("seed", 123))
    torch.manual_seed(seed)

    batch_size = int(smoke_cfg.get("batch_size", 8))
    feature_dim = int(smoke_cfg.get("feature_dim", 512))
    beta = float(smoke_cfg.get("beta", 2.0))
    labels = torch.tensor([0, 0, 1, 1, 2, 2, 3, 4][:batch_size], dtype=torch.long)
    if labels.numel() < batch_size:
        labels = torch.arange(batch_size, dtype=torch.long) % 5
    dummy_features = torch.randn(batch_size, feature_dim)

    selected_bits_source = Path(selector_cfg.get("selected_bits_source", write_root / "results" / "input_resource_audit.json"))
    selected_bits = load_selected_bits_from_audit(selected_bits_source)
    fallback_log = []
    if not selected_bits:
        selected_bits = list(range(int(selector_cfg.get("top_k", 768))))
        fallback_log.append(
            "Final-D4 selected bits were unavailable for smoke; used deterministic range only for dummy selector wiring."
        )

    h0 = build_hash_head(config.get("head", {}).get("h0", {}))
    h1 = build_hash_head(config.get("head", {}).get("h1", {}))
    h0_out = h0(dummy_features, beta=beta)
    h1_out = h1(dummy_features, beta=beta)

    s0 = build_selector(
        {
            "selector_type": "fixed_final_d4_selector",
            "hash_bits": int(selector_cfg.get("hash_bits", 1024)),
            "top_k": int(selector_cfg.get("top_k", len(selected_bits))),
        },
        selected_indices=selected_bits,
    )
    s0_out = s0(h1_out["soft_binary"], h1_out["hard_binary"])

    s1_top_k = int(selector_cfg.get("smoke_top_k", 128))
    s1_logits = deterministic_probe_logits_from_reference(
        selected_bits,
        hash_bits=int(selector_cfg.get("hash_bits", 1024)),
    )
    s1 = build_selector(
        {
            "selector_type": "soft_ctm_selector_probe",
            "hash_bits": int(selector_cfg.get("hash_bits", 1024)),
            "top_k": s1_top_k,
            "temperature": float(selector_cfg.get("temperature", 1.0)),
            "ste_topk": bool(selector_cfg.get("ste_topk", True)),
        },
        init_logits=s1_logits,
    )
    s1.train()
    s1_out = s1(h1_out["soft_binary"], h1_out["hard_binary"], reference_mask=s0_out["selected_mask"])

    sampler = CTMPairSampler(config.get("pair_sampler", {}))
    pair_batch = sampler.sample_pairs(
        labels=labels,
        batch_size=int(smoke_cfg.get("pair_batch_size", 12)),
        embeddings=h1_out["soft_binary"].detach(),
        hardpair_bank={"available": False, "source": None, "buckets": {}},
    )
    triplet_batch = sampler.sample_triplets(labels=labels, batch_size=4)

    criterion = CTMNativeLoss(config.get("loss", {}))
    loss_s0 = criterion(h1_out, labels=labels, selector_outputs=s0_out, pair_batch=pair_batch)
    loss_s1 = criterion(h1_out, labels=labels, selector_outputs=s1_out, pair_batch=pair_batch)

    checks = {
        "h0_forward": _shape_checks(
            h0_out,
            expected_bits=int(config.get("model", {}).get("hash_bits", 1024)),
            expected_batch=batch_size,
        ),
        "h1_forward": _shape_checks(
            h1_out,
            expected_bits=int(config.get("model", {}).get("hash_bits", 1024)),
            expected_batch=batch_size,
        ),
        "s0_selector": {
            "selected_soft_shape": _shape(s0_out["selected_soft_binary"]),
            "selected_hard_shape": _shape(s0_out["selected_hard_binary"]),
            "selected_count": int(s0_out["selected_indices"].numel()),
            "mask_overlap_stats": s0_out["mask_overlap_stats"],
        },
        "s1_selector_probe": {
            "selected_soft_shape": _shape(s1_out["selected_soft_binary"]),
            "selected_hard_shape": _shape(s1_out["selected_hard_binary"]),
            "selected_count": int(s1_out["selected_indices"].numel()),
            "mask_overlap_stats": s1_out["mask_overlap_stats"],
            "selection_is_deterministic": bool(s1_out["selection_is_deterministic"]),
        },
        "pair_sampler": {
            "pair_indices_shape": _shape(pair_batch["pair_indices"]),
            "pair_labels_shape": _shape(pair_batch["pair_labels"]),
            "pair_types_preview": pair_batch["pair_types"][:10],
            "counts_requested": pair_batch["counts_requested"],
            "counts_actual": pair_batch["counts_actual"],
            "fallback_log": pair_batch["fallback_log"],
            "empty_hardpair_bank_ok": True,
        },
        "triplet_sampler": {
            "triplet_indices_shape": _shape(triplet_batch["triplet_indices"]),
            "fallback_log": triplet_batch["fallback_log"],
        },
        "loss_s0": _loss_to_json(loss_s0),
        "loss_s1": _loss_to_json(loss_s1),
    }

    payload = {
        "source": "CTM-Net-v1 Phase 2 dummy smoke test",
        "checkpoint": None,
        "config_source": config.get("source"),
        "config_path": config.get("_config_path"),
        "dummy_only": True,
        "no_real_training": True,
        "no_real_eval": True,
        "real_training_steps": 0,
        "real_eval_pairs": 0,
        "implemented": [
            "H0 original_hash_head_replay",
            "H1 ctm_native_bank_head",
            "S0 fixed_final_d4_selector",
            "S1 soft_ctm_selector_probe",
            "CTMPairSampler mixed pair/triplet framework",
            "CTMNativeLoss component dictionary with skipped full1024 guard"
        ],
        "actually_trained": False,
        "actually_evaluated": False,
        "unavailable_or_fallback": [
            {
                "name": "full1024_guard",
                "value": None,
                "reason": "R0/reference full1024 pair distances are not part of dummy smoke input."
            }
        ],
        "fallback_log": fallback_log,
        "smoke_config": {
            "seed": seed,
            "batch_size": batch_size,
            "feature_dim": feature_dim,
            "beta": beta,
            "selected_bits_source": str(selected_bits_source),
        },
        "checks": checks,
    }
    return write_json_report(payload, output_path, write_root)


def run_r0_replay(config: Dict[str, Any]) -> Path:
    """Run no-training R0 replay baseline reproduction."""

    from src.drift_guardrails import evaluate_r0_guardrails
    from src.eval_frozen_d4 import evaluate_frozen_d4
    from src.eval_full1024 import evaluate_full1024
    from src.eval_unknown_revocation import evaluate_unknown_revocation
    from src.model_loader import export_r0_replay_embeddings

    write_root = Path(config["write_root"]).resolve()
    results_dir = write_root / "results"
    output_path = results_dir / "r0_replay_eval.json"
    fallback_log: list[str] = []
    unavailable_metrics: list[dict[str, Any]] = []

    embedding_meta = export_r0_replay_embeddings(config, fallback_log)
    checkpoint_used = embedding_meta.get("checkpoint_used")
    test_npz = Path(embedding_meta["test_export"]["path"])
    dataset_source = embedding_meta.get("dataset_source", {})

    full_row, full_unavailable = evaluate_full1024(
        embeddings_npz=test_npz,
        checkpoint=str(checkpoint_used),
        output_csv=results_dir / "full1024_eval.csv",
    )
    unavailable_metrics.extend(full_unavailable)

    frozen_row, frozen_unavailable, frozen_fallback = evaluate_frozen_d4(
        config=config,
        embeddings_npz=test_npz,
        checkpoint=str(checkpoint_used),
        output_csv=results_dir / "frozen_d4_eval.csv",
    )
    unavailable_metrics.extend(frozen_unavailable)
    fallback_log.extend(frozen_fallback)

    security_row, security_unavailable, security_fallback = evaluate_unknown_revocation(
        config=config,
        checkpoint=str(checkpoint_used),
        output_csv=results_dir / "unknown_revocation_eval.csv",
    )
    unavailable_metrics.extend(security_unavailable)
    fallback_log.extend(security_fallback)

    guardrail_row = evaluate_r0_guardrails(
        embeddings_npz=test_npz,
        selected_eval_row=frozen_row,
        checkpoint=str(checkpoint_used),
        output_csv=results_dir / "drift_guardrails.csv",
        near_zero_threshold=float(config.get("r0_replay", {}).get("near_zero_threshold", 0.05)),
    )

    baseline_eer = float(config.get("r0_replay", {}).get("baseline_eer", config.get("final_d4", {}).get("expected_stolen_key_eer", 0.07289326765188835)))
    r0_replay_eer = frozen_row.get("stolen_key_eer")
    abs_delta = None if r0_replay_eer is None else abs(float(r0_replay_eer) - baseline_eer)
    tolerance = float(config.get("r0_replay", {}).get("valid_abs_eer_tolerance", 0.002))
    r0_replay_valid = bool(abs_delta is not None and abs_delta <= tolerance)
    security_available = bool(security_row.get("security_eval_available"))
    evaluation_valid = bool(r0_replay_valid and security_available and full_row.get("EER") is not None)
    if r0_replay_eer is None:
        unavailable_metrics.append(
            {
                "metric": "r0_replay_eer",
                "value": None,
                "reason": "Frozen Final-D4 replay EER unavailable.",
            }
        )
    if not security_available:
        fallback_log.append("Security eval unavailable; deploy_candidate forced false.")

    payload = {
        "source": "CTM-Net-v1 Phase 3 R0 replay",
        "baseline_eer": baseline_eer,
        "r0_replay_eer": r0_replay_eer,
        "r0_replay_valid": r0_replay_valid,
        "abs_eer_delta": abs_delta,
        "valid_abs_eer_tolerance": tolerance,
        "checkpoint_used": checkpoint_used,
        "selected_mask_source": frozen_row.get("selected_mask_source"),
        "threshold_source": frozen_row.get("threshold_source"),
        "dataset_source": dataset_source,
        "security_eval_available": security_available,
        "unknown_key_eer": security_row.get("unknown_key_eer"),
        "revocation": security_row.get("revocation"),
        "cross_version_distance": security_row.get("cross_version_distance"),
        "evaluation_valid": evaluation_valid,
        "deploy_candidate": False,
        "invalid_candidate": not evaluation_valid,
        "no_training": True,
        "actually_trained": False,
        "actually_evaluated": True,
        "full1024_eval": full_row,
        "frozen_d4_eval": frozen_row,
        "unknown_revocation_eval": security_row,
        "drift_guardrails": guardrail_row,
        "embedding_meta": embedding_meta,
        "unavailable_metrics": unavailable_metrics,
        "fallback_log": fallback_log,
    }
    return write_json_report(_json_ready(payload), output_path, write_root)


def _shape(value: Any) -> Optional[list[int]]:
    if hasattr(value, "shape"):
        return [int(x) for x in value.shape]
    return None


def _shape_checks(output: Mapping[str, Any], expected_bits: int, expected_batch: int) -> Dict[str, Any]:
    soft_shape = _shape(output.get("soft_binary"))
    hard_shape = _shape(output.get("hard_binary"))
    z_shape = _shape(output.get("prebinary_logits"))
    return {
        "head_variant": output.get("head_variant"),
        "prebinary_shape": z_shape,
        "soft_binary_shape": soft_shape,
        "hard_binary_shape": hard_shape,
        "logits_shape": _shape(output.get("logits")),
        "bank_slices": output.get("bank_slices"),
        "passed": z_shape == [expected_batch, expected_bits]
        and soft_shape == [expected_batch, expected_bits]
        and hard_shape == [expected_batch, expected_bits],
    }


def _loss_to_json(loss_output: Mapping[str, Any]) -> Dict[str, Any]:
    return {
        "source": loss_output.get("source"),
        "total_loss": _maybe_float(loss_output.get("total_loss")),
        "components": {name: _maybe_float(value) for name, value in loss_output.get("components", {}).items()},
        "weighted_components": {
            name: _maybe_float(value) for name, value in loss_output.get("weighted_components", {}).items()
        },
        "component_weights": loss_output.get("component_weights"),
        "skipped": loss_output.get("skipped", []),
        "unavailable": loss_output.get("unavailable", []),
        "diagnostics": loss_output.get("diagnostics", {}),
    }


def _maybe_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    if hasattr(value, "detach"):
        return float(value.detach().cpu().item())
    return float(value)


def _json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if hasattr(value, "detach"):
        return _json_ready(value.detach().cpu().item())
    try:
        import numpy as np

        if isinstance(value, np.ndarray):
            return _json_ready(value.tolist())
        if isinstance(value, np.generic):
            return _json_ready(value.item())
    except Exception:
        pass
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            return None
    if isinstance(value, Path):
        return str(value)
    return value


if __name__ == "__main__":
    main()

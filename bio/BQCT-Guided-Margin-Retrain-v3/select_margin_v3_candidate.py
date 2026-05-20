from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from load_margin_v3_resources import RESULTS_DIR, parse_float, write_csv, write_json


SUMMARY_FIELDS = [
    "group_name",
    "seed",
    "checkpoint_tag",
    "batch_idx",
    "loss_config",
    "lr",
    "margin",
    "lambda_margin",
    "lambda_decorr",
    "full1024_gate_eer",
    "allpairs_eer",
    "overlap_proxy",
    "frozen_ctm_stolen_key_eer",
    "unknown_key_eer",
    "fixed_unknown_far",
    "revocation",
    "bit_flip_vs_R0",
    "z_cosine_mean_vs_R0",
    "high_conf_bit_flip_020",
    "near_zero_ratio_010",
    "selected_bit_near_zero_ratio_010",
    "selected_bit_quality_gap",
    "weighted_hamming_gap",
    "safe_feasible",
    "deploy_feasible",
    "bqct_role",
    "guardrail_failed_reasons",
    "candidate_status",
    "notes",
]

REPLICATION_FIELDS = [
    "group_name",
    "seed",
    "best_checkpoint_in_batch6_12",
    "deploy_candidate_available",
    "best_frozen_ctm_eer",
    "best_gate_eer",
    "best_allpairs_eer",
    "best_overlap",
    "best_unknown",
    "best_revocation",
    "best_bit_flip",
    "num_deploy_checkpoints",
    "num_safe_checkpoints",
    "stable_window_batches",
    "interpretation",
]

LOCAL_SWEEP_FIELDS = [
    "group_name",
    "lr",
    "lambda_margin",
    "lambda_decorr",
    "best_checkpoint",
    "best_role",
    "deploy_candidate_available",
    "best_frozen_ctm_eer",
    "best_gate_eer",
    "best_allpairs_eer",
    "best_overlap",
    "best_unknown",
    "best_revocation",
    "best_bit_flip",
    "interpretation",
]

GUARDRAIL_FIELDS = [
    "group_name",
    "checkpoint_tag",
    "batch_idx",
    "safe_feasible",
    "deploy_feasible",
    "bqct_role",
    "unknown_key_pass",
    "revocation_pass",
    "bit_flip_pass",
    "full1024_gate_pass",
    "allpairs_pass",
    "overlap_pass",
    "frozen_ctm_pass",
    "guardrail_failed_reasons",
]

ROLE_PRIORITY = {
    "stable_deploy_margin_candidate": 0,
    "deploy_margin_candidate": 1,
    "deploy_tie_candidate": 2,
    "safe_margin_quality_improvement": 3,
    "ctm_favorable_but_gate_failed": 4,
    "near_zero_only_not_candidate": 5,
    "not_candidate": 6,
    "unstable_margin_candidate": 7,
    "security_failed": 8,
}


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return bool(value)
    return str(value).strip().lower() == "true"


def _margin_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        row
        for row in rows
        if str(row.get("group_name")) not in {"R0_eval", "Z0_no_train_export"}
        and str(row.get("eval_status", "ok")) == "ok"
    ]


def _is_replication(row: dict[str, Any], config: dict[str, Any]) -> bool:
    prefix = str(config.get("stability", {}).get("replication_group_prefix", "V3_R_exact_replication"))
    return str(row.get("group_name", "")).startswith(prefix)


def _batch(row: dict[str, Any]) -> int:
    value = parse_float(row.get("batch_idx"))
    return int(value) if not math.isnan(value) else -1


def _guard(config: dict[str, Any], key: str) -> float:
    return float(config["guardrails"][key])


def _is_deploy_margin(row: dict[str, Any], config: dict[str, Any]) -> bool:
    return _as_bool(row.get("deploy_feasible")) and parse_float(row.get("frozen_ctm_stolen_key_eer")) < _guard(config, "main_ctm_stolen_key_eer") - 1e-12


def _is_near_deploy(row: dict[str, Any], config: dict[str, Any]) -> bool:
    stability = config.get("stability", {})
    if not _as_bool(row.get("safe_feasible")):
        return False
    if parse_float(row.get("frozen_ctm_stolen_key_eer")) > _guard(config, "main_ctm_stolen_key_eer"):
        return False
    checks = [
        ("full1024_gate_eer", "raw_full1024_gate_eer", float(stability.get("near_deploy_gate_slack", 0.0005))),
        ("allpairs_eer", "raw_allpairs_eer", float(stability.get("near_deploy_allpairs_slack", 0.0005))),
        ("overlap_proxy", "raw_overlap_proxy", float(stability.get("near_deploy_overlap_slack", 0.001))),
    ]
    return all(parse_float(row.get(metric)) <= _guard(config, guard_key) + slack for metric, guard_key, slack in checks)


def _group_rows(rows: list[dict[str, Any]], group_name: str) -> list[dict[str, Any]]:
    return [row for row in rows if str(row.get("group_name")) == str(group_name)]


def _best_sort_key(row: dict[str, Any]) -> tuple[Any, ...]:
    role = str(row.get("bqct_role", "not_candidate"))
    return (
        ROLE_PRIORITY.get(role, 9),
        -int(_as_bool(row.get("deploy_feasible"))),
        -int(_as_bool(row.get("safe_feasible"))),
        parse_float(row.get("full1024_gate_eer", math.inf)),
        parse_float(row.get("allpairs_eer", math.inf)),
        parse_float(row.get("overlap_proxy", math.inf)),
        parse_float(row.get("frozen_ctm_stolen_key_eer", math.inf)),
        parse_float(row.get("bit_flip_vs_R0", math.inf)),
        -parse_float(row.get("selected_bit_quality_gap", -math.inf)),
        -parse_float(row.get("weighted_hamming_gap", -math.inf)),
    )


def compute_stability(rows: list[dict[str, Any]], config: dict[str, Any]) -> dict[str, Any]:
    margin_rows = _margin_rows(rows)
    stability_cfg = config.get("stability", {})
    bmin = int(stability_cfg.get("batch_window_min", 6))
    bmax = int(stability_cfg.get("batch_window_max", 10))
    min_hits = int(stability_cfg.get("stable_window_min_hits", 2))
    replication_groups = sorted({str(row.get("group_name")) for row in margin_rows if _is_replication(row, config)})
    group_info: dict[str, dict[str, Any]] = {}
    seed_hit_count = 0
    for group in replication_groups:
        group_rows = _group_rows(margin_rows, group)
        window_rows = [row for row in group_rows if bmin <= _batch(row) <= bmax]
        stable_batches = [
            _batch(row)
            for row in window_rows
            if _is_deploy_margin(row, config) or _is_near_deploy(row, config)
        ]
        has_failure = any(str(row.get("bqct_role")) in {"security_failed", "unstable_margin_candidate"} for row in group_rows)
        deploy_hits = [row for row in group_rows if _is_deploy_margin(row, config)]
        near_hits = [row for row in group_rows if _is_near_deploy(row, config)]
        seed_hit = bool((deploy_hits or near_hits) and not has_failure)
        if seed_hit:
            seed_hit_count += 1
        group_info[group] = {
            "stable_window_batches": sorted(set(stable_batches)),
            "stable_window": bool(len(set(stable_batches)) >= min_hits),
            "seed_hit": bool(seed_hit),
            "has_failure": bool(has_failure),
            "num_deploy": int(len(deploy_hits)),
            "num_near_deploy": int(len(near_hits)),
        }
    multi_seed_stable = bool(seed_hit_count >= int(stability_cfg.get("multi_seed_min_hits", 2)))
    batch_window_stable = bool(any(info["stable_window"] for info in group_info.values()))
    return {
        "replication_groups": replication_groups,
        "group_info": group_info,
        "multi_seed_stable": multi_seed_stable,
        "batch_window_stable": batch_window_stable,
        "seed_hit_count": int(seed_hit_count),
    }


def _upgrade_stable_roles(rows: list[dict[str, Any]], config: dict[str, Any], stability: dict[str, Any]) -> list[dict[str, Any]]:
    upgraded: list[dict[str, Any]] = []
    group_info = stability.get("group_info", {})
    for row in rows:
        item = dict(row)
        group = str(item.get("group_name"))
        if (
            _is_replication(item, config)
            and bool(stability.get("multi_seed_stable"))
            and bool(group_info.get(group, {}).get("stable_window"))
            and _is_deploy_margin(item, config)
        ):
            item["bqct_role"] = "stable_deploy_margin_candidate"
        upgraded.append(item)
    return upgraded


def _candidate_status(row: dict[str, Any]) -> str:
    if str(row.get("group_name")) in {"R0_eval", "Z0_no_train_export"}:
        return "reference"
    if str(row.get("eval_status", "ok")) != "ok":
        return "eval_failed"
    role = str(row.get("bqct_role", "not_candidate"))
    if role in {"stable_deploy_margin_candidate", "deploy_margin_candidate", "deploy_tie_candidate", "safe_margin_quality_improvement"}:
        return "candidate"
    if role in {"unstable_margin_candidate", "security_failed"}:
        return "rejected"
    return "diagnostic_only"


def build_margin_summary(rows: list[dict[str, Any]], config: dict[str, Any]) -> list[dict[str, Any]]:
    stability = compute_stability(rows, config)
    upgraded = _upgrade_stable_roles(rows, config, stability)
    summary: list[dict[str, Any]] = []
    for row in upgraded:
        item = {field: row.get(field, "") for field in SUMMARY_FIELDS}
        item["candidate_status"] = _candidate_status(row)
        summary.append(item)
    return summary


def select_best_candidate(summary_rows: list[dict[str, Any]], config: dict[str, Any], stability: dict[str, Any]) -> dict[str, Any]:
    candidate_rows = _margin_rows(summary_rows)
    if not candidate_rows:
        return {
            "available": False,
            "group_name": None,
            "checkpoint_tag": None,
            "seed": None,
            "bqct_role": None,
            "reason": "no evaluated margin checkpoint",
        }
    best = sorted(candidate_rows, key=_best_sort_key)[0]
    return {
        "available": True,
        "group_name": best.get("group_name"),
        "checkpoint_tag": best.get("checkpoint_tag"),
        "seed": best.get("seed"),
        "batch_idx": best.get("batch_idx"),
        "bqct_role": best.get("bqct_role"),
        "candidate_status": _candidate_status(best),
        "safe_feasible": best.get("safe_feasible"),
        "deploy_feasible": best.get("deploy_feasible"),
        "full1024_gate_eer": best.get("full1024_gate_eer"),
        "allpairs_eer": best.get("allpairs_eer"),
        "overlap_proxy": best.get("overlap_proxy"),
        "frozen_ctm_stolen_key_eer": best.get("frozen_ctm_stolen_key_eer"),
        "unknown_key_eer": best.get("unknown_key_eer"),
        "revocation": best.get("revocation"),
        "bit_flip_vs_R0": best.get("bit_flip_vs_R0"),
        "near_zero_ratio_010": best.get("near_zero_ratio_010"),
        "selected_bit_near_zero_ratio_010": best.get("selected_bit_near_zero_ratio_010"),
        "selected_bit_quality_gap": best.get("selected_bit_quality_gap"),
        "weighted_hamming_gap": best.get("weighted_hamming_gap"),
        "multi_seed_stable": bool(stability.get("multi_seed_stable", False)),
        "batch_window_stable": bool(stability.get("batch_window_stable", False)),
        "selection_rule": "stable-window first, then deploy guardrails, then selected-bit quality, weighted Hamming, stability, security and CTM tie-breaks",
    }


def build_replication_summary(summary_rows: list[dict[str, Any]], config: dict[str, Any], stability: dict[str, Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for group in stability.get("replication_groups", []):
        rows = _group_rows(_margin_rows(summary_rows), group)
        if not rows:
            continue
        best = sorted(rows, key=_best_sort_key)[0]
        info = stability.get("group_info", {}).get(group, {})
        stable_batches = ",".join(str(item) for item in info.get("stable_window_batches", []))
        out.append(
            {
                "group_name": group,
                "seed": best.get("seed"),
                "best_checkpoint_in_batch6_12": best.get("checkpoint_tag"),
                "deploy_candidate_available": bool(any(str(row.get("bqct_role")) in {"stable_deploy_margin_candidate", "deploy_margin_candidate"} for row in rows)),
                "best_frozen_ctm_eer": best.get("frozen_ctm_stolen_key_eer"),
                "best_gate_eer": best.get("full1024_gate_eer"),
                "best_allpairs_eer": best.get("allpairs_eer"),
                "best_overlap": best.get("overlap_proxy"),
                "best_unknown": best.get("unknown_key_eer"),
                "best_revocation": best.get("revocation"),
                "best_bit_flip": best.get("bit_flip_vs_R0"),
                "num_deploy_checkpoints": int(sum(str(row.get("bqct_role")) in {"stable_deploy_margin_candidate", "deploy_margin_candidate"} for row in rows)),
                "num_safe_checkpoints": int(sum(_as_bool(row.get("safe_feasible")) for row in rows)),
                "stable_window_batches": stable_batches,
                "interpretation": (
                    "stable window detected for this seed"
                    if info.get("stable_window")
                    else "no two-checkpoint deploy/near-deploy window in batch6-10"
                ),
            }
        )
    return out


def build_local_sweep_summary(summary_rows: list[dict[str, Any]], config: dict[str, Any]) -> list[dict[str, Any]]:
    group_names = [str(group["group_name"]) for group in config.get("groups", []) if str(group.get("group_family")) == "local_sweep"]
    out: list[dict[str, Any]] = []
    for group in group_names:
        rows = _group_rows(_margin_rows(summary_rows), group)
        if not rows:
            continue
        best = sorted(rows, key=_best_sort_key)[0]
        deploy = any(str(row.get("bqct_role")) in {"stable_deploy_margin_candidate", "deploy_margin_candidate"} for row in rows)
        out.append(
            {
                "group_name": group,
                "lr": best.get("lr"),
                "lambda_margin": best.get("lambda_margin"),
                "lambda_decorr": best.get("lambda_decorr"),
                "best_checkpoint": best.get("checkpoint_tag"),
                "best_role": best.get("bqct_role"),
                "deploy_candidate_available": bool(deploy),
                "best_frozen_ctm_eer": best.get("frozen_ctm_stolen_key_eer"),
                "best_gate_eer": best.get("full1024_gate_eer"),
                "best_allpairs_eer": best.get("allpairs_eer"),
                "best_overlap": best.get("overlap_proxy"),
                "best_unknown": best.get("unknown_key_eer"),
                "best_revocation": best.get("revocation"),
                "best_bit_flip": best.get("bit_flip_vs_R0"),
                "interpretation": (
                    "deploy point found in local sweep"
                    if deploy
                    else "diagnostic only; did not beat deploy guardrails"
                ),
            }
        )
    return out


def write_candidate_outputs(rows: list[dict[str, Any]], config: dict[str, Any], *, results_dir: str | Path = RESULTS_DIR) -> dict[str, Any]:
    root = Path(results_dir)
    stability = compute_stability(rows, config)
    upgraded_full_rows = _upgrade_stable_roles(rows, config, stability)
    summary = build_margin_summary(rows, config)
    best = select_best_candidate(summary, config, stability)
    replication = build_replication_summary(summary, config, stability)
    local_sweep = build_local_sweep_summary(summary, config)
    write_csv(root / "v3_margin_retrain_summary.csv", summary, fieldnames=SUMMARY_FIELDS)
    write_csv(root / "v3_replication_summary.csv", replication, fieldnames=REPLICATION_FIELDS)
    write_csv(root / "v3_local_sweep_summary.csv", local_sweep, fieldnames=LOCAL_SWEEP_FIELDS)
    write_csv(
        root / "v3_guardrail_eval.csv",
        [{field: row.get(field, "") for field in GUARDRAIL_FIELDS} for row in upgraded_full_rows],
        fieldnames=GUARDRAIL_FIELDS,
    )
    write_json(root / "v3_best_candidate.json", best)
    pareto_rows = [
        {
            "method_id": f"bqct_margin_v3::{row.get('group_name')}::{row.get('checkpoint_tag')}",
            "method_family": "BQCT-Guided-Margin-Retrain-v3",
            "group_name": row.get("group_name"),
            "seed": row.get("seed"),
            "checkpoint_tag": row.get("checkpoint_tag"),
            "full1024_gate_eer": row.get("full1024_gate_eer"),
            "allpairs_eer": row.get("allpairs_eer"),
            "overlap_proxy": row.get("overlap_proxy"),
            "frozen_ctm_stolen_key_eer": row.get("frozen_ctm_stolen_key_eer"),
            "unknown_key_eer": row.get("unknown_key_eer"),
            "revocation": row.get("revocation"),
            "bit_flip_vs_R0": row.get("bit_flip_vs_R0"),
            "selected_bit_quality_gap": row.get("selected_bit_quality_gap"),
            "weighted_hamming_gap": row.get("weighted_hamming_gap"),
            "safe_feasible": row.get("safe_feasible"),
            "deploy_feasible": row.get("deploy_feasible"),
            "bqct_role": row.get("bqct_role"),
        }
        for row in summary
        if str(row.get("group_name")) not in {"R0_eval", "Z0_no_train_export"}
    ]
    write_csv(root / "v3_pareto_append.csv", pareto_rows)
    return {
        "summary": summary,
        "best": best,
        "pareto_rows": pareto_rows,
        "replication": replication,
        "local_sweep": local_sweep,
        "stability": stability,
    }

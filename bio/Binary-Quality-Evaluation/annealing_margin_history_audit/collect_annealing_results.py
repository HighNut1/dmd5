from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

from annealing_history_utils import (
    ANNEALING_DIR,
    CHECKPOINTS_SCAN_DIR,
    RESULTS_DIR,
    experiment_stub,
    extract_experiment_name_from_text,
    iter_relevant_artifacts,
    parse_float,
    read_json,
    read_text,
    serialise_mapping,
    serialise_set,
    write_csv_rows,
)


EXPERIMENT_FIELDS = [
    "experiment_name",
    "source_file",
    "result_dir",
    "checkpoint_path_if_found",
    "script_name",
    "epochs",
    "batch_size",
    "lr",
    "beta_start",
    "beta_end",
    "margin_params",
    "alpha_params",
    "lambda_params",
    "selection_criterion",
    "available_metrics",
    "notes",
]

SUMMARY_FIELDS = [
    "experiment_name",
    "best_epoch",
    "best_loss",
    "best_selection_score",
    "near_zero_ratio",
    "eer_if_available",
    "ctm_eer_if_available",
    "overlap_if_available",
    "unknown_if_available",
    "revocation_if_available",
    "bit_flip_if_available",
    "selected_bit_quality_if_available",
    "old_evaluation_incomplete_for_bqct",
    "conclusion_from_old_result",
    "source_file",
]


def _extract_model_weight_experiment_from_script(script_text: str) -> str | None:
    match = re.search(
        r"DEFAULT_MODEL_WEIGHTS\s*=.*?([A-Za-z0-9_]+)_best\.pth",
        script_text,
        flags=re.DOTALL,
    )
    if match:
        return match.group(1)
    return None


def _discover_known_experiments() -> set[str]:
    names: set[str] = set()
    if not ANNEALING_DIR.exists():
        return names
    for path in sorted(ANNEALING_DIR.glob("*.py")):
        script_text = read_text(path)
        experiment_name = extract_experiment_name_from_text(script_text)
        if experiment_name:
            names.add(experiment_name)
        inferred = _extract_model_weight_experiment_from_script(script_text)
        if inferred:
            names.add(inferred)
    return names


def _infer_experiment_from_stem(path: Path) -> str | None:
    stem = path.stem
    if stem.endswith("_config"):
        return stem[: -len("_config")]
    if stem.endswith("_history"):
        return stem[: -len("_history")]
    if stem.endswith("_test_summary"):
        return stem[: -len("_test_summary")]
    if stem.endswith("_summary"):
        return stem[: -len("_summary")]
    return None


def _infer_experiment_from_model_weights(payload: dict[str, Any]) -> str | None:
    model_weights = payload.get("model_weights")
    if not model_weights:
        return None
    name = Path(str(model_weights)).name
    if name.endswith("_best.pth"):
        return name[: -len("_best.pth")]
    if name.endswith(".pth"):
        return name[: -len(".pth")]
    return None


def _script_selection_hint(script_text: str) -> str:
    if "best_selection_score" in script_text:
        return "min_selection_score"
    if "best_total_loss" in script_text or "best_loss" in script_text:
        return "min_total_loss"
    if "ranked_results" in script_text:
        return "ranked_summary"
    return ""


def _preferred_source_score(path_value: str) -> tuple[int, int, str]:
    path_text = str(path_value)
    path_lower = path_text.lower()
    suffix_rank = 0
    if path_lower.endswith("_test_summary.json"):
        suffix_rank = 0
    elif path_lower.endswith("_summary.json"):
        suffix_rank = 1
    elif path_lower.endswith("_history.json"):
        suffix_rank = 2
    elif path_lower.endswith("_config.json"):
        suffix_rank = 3
    elif path_lower.endswith(".py"):
        suffix_rank = 4
    validation_penalty = 1 if "validation" in path_lower else 0
    return (suffix_rank, validation_penalty, path_text)


def _maybe_replace_source(summary: dict[str, Any], new_source: str) -> None:
    existing = str(summary.get("source_file") or "")
    if not existing or _preferred_source_score(new_source) < _preferred_source_score(existing):
        summary["source_file"] = new_source


def _preferred_result_dir(result_dirs: set[str]) -> str:
    if not result_dirs:
        return ""
    return sorted(result_dirs, key=lambda item: (("validation" in item.lower()), item))[0]


def _extract_checkpoint_path(experiment_name: str) -> str:
    candidates = sorted(CHECKPOINTS_SCAN_DIR.rglob(f"{experiment_name}_best.pth"))
    if candidates:
        return str(candidates[0])
    candidates = sorted(CHECKPOINTS_SCAN_DIR.rglob(f"{experiment_name}_last.pth"))
    if candidates:
        return str(candidates[0])
    return ""


def _update_from_config(record: dict[str, Any], payload: dict[str, Any]) -> None:
    record["epochs"] = payload.get("epochs", record["epochs"])
    record["batch_size"] = payload.get("batch_size", record["batch_size"])
    record["lr"] = payload.get("learning_rate", record["lr"])
    if "annealing_stages" in payload and payload["annealing_stages"]:
        record["beta_start"] = payload["annealing_stages"][0].get("beta_start", record["beta_start"])
        record["beta_end"] = payload["annealing_stages"][-1].get("beta_end", record["beta_end"])
    else:
        record["beta_start"] = payload.get("beta_start", record["beta_start"])
        record["beta_end"] = payload.get("beta_end", record["beta_end"])
    for key, value in payload.items():
        lowered = str(key).lower()
        if "margin" in lowered and key not in {"annealing_stages"}:
            record["margin_params"][key] = value
        if lowered.startswith("alpha_"):
            record["alpha_params"][key] = value
        if lowered.startswith("lambda_"):
            record["lambda_params"][key] = value
        if lowered.endswith("threshold"):
            record["margin_params"][key] = value


def _metrics_from_eval_summary(payload: dict[str, Any]) -> dict[str, Any]:
    raw_eer = parse_float(payload.get("raw_1024bit", {}).get("eer"))
    best_stolen = math.nan
    best_unknown = math.nan
    ctm = payload.get("ctm", {})
    for item in ctm.values():
        best_stolen = min(best_stolen, parse_float(item.get("genuine_vs_stolen_key", {}).get("eer"))) if not math.isnan(best_stolen) else parse_float(item.get("genuine_vs_stolen_key", {}).get("eer"))
        best_unknown = min(best_unknown, parse_float(item.get("genuine_vs_unknown_key", {}).get("eer"))) if not math.isnan(best_unknown) else parse_float(item.get("genuine_vs_unknown_key", {}).get("eer"))
    return {
        "eer_if_available": raw_eer,
        "ctm_eer_if_available": best_stolen,
        "unknown_if_available": best_unknown,
    }


def _summarise_history(payload: Any) -> dict[str, Any]:
    history = payload.get("history") if isinstance(payload, dict) else payload
    if not isinstance(history, list) or not history:
        return {
            "best_epoch": math.nan,
            "best_loss": math.nan,
            "best_selection_score": math.nan,
            "near_zero_ratio": math.nan,
            "available_metrics": set(),
            "notes": "history_missing_or_empty",
        }

    first = history[0]
    available_metrics: set[str] = set(first.keys())
    if isinstance(first, dict) and "train" in first and "val" in first:
        best_entry = min(history, key=lambda item: parse_float(item.get("val", {}).get("selection_score")))
        val_metrics = best_entry.get("val", {})
        available_metrics.update({f"val.{key}" for key in val_metrics.keys()})
        return {
            "best_epoch": best_entry.get("epoch"),
            "best_loss": parse_float(val_metrics.get("total_loss")),
            "best_selection_score": parse_float(val_metrics.get("selection_score")),
            "near_zero_ratio": parse_float(val_metrics.get("near_zero_ratio")),
            "available_metrics": available_metrics,
            "notes": "best checkpoint chosen by validation selection_score",
        }

    best_entry = min(history, key=lambda item: parse_float(item.get("total_loss")))
    return {
        "best_epoch": best_entry.get("epoch"),
        "best_loss": parse_float(best_entry.get("total_loss")),
        "best_selection_score": math.nan,
        "near_zero_ratio": parse_float(best_entry.get("near_zero_ratio")),
        "available_metrics": available_metrics,
        "notes": "history only logs training loss; no validation selection_score was retained here",
    }


def build_experiment_records() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    experiments: dict[str, dict[str, Any]] = {}
    summary_rows: list[dict[str, Any]] = []
    summary_index: dict[str, dict[str, Any]] = {}
    known_experiments = _discover_known_experiments()

    for path in iter_relevant_artifacts():
        suffix = path.suffix.lower()
        experiment_name: str | None = None
        payload: Any = None
        script_text = ""

        if suffix == ".py":
            script_text = read_text(path)
            experiment_name = extract_experiment_name_from_text(script_text)
            if experiment_name is None and path.name.endswith("_test.py"):
                experiment_name = _extract_model_weight_experiment_from_script(script_text)
            if experiment_name is None:
                continue
        elif suffix == ".json":
            payload = read_json(path)
            if isinstance(payload, dict) and "experiment_name" in payload:
                experiment_name = str(payload["experiment_name"])
            if experiment_name is None and isinstance(payload, dict) and "model_weights" in payload:
                experiment_name = _infer_experiment_from_model_weights(payload)
            if experiment_name is None:
                experiment_name = _infer_experiment_from_stem(path)
            if experiment_name is None:
                continue
        else:
            continue

        if experiment_name not in known_experiments:
            continue

        record = experiments.setdefault(experiment_name, experiment_stub(experiment_name))
        record["artifact_files"].append(str(path))
        record["script_names"].add(path.name if suffix == ".py" else "")
        if "results" in path.parts:
            record["result_dirs"].add(str(path.parent))

        if suffix == ".py":
            hint = _script_selection_hint(script_text)
            if hint:
                record["selection_criterion"] = hint
            continue

        if suffix == ".json" and isinstance(payload, dict):
            if path.name.endswith("_config.json"):
                _update_from_config(record, payload)
            if path.name.endswith("_history.json"):
                hist = _summarise_history(payload)
                record["available_metrics"].update(hist["available_metrics"])
                record["notes"].append(hist["notes"])
                summary = summary_index.setdefault(
                    experiment_name,
                    {
                        "experiment_name": experiment_name,
                        "best_epoch": hist["best_epoch"],
                        "best_loss": hist["best_loss"],
                        "best_selection_score": hist["best_selection_score"],
                        "near_zero_ratio": hist["near_zero_ratio"],
                        "eer_if_available": math.nan,
                        "ctm_eer_if_available": math.nan,
                        "overlap_if_available": math.nan,
                        "unknown_if_available": math.nan,
                        "revocation_if_available": math.nan,
                        "bit_flip_if_available": math.nan,
                        "selected_bit_quality_if_available": math.nan,
                        "old_evaluation_incomplete_for_bqct": True,
                        "conclusion_from_old_result": hist["notes"],
                        "source_file": str(path),
                    },
                )
                summary["best_epoch"] = hist["best_epoch"]
                summary["best_loss"] = hist["best_loss"]
                summary["best_selection_score"] = hist["best_selection_score"]
                if not math.isnan(hist["near_zero_ratio"]):
                    summary["near_zero_ratio"] = hist["near_zero_ratio"]
                _maybe_replace_source(summary, str(path))
                if "selection_score" in serialise_set(hist["available_metrics"]):
                    record["selection_criterion"] = "min_selection_score"
            if path.name.endswith("_test_summary.json") and "raw_1024bit" in payload:
                eval_metrics = _metrics_from_eval_summary(payload)
                record["available_metrics"].update({"raw_1024bit.eer", "ctm.unknown_key.eer", "ctm.stolen_key.eer"})
                summary = summary_index.setdefault(
                    experiment_name,
                    {
                        "experiment_name": experiment_name,
                        "best_epoch": math.nan,
                        "best_loss": math.nan,
                        "best_selection_score": math.nan,
                        "near_zero_ratio": math.nan,
                        "eer_if_available": math.nan,
                        "ctm_eer_if_available": math.nan,
                        "overlap_if_available": math.nan,
                        "unknown_if_available": math.nan,
                        "revocation_if_available": math.nan,
                        "bit_flip_if_available": math.nan,
                        "selected_bit_quality_if_available": math.nan,
                        "old_evaluation_incomplete_for_bqct": True,
                        "conclusion_from_old_result": "",
                        "source_file": str(path),
                    },
                )
                summary["eer_if_available"] = eval_metrics["eer_if_available"]
                summary["ctm_eer_if_available"] = eval_metrics["ctm_eer_if_available"]
                summary["unknown_if_available"] = eval_metrics["unknown_if_available"]
                _maybe_replace_source(summary, str(path))
                record["notes"].append("has_raw_and_ctm_eval_summary")
            if "ranked_results" in payload and "experiment_name" in payload:
                record["available_metrics"].update({"ranked_results", "selection_score", "near_zero_ratio"})
                if "best_setting" in payload:
                    best = payload["best_setting"]
                    summary = summary_index.setdefault(
                        experiment_name,
                        {
                            "experiment_name": experiment_name,
                            "best_epoch": math.nan,
                            "best_loss": math.nan,
                            "best_selection_score": math.nan,
                            "near_zero_ratio": math.nan,
                            "eer_if_available": math.nan,
                            "ctm_eer_if_available": math.nan,
                            "overlap_if_available": math.nan,
                            "unknown_if_available": math.nan,
                            "revocation_if_available": math.nan,
                            "bit_flip_if_available": math.nan,
                            "selected_bit_quality_if_available": math.nan,
                            "old_evaluation_incomplete_for_bqct": True,
                            "conclusion_from_old_result": "",
                            "source_file": str(path),
                        },
                    )
                    summary["best_epoch"] = best.get("best_epoch", summary["best_epoch"])
                    summary["best_selection_score"] = parse_float(best.get("best_selection_score"))
                    summary["near_zero_ratio"] = parse_float(best.get("best_near_zero_ratio"))
                    summary["best_loss"] = parse_float(best.get("final_selection_score"))
                    _maybe_replace_source(summary, str(path))
                    summary["conclusion_from_old_result"] = (
                        f"best setting reached near_zero_ratio={best.get('best_near_zero_ratio')} and "
                        f"selection_score={best.get('best_selection_score')}; old_evaluation_incomplete_for_bqct=true"
                    )
                elif payload.get("ranked_results"):
                    best = payload["ranked_results"][0]
                    summary = summary_index.setdefault(
                        experiment_name,
                        {
                            "experiment_name": experiment_name,
                            "best_epoch": math.nan,
                            "best_loss": math.nan,
                            "best_selection_score": math.nan,
                            "near_zero_ratio": math.nan,
                            "eer_if_available": math.nan,
                            "ctm_eer_if_available": math.nan,
                            "overlap_if_available": math.nan,
                            "unknown_if_available": math.nan,
                            "revocation_if_available": math.nan,
                            "bit_flip_if_available": math.nan,
                            "selected_bit_quality_if_available": math.nan,
                            "old_evaluation_incomplete_for_bqct": True,
                            "conclusion_from_old_result": "",
                            "source_file": str(path),
                        },
                    )
                    summary["best_epoch"] = best.get("best_epoch", best.get("epoch", summary["best_epoch"]))
                    summary["best_loss"] = parse_float(best.get("best_total_loss", best.get("final_total_loss")))
                    summary["best_selection_score"] = parse_float(best.get("best_selection_score"))
                    summary["near_zero_ratio"] = parse_float(best.get("best_near_zero_ratio"))
                    _maybe_replace_source(summary, str(path))
                    summary["conclusion_from_old_result"] = (
                        f"search ranked the setting by total_loss/selection proxy and regime={best.get('regime')}; "
                        "old_evaluation_incomplete_for_bqct=true"
                    )

    inventory_rows: list[dict[str, Any]] = []
    for experiment_name, record in sorted(experiments.items()):
        record["checkpoint_paths"].add(_extract_checkpoint_path(experiment_name))
        checkpoint_path = next((item for item in sorted(record["checkpoint_paths"]) if item), "")
        source_file = next((item for item in sorted(record["artifact_files"]) if item.endswith("_config.json")), "")
        if not source_file and record["artifact_files"]:
            source_file = sorted(record["artifact_files"])[0]
        inventory_rows.append(
            {
                "experiment_name": experiment_name,
                "source_file": source_file,
                "result_dir": _preferred_result_dir(record["result_dirs"]),
                "checkpoint_path_if_found": checkpoint_path,
                "script_name": next((item for item in sorted(record["script_names"]) if item), ""),
                "epochs": record["epochs"],
                "batch_size": record["batch_size"],
                "lr": record["lr"],
                "beta_start": record["beta_start"],
                "beta_end": record["beta_end"],
                "margin_params": serialise_mapping(record["margin_params"]),
                "alpha_params": serialise_mapping(record["alpha_params"]),
                "lambda_params": serialise_mapping(record["lambda_params"]),
                "selection_criterion": record["selection_criterion"],
                "available_metrics": serialise_set(record["available_metrics"]),
                "notes": "|".join(sorted({item for item in record["notes"] if item})),
            }
        )

    for experiment_name, summary in sorted(summary_index.items()):
        if not summary["conclusion_from_old_result"]:
            missing = []
            for key in [
                "eer_if_available",
                "ctm_eer_if_available",
                "unknown_if_available",
                "revocation_if_available",
                "bit_flip_if_available",
                "selected_bit_quality_if_available",
            ]:
                if math.isnan(parse_float(summary[key])):
                    missing.append(key)
            summary["conclusion_from_old_result"] = (
                "old evaluation retains partial loss/near-zero or CTM-EER signals, "
                f"but misses {','.join(missing)}; old_evaluation_incomplete_for_bqct=true"
            )
        summary_rows.append(summary)

    for inventory in inventory_rows:
        if inventory["experiment_name"] not in summary_index:
            summary_rows.append(
                {
                    "experiment_name": inventory["experiment_name"],
                    "best_epoch": math.nan,
                    "best_loss": math.nan,
                    "best_selection_score": math.nan,
                    "near_zero_ratio": math.nan,
                    "eer_if_available": math.nan,
                    "ctm_eer_if_available": math.nan,
                    "overlap_if_available": math.nan,
                    "unknown_if_available": math.nan,
                    "revocation_if_available": math.nan,
                    "bit_flip_if_available": math.nan,
                    "selected_bit_quality_if_available": math.nan,
                    "old_evaluation_incomplete_for_bqct": True,
                    "conclusion_from_old_result": "config/history metadata exists but no standalone test summary was found; old_evaluation_incomplete_for_bqct=true",
                    "source_file": inventory["source_file"],
                }
            )

    summary_rows = sorted(summary_rows, key=lambda row: row["experiment_name"])
    return inventory_rows, summary_rows


def write_experiment_outputs(
    inventory_path: str | Path | None = None,
    summary_path: str | Path | None = None,
) -> dict[str, Any]:
    inventory_rows, summary_rows = build_experiment_records()
    inv_path = Path(inventory_path) if inventory_path is not None else RESULTS_DIR / "annealing_experiment_inventory.csv"
    sum_path = Path(summary_path) if summary_path is not None else RESULTS_DIR / "annealing_result_summary.csv"
    write_csv_rows(inv_path, inventory_rows, EXPERIMENT_FIELDS)
    write_csv_rows(sum_path, summary_rows, SUMMARY_FIELDS)
    return {"inventory_rows": inventory_rows, "summary_rows": summary_rows}


def main() -> None:
    write_experiment_outputs()


if __name__ == "__main__":
    main()

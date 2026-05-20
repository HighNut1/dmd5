from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from safety_utils import RESULTS_DIR, parse_float, read_csv_rows, read_json, write_json


def _path_status(path: str | Path) -> dict[str, Any]:
    target = Path(path)
    return {
        "path": str(target),
        "exists": target.exists(),
        "is_file": target.is_file(),
        "is_dir": target.is_dir(),
    }


def _append_if_checkpoint(candidates: list[dict[str, Any]], checkpoint_path: str | Path, note: str) -> None:
    target = Path(checkpoint_path)
    if target.exists() and target.suffix in {".pth", ".pt"}:
        candidates.append(
            {
                "checkpoint_path": str(target),
                "source": note,
                "exists": True,
            }
        )


def _load_csv_candidates(path: str | Path) -> list[dict[str, str]]:
    return read_csv_rows(path) if Path(path).exists() else []


def _choose_a_checkpoint(config: dict[str, Any]) -> dict[str, Any]:
    best_json_path = Path(config["input_paths"]["best_freezebn_candidate_json"])
    trace_csv_path = Path(config["input_paths"]["stageB_freezebn_v3_trace_csv"])
    checkpoint_dir = Path(config["input_paths"]["stageB_freezebn_v3_checkpoint_dir"])

    all_candidates: list[dict[str, Any]] = []
    selected_reason = ""
    selected_path = None

    if best_json_path.exists():
        payload = read_json(best_json_path)
        best_group = str(payload.get("best_group_name", ""))
        best_tag = str(payload.get("best_checkpoint_tag", ""))
        trace_rows = _load_csv_candidates(trace_csv_path)
        for row in trace_rows:
            if str(row.get("group_name", "")) == best_group and str(row.get("checkpoint_tag", "")) == best_tag:
                path_text = str(row.get("checkpoint_path", ""))
                if path_text:
                    _append_if_checkpoint(all_candidates, path_text, "best_freezebn_candidate_json->trace_csv")
                    selected_path = Path(path_text) if Path(path_text).exists() else selected_path
                    selected_reason = f"matched best_freezebn_candidate.json group={best_group} tag={best_tag}"
                    break

    if checkpoint_dir.exists():
        for candidate in sorted(checkpoint_dir.glob("*.pth")):
            if "Trace_S4_like" in candidate.name and "batch20" in candidate.name:
                _append_if_checkpoint(all_candidates, candidate, "checkpoint_dir_name_match")
                if selected_path is None:
                    selected_path = candidate
                    selected_reason = "fallback to exact Trace_S4_like batch20 checkpoint filename"

    return {
        "selected_checkpoint_path": str(selected_path) if selected_path else None,
        "selected_reason": selected_reason or "missing_A_checkpoint",
        "all_candidates": all_candidates,
        "found": bool(selected_path),
    }


def _b_candidate_score(row: dict[str, Any]) -> tuple:
    group_name = str(row.get("group_name", ""))
    checkpoint_tag = str(row.get("checkpoint_tag", ""))
    batch_pref = {"batch10": 0, "last": 1, "batch5": 2}
    group_pref = 0 if "T5_b20_rank_imp005" in group_name else 1
    metric_target_gap = abs(parse_float(row.get("full1024_gate_eer")) - 0.07816091954022988)
    overlap_gap = abs(parse_float(row.get("overlap_proxy")) - 0.05576171874999991)
    ctm_gap = abs(parse_float(row.get("frozen_d4_stolen_eer")) - 0.07296880131362889)
    return (
        group_pref,
        batch_pref.get(checkpoint_tag, 9),
        metric_target_gap,
        overlap_gap,
        ctm_gap,
    )


def _choose_b_checkpoint(config: dict[str, Any]) -> dict[str, Any]:
    summary_csv_path = Path(config["input_paths"]["stageB_refine_tail_summary_csv"])
    trace_csv_path = Path(config["input_paths"]["stageB_refine_tail_trace_csv"])
    summary_rows = _load_csv_candidates(summary_csv_path)
    trace_rows = _load_csv_candidates(trace_csv_path)

    trace_map = {
        (str(row.get("group_name", "")), str(row.get("checkpoint_tag", ""))): row
        for row in trace_rows
    }
    candidates: list[dict[str, Any]] = []
    for row in summary_rows:
        group_name = str(row.get("group_name", ""))
        checkpoint_tag = str(row.get("checkpoint_tag", ""))
        label = f"{group_name}|{checkpoint_tag}"
        if not any(token in label for token in ["T5_b20_rank_imp005", "rank_imp", "Rank+Imp"]):
            continue
        trace_row = trace_map.get((group_name, checkpoint_tag), {})
        checkpoint_path = str(trace_row.get("checkpoint_path", ""))
        candidate = {
            "group_name": group_name,
            "checkpoint_tag": checkpoint_tag,
            "checkpoint_path": checkpoint_path,
            "full1024_gate_eer": parse_float(row.get("full1024_gate_eer")),
            "allpairs_eer": parse_float(row.get("allpairs_eer")),
            "overlap_proxy": parse_float(row.get("overlap_proxy")),
            "frozen_d4_stolen_eer": parse_float(row.get("frozen_d4_stolen_eer")),
            "recomputed_d4_stolen_eer": parse_float(row.get("recomputed_d4_stolen_eer")),
            "bit_flip_vs_R0": parse_float(row.get("bit_flip_vs_R0")),
            "notes": str(row.get("notes", "")),
            "exists": Path(checkpoint_path).exists() if checkpoint_path else False,
        }
        candidates.append(candidate)

    selected = None
    if candidates:
        ranked = sorted(candidates, key=_b_candidate_score)
        for candidate in ranked:
            if candidate["exists"]:
                selected = candidate
                break
        if selected is None:
            selected = ranked[0]

    return {
        "selected_checkpoint_path": selected.get("checkpoint_path") if selected else None,
        "selected_reason": (
            "prefer T5_b20_rank_imp005 checkpoint with matching gate/overlap/CTM metrics; batch10 > last > batch5"
            if selected
            else "missing_B_checkpoint"
        ),
        "selected_group_name": selected.get("group_name") if selected else None,
        "selected_checkpoint_tag": selected.get("checkpoint_tag") if selected else None,
        "all_candidates": candidates,
        "found": bool(selected and selected.get("exists")),
    }


def locate_inputs(config: dict[str, Any]) -> dict[str, Any]:
    input_paths = config["input_paths"]
    resource_status = {
        key: _path_status(path)
        for key, path in input_paths.items()
    }
    a_selection = _choose_a_checkpoint(config)
    b_selection = _choose_b_checkpoint(config)
    audit = {
        "resource_status": resource_status,
        "a_checkpoint_selection": a_selection,
        "b_checkpoint_selection": b_selection,
        "interpolation_skipped_missing_B": not bool(b_selection["found"]),
    }
    return audit


def write_input_audit(config: dict[str, Any]) -> dict[str, Any]:
    audit = locate_inputs(config)
    write_json(RESULTS_DIR / "input_resource_audit.json", audit)
    return audit


def main() -> None:
    from safety_utils import load_stage_config

    config = load_stage_config()
    audit = write_input_audit(config)
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

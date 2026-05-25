"""Decision logic for Week5B2 adapter effect audit."""

from __future__ import annotations

from typing import Any

from . import ROOT, write_json


def run(checkpoint: dict[str, Any], embedding: dict[str, Any], export: dict[str, Any], score: dict[str, Any], eval_routing: dict[str, Any], synthetic: dict[str, Any]) -> dict[str, Any]:
    checkpoint_pass = bool(checkpoint.get("checkpoint_effect_pass_all"))
    embedding_pass = bool(embedding.get("embedding_effect_pass_any"))
    export_pass = bool(export.get("export_routing_pass"))
    eval_pass = bool(eval_routing.get("eval_routing_pass"))
    score_pass = bool(score.get("score_effect_pass_any"))
    sens_pass = bool(synthetic.get("evaluator_sensitivity_pass"))

    pipeline_wiring_bug = bool((checkpoint_pass and not embedding_pass) or not export_pass or not eval_pass)
    evaluator_bug = bool(not sens_pass)
    tiny_score = False
    if score.get("rows"):
        max_mae = max(float(r.get("score_MAE_vs_G0", 0) or 0) for r in score["rows"])
        max_eer = max(abs(float(r.get("EER_diff", 0) or 0)) for r in score["rows"])
        tiny_score = max_mae < 1e-5 and max_eer == 0
    true_no_signal = bool(checkpoint_pass and embedding_pass and export_pass and eval_pass and sens_pass and (not score_pass or tiny_score))
    training_too_small = bool(checkpoint_pass and embedding_pass and score_pass and tiny_score)

    if pipeline_wiring_bug:
        recommended = "Fix Week5B export/eval wiring and rerun Week5B smoke."
    elif evaluator_bug:
        recommended = "Fix KOST adapter/evaluator before any further conclusions."
    elif true_no_signal or training_too_small:
        recommended = "Week5B adapter reached the pipeline but the effect was too small; pivot to stronger local descriptor/minutiae route or a more substantive pre-registered architecture, not another tiny adapter smoke."
    else:
        recommended = "Run one controlled re-export audit before deciding; do not train or touch DB2."

    payload = {
        "pipeline_wiring_bug": pipeline_wiring_bug,
        "true_no_signal": true_no_signal,
        "training_too_small_or_ineffective": training_too_small,
        "evaluator_bug": evaluator_bug,
        "checkpoint_effect_pass": checkpoint_pass,
        "embedding_effect_pass": embedding_pass,
        "export_routing_pass": export_pass,
        "score_effect_pass": score_pass,
        "eval_routing_pass": eval_pass,
        "evaluator_sensitivity_pass": sens_pass,
        "recommended_next": recommended,
        "DB2_accessed": False,
        "training_run": False,
    }
    write_json(ROOT / "results/week5b2_adapter_effect_decision.json", payload)
    return payload

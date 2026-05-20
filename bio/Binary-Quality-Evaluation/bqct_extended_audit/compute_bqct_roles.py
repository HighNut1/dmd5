from __future__ import annotations

from pathlib import Path
from typing import Any

from load_extended_bqct_sources import ROOT, load_config, method_specs, parse_bool, read_csv_rows, write_csv_rows


def _role_reason(method_id: str) -> tuple[str, str]:
    reasons = {
        "raw1024_baseline": (
            "它是 raw sign(z) 参照，不承担最终 protected-template 部署角色。",
            "原始 1024-bit 硬二值模板是所有后续 BQ-CT 比较的参考坐标。"
        ),
        "reliability_aware_chaotic_ctm": (
            "它在当前 guardrail 下同时通过 authentication、security、stability 和 deploy 约束。",
            "主 CTM 是当前唯一 deploy-feasible 的平衡主方案。"
        ),
        "postprocess_correction_low_eer_unsafe": (
            "它虽然 stolen-key EER 最低，但 unknown-key 风险超 guardrail 且 bit flip 很高。",
            "PostLow 是低 EER 但不可部署的结构漂移反例。"
        ),
        "freezebn_shortstep_best": (
            "它在 safe frontier 上更偏 CTM 一侧，但 overlap 或 gate 仍未满足完整 deploy。",
            "FreezeBN/A 代表 CTM-favorable 的安全前沿点。"
        ),
        "light_rank_imp_tail_point": (
            "它在 safe frontier 上更偏 overlap 一侧，但 CTM EER 或 all-pairs 未达到完整 deploy。",
            "Rank+Imp/B 代表 overlap-favorable 的安全前沿点。"
        ),
        "tailv2_interp_interp_ab_coarse_a400": (
            "它说明二维投影改善并不等于完整 deploy，alpha=0.4 仍被 gate 挡住。",
            "Mix40 是 interpolation tradeoff 证据点。"
        ),
        "tailv2_interp_interp_ab_coarse_a500": (
            "它说明 overlap 与 all-pairs 的改善不等于最终 deploy，alpha=0.5 仍未过完整 gate guardrail。",
            "Mix50 是 interpolation tradeoff 证据点。"
        ),
        "tailv2_micro_v2_t3_batch10": (
            "它把 CTM EER 压得更低，但 overlap 仍未回到 deploy 区域。",
            "Ultra-light Tail 是 CTM-favorable 但仍非 deploy 的 tradeoff 点。"
        ),
        "trainable_protected_template_module": (
            "它 revocation 高，但 stolen-key 与 gate 认证明显退化。",
            "Trainable 模块说明高 revocation 不能替代认证质量。"
        ),
    }
    return reasons.get(method_id, ("扩展 BQ-CT 角色。", "扩展 BQ-CT 方法。"))


def build_role_rows(config: dict[str, Any], master_rows: list[dict[str, str]], guardrail_rows: list[dict[str, str]]) -> list[dict[str, Any]]:
    guardrail_by_id = {str(row["method_id"]): row for row in guardrail_rows}
    roles: list[dict[str, Any]] = []
    for method_id, spec in method_specs(config).items():
        master_row = next((row for row in master_rows if str(row["method_id"]) == method_id), None)
        guard_row = guardrail_by_id.get(method_id, {})
        role = spec["default_role"]
        role_reason, interpretation = _role_reason(method_id)
        roles.append(
            {
                "method_id": method_id,
                "paper_name": spec["paper_name"] if master_row is None else master_row["paper_name"],
                "bqct_role": role,
                "safe_feasible": parse_bool(guard_row.get("safe_feasible")),
                "deploy_feasible": parse_bool(guard_row.get("deploy_feasible")),
                "role_reason": role_reason,
                "bqct_interpretation": interpretation,
            }
        )
    return roles


def write_role_rows(config: dict[str, Any], master_rows: list[dict[str, str]], guardrail_rows: list[dict[str, str]], output_path: str | Path | None = None) -> list[dict[str, Any]]:
    rows = build_role_rows(config, master_rows, guardrail_rows)
    out_path = Path(output_path) if output_path is not None else ROOT / "results" / "bqct_role_table.csv"
    write_csv_rows(
        out_path,
        rows,
        ["method_id", "paper_name", "bqct_role", "safe_feasible", "deploy_feasible", "role_reason", "bqct_interpretation"],
    )
    return rows


def main() -> None:
    config = load_config()
    master_rows = read_csv_rows(ROOT / "results" / "bqct_extended_master_table.csv")
    guardrail_rows = read_csv_rows(ROOT / "results" / "bqct_guardrail_table.csv")
    write_role_rows(config, master_rows, guardrail_rows)


if __name__ == "__main__":
    main()

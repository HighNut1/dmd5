from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

from annealing_history_utils import RESULTS_DIR, parse_float, read_text, write_csv_rows
from scan_annealing_sources import build_file_inventory


FIELDNAMES = [
    "file_name",
    "loss_name",
    "loss_formula_or_code_snippet",
    "operates_on",
    "target_bqct_metric",
    "lambda_or_alpha_name",
    "default_weight",
    "default_margin",
    "notes",
]


def _literal_value(node: ast.AST) -> Any:
    try:
        return ast.literal_eval(node)
    except Exception:
        return None


def _module_constants(tree: ast.Module) -> dict[str, Any]:
    values: dict[str, Any] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            value = _literal_value(node.value)
            if value is not None:
                values[node.targets[0].id] = value
    return values


def _slice_snippet(lines: list[str], start: int, end: int, max_lines: int = 8) -> str:
    selected = lines[start - 1 : min(end, start - 1 + max_lines)]
    return "\n".join(line.rstrip() for line in selected).strip()


def _function_nodes(tree: ast.Module) -> dict[str, ast.FunctionDef]:
    nodes: dict[str, ast.FunctionDef] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            nodes[node.name] = node
    return nodes


def _class_forward_node(tree: ast.Module, class_name: str) -> ast.FunctionDef | None:
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for sub in node.body:
                if isinstance(sub, ast.FunctionDef) and sub.name == "forward":
                    return sub
    return None


def _add_hashloss_rows(rows: list[dict[str, Any]], file_name: str, constants: dict[str, Any], forward_node: ast.FunctionDef, lines: list[str]) -> None:
    source = _slice_snippet(lines, forward_node.lineno, forward_node.end_lineno or forward_node.lineno, max_lines=12)
    rows.extend(
        [
            {
                "file_name": file_name,
                "loss_name": "classification_loss",
                "loss_formula_or_code_snippet": "loss_e1 = self.criterion_cls(logits, labels)",
                "operates_on": "logits",
                "target_bqct_metric": "Authentication discriminability: full1024_gate_eer|allpairs_eer",
                "lambda_or_alpha_name": "",
                "default_weight": "",
                "default_margin": "",
                "notes": "Original semantic classification term inside HashLoss.",
            },
            {
                "file_name": file_name,
                "loss_name": "quantization_loss",
                "loss_formula_or_code_snippet": "loss_e2 = torch.mean((torch.abs(hash_code) - 1.0) ** 2)",
                "operates_on": "hash_code=tanh(beta*z_prebinary)",
                "target_bqct_metric": "Binary stability|Binarization confidence",
                "lambda_or_alpha_name": "alpha_2|ALPHA_2",
                "default_weight": parse_float(constants.get("ALPHA_2")),
                "default_margin": "",
                "notes": "Acts on hash_code after tanh(beta z); it encourages saturation but is not the same as directly optimizing the sign-margin of z_prebinary.",
            },
            {
                "file_name": file_name,
                "loss_name": "bit_balance_loss",
                "loss_formula_or_code_snippet": "loss_e3 = torch.mean(batch_mean ** 2)",
                "operates_on": "hash_code=tanh(beta*z_prebinary)",
                "target_bqct_metric": "Bit information quality: bit_balance_deviation_mean|bit_entropy_mean",
                "lambda_or_alpha_name": "alpha_3|ALPHA_3",
                "default_weight": parse_float(constants.get("ALPHA_3")),
                "default_margin": "",
                "notes": "Batch-level balance regularizer in hash space; it can improve redundancy/entropy structure but does not directly enforce prebinary sign margins.",
            },
            {
                "file_name": file_name,
                "loss_name": "hashloss_forward_context",
                "loss_formula_or_code_snippet": source,
                "operates_on": "hash_code + logits",
                "target_bqct_metric": "Context row",
                "lambda_or_alpha_name": "",
                "default_weight": "",
                "default_margin": "",
                "notes": "Context snippet retained to show the old three-part HashLoss structure.",
            },
        ]
    )


def _function_row(
    file_name: str,
    loss_name: str,
    node: ast.FunctionDef,
    lines: list[str],
    operates_on: str,
    target_bqct_metric: str,
    lambda_or_alpha_name: str,
    default_weight: Any,
    default_margin: Any,
    notes: str,
) -> dict[str, Any]:
    return {
        "file_name": file_name,
        "loss_name": loss_name,
        "loss_formula_or_code_snippet": _slice_snippet(lines, node.lineno, node.end_lineno or node.lineno),
        "operates_on": operates_on,
        "target_bqct_metric": target_bqct_metric,
        "lambda_or_alpha_name": lambda_or_alpha_name,
        "default_weight": parse_float(default_weight),
        "default_margin": parse_float(default_margin),
        "notes": notes,
    }


def build_loss_inventory() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for file_row in build_file_inventory():
        if file_row["file_type"] != "py":
            continue
        path = Path(file_row["absolute_path"])
        text = read_text(path)
        lines = text.splitlines()
        tree = ast.parse(text)
        constants = _module_constants(tree)
        functions = _function_nodes(tree)

        forward_node = _class_forward_node(tree, "HashLoss")
        if forward_node is not None:
            _add_hashloss_rows(rows, path.name, constants, forward_node, lines)

        if "compute_zero_margin_penalty" in functions:
            rows.append(
                _function_row(
                    path.name,
                    "zero_margin_penalty",
                    functions["compute_zero_margin_penalty"],
                    lines,
                    operates_on="hash_code=tanh(beta*z_prebinary)",
                    target_bqct_metric="Binarization confidence: near_zero_ratio_010|Binary stability: genuine_flip_mean",
                    lambda_or_alpha_name="ALPHA_4",
                    default_weight=constants.get("ALPHA_4"),
                    default_margin=constants.get("ZERO_MARGIN"),
                    notes="Penalty is applied after tanh(beta z), so it is an indirect proxy for margin-aware binarization and can be strongly beta-dependent.",
                )
            )

        if "compute_prebinary_margin_loss" in functions:
            rows.append(
                _function_row(
                    path.name,
                    "prebinary_margin_loss",
                    functions["compute_prebinary_margin_loss"],
                    lines,
                    operates_on="z_prebinary",
                    target_bqct_metric="Binarization confidence: near_zero_ratio_010|abs_z_mean|selected_bit_near_zero_ratio_010",
                    lambda_or_alpha_name="ALPHA_4",
                    default_weight=constants.get("ALPHA_4"),
                    default_margin=constants.get("PREBINARY_MARGIN"),
                    notes="This is the closest old loss to the current BQ-CT notion of margin-aware binarization because it acts directly on z_prebinary before tanh/sign.",
                )
            )

        if "compute_bit_decorrelation_loss" in functions:
            rows.append(
                _function_row(
                    path.name,
                    "decorrelation_loss",
                    functions["compute_bit_decorrelation_loss"],
                    lines,
                    operates_on="hash_code=tanh(beta*z_prebinary)",
                    target_bqct_metric="Bit information quality: bit_entropy_mean|effective_bit_count",
                    lambda_or_alpha_name="ALPHA_5",
                    default_weight=constants.get("ALPHA_5"),
                    default_margin="",
                    notes="Off-diagonal covariance penalty in hash space; it may reduce redundancy but can also perturb stability if over-weighted.",
                )
            )

        if "compute_intra_class_consistency_loss" in functions:
            rows.append(
                _function_row(
                    path.name,
                    "intra_class_consistency_loss",
                    functions["compute_intra_class_consistency_loss"],
                    lines,
                    operates_on="hash_code=tanh(beta*z_prebinary)",
                    target_bqct_metric="Binary stability: genuine_flip_mean|Authentication discriminability: genuine_p95",
                    lambda_or_alpha_name="ALPHA_4",
                    default_weight=constants.get("ALPHA_4"),
                    default_margin="",
                    notes="Same-class compactness in hash space; it can lower within-class variance but does not directly optimize selected-bit quality or sign-margin on z_prebinary.",
                )
            )

        if "compute_inter_class_separation_loss" in functions:
            rows.append(
                _function_row(
                    path.name,
                    "inter_margin_loss",
                    functions["compute_inter_class_separation_loss"],
                    lines,
                    operates_on="class_centers derived from hash_code",
                    target_bqct_metric="Authentication discriminability: impostor_p5|stolen_key_eer",
                    lambda_or_alpha_name="alpha_5|ALPHA_5|inter_margin",
                    default_weight=constants.get("ALPHA_5"),
                    default_margin=constants.get("INTER_MARGIN"),
                    notes="Encourages inter-class center separation, usually in hash space. It can improve impostor separation but does not guarantee better CTM selected-bit quality or protected-template security.",
                )
            )

    return rows


def write_loss_inventory(output_path: str | Path | None = None) -> list[dict[str, Any]]:
    rows = build_loss_inventory()
    out_path = Path(output_path) if output_path is not None else RESULTS_DIR / "annealing_loss_inventory.csv"
    write_csv_rows(out_path, rows, FIELDNAMES)
    return rows


def main() -> None:
    write_loss_inventory()


if __name__ == "__main__":
    main()

from __future__ import annotations

from typing import Any

import numpy as np

from reliability_metrics_utils import build_reliability_vector, tag_float, weights_to_tag


def make_config(
    group_name: str,
    experiment_family: str,
    selector_type: str,
    notes: str,
    *,
    reliability_source: str = "",
    reliability_mode: str = "",
    reliability_formula: str = "",
    normalize_method: str = "rank_percentile",
    lambda_flip: float | None = None,
    alpha_balance: float | None = None,
    hybrid_weights: tuple[float, ...] | None = None,
    reliability_array: np.ndarray | None = None,
    random_reliability_seed: int | None = None,
    shuffle_seed: int | None = None,
    inverted: bool = False,
    eta: float | None = None,
    map_type: str = "",
    combine_mode: str = "",
    order: int | None = None,
    burn_in: int | None = None,
    G: int = 768,
    run_large50: bool = False,
    is_baseline: bool = False,
    is_reliability_redesign: bool = False,
    is_control: bool = False,
    is_random_control: bool = False,
    is_shuffled_control: bool = False,
    is_inverted_control: bool = False,
    is_block_prior: bool = False,
    deploy_allowed: bool = False,
    diagnostic_only: bool = True,
) -> dict[str, Any]:
    return {
        "group_name": str(group_name),
        "experiment_family": str(experiment_family),
        "selector_type": str(selector_type),
        "fix_mode": "stable_fixed_rank" if selector_type == "confidence_chaos" else "",
        "reliability_source": str(reliability_source or ""),
        "reliability_mode": str(reliability_mode or ""),
        "reliability_formula": str(reliability_formula or ""),
        "normalize_method": str(normalize_method or "rank_percentile"),
        "lambda_flip": None if lambda_flip is None else float(lambda_flip),
        "alpha_balance": None if alpha_balance is None else float(alpha_balance),
        "hybrid_weights": "" if not hybrid_weights else weights_to_tag(tuple(float(v) for v in hybrid_weights)),
        "hybrid_weights_tuple": None if not hybrid_weights else tuple(float(v) for v in hybrid_weights),
        "reliability_array": None if reliability_array is None else np.asarray(reliability_array, dtype=np.float32),
        "random_reliability_seed": None if random_reliability_seed is None else int(random_reliability_seed),
        "shuffle_seed": None if shuffle_seed is None else int(shuffle_seed),
        "inverted": bool(inverted),
        "eta": None if eta is None else float(eta),
        "combine_mode": str(combine_mode or ""),
        "map_type": str(map_type or ""),
        "params": {} if not map_type else {"order": int(order or 5), "burn_in": int(burn_in or 100)},
        "G": int(G),
        "run_large50": bool(run_large50),
        "is_baseline": bool(is_baseline),
        "is_reliability_redesign": bool(is_reliability_redesign),
        "is_control": bool(is_control),
        "is_random_control": bool(is_random_control),
        "is_shuffled_control": bool(is_shuffled_control),
        "is_inverted_control": bool(is_inverted_control),
        "is_block_prior": bool(is_block_prior),
        "deploy_allowed": bool(deploy_allowed),
        "diagnostic_only": bool(diagnostic_only),
        "uses_test_global_reliability": False,
        "uses_bit_index_tie_break": False,
        "hidden_index_bias_allowed": False,
        "notes": str(notes),
    }


def build_primary_reliability_configs(
    arrays: dict[str, np.ndarray],
    *,
    map_type: str,
    combine_mode: str,
    order: int,
    burn_in: int,
    G: int,
) -> list[dict[str, Any]]:
    configs: list[dict[str, Any]] = []

    def add_reliability(
        source: str,
        mode: str,
        formula: str,
        eta_values: list[float],
        *,
        lambda_flip: float | None = None,
        alpha_balance: float | None = None,
        hybrid_weights: tuple[float, ...] | None = None,
        deploy_allowed: bool = True,
        notes: str = "",
    ) -> None:
        for eta in eta_values:
            eta_tag = tag_float(eta)
            group_name = f"{source}_eta{eta_tag}"
            if lambda_flip is not None:
                group_name = f"{source}_lambda{tag_float(lambda_flip)}_eta{eta_tag}"
            if alpha_balance is not None:
                group_name = f"{source}_alpha{tag_float(alpha_balance)}_eta{eta_tag}"
            if hybrid_weights is not None:
                group_name = f"{source}_w{weights_to_tag(hybrid_weights)}"
                if lambda_flip is not None:
                    group_name += f"_lambda{tag_float(lambda_flip)}"
                group_name += f"_eta{eta_tag}"
            reliability = build_reliability_vector(
                arrays,
                reliability_source=source,
                normalize_method="rank_percentile",
                lambda_flip=lambda_flip,
                alpha_balance=alpha_balance,
                hybrid_weights=hybrid_weights,
            )
            configs.append(
                make_config(
                    group_name,
                    "reliability_redesign_main",
                    "confidence_chaos",
                    notes or formula,
                    reliability_source=source,
                    reliability_mode=mode,
                    reliability_formula=formula,
                    normalize_method="rank_percentile",
                    lambda_flip=lambda_flip,
                    alpha_balance=alpha_balance,
                    hybrid_weights=hybrid_weights,
                    reliability_array=reliability,
                    eta=eta,
                    map_type=map_type,
                    combine_mode=combine_mode,
                    order=order,
                    burn_in=burn_in,
                    G=G,
                    is_reliability_redesign=True,
                    deploy_allowed=deploy_allowed,
                    diagnostic_only=False,
                )
            )

    add_reliability("R1_confidence_median", "confidence_median", "train_confidence_median", [0.08])
    add_reliability("R2_genuine_stability", "genuine_stability", "1 - train_genuine_flip_rate", [0.08])
    add_reliability("R3_impostor_separation", "impostor_separation", "train_impostor_diff_rate", [0.08])

    for lambda_flip in (0.5, 1.0, 2.0, 3.0):
        add_reliability(
            "R4_stable_discriminative",
            "stable_discriminative",
            "train_impostor_diff_rate - lambda * train_genuine_flip_rate",
            [0.06, 0.08],
            lambda_flip=lambda_flip,
        )

    add_reliability(
        "R5_stable_discriminative_ratio",
        "stable_discriminative_ratio",
        "train_impostor_diff_rate / max(train_genuine_flip_rate, 1e-6)",
        [0.08],
    )
    add_reliability(
        "R5_stable_discriminative_ratio_clipped",
        "stable_discriminative_ratio_clipped",
        "train_impostor_diff_rate / max(train_genuine_flip_rate, 0.01)",
        [0.08],
    )

    for alpha in (0.1, 0.2, 0.5):
        add_reliability(
            "R6_balance_aware_stability",
            "balance_aware_stability",
            "normalize(stability) + alpha * normalize(balance)",
            [0.08],
            alpha_balance=alpha,
        )

    for weights in ((0.5, 0.5), (0.3, 0.7), (0.7, 0.3)):
        add_reliability(
            "R7_confidence_stability_hybrid",
            "confidence_stability_hybrid",
            "a * normalize(confidence_mean) + b * normalize(genuine_stability)",
            [0.08],
            hybrid_weights=weights,
        )

    for lambda_flip in (1.0, 2.0):
        for weights in ((0.5, 0.5), (0.3, 0.7), (0.7, 0.3)):
            add_reliability(
                "R8_confidence_discriminative_hybrid",
                "confidence_discriminative_hybrid",
                "a * normalize(confidence_mean) + b * normalize(impostor_diff - lambda * genuine_flip)",
                [0.06, 0.08],
                lambda_flip=lambda_flip,
                hybrid_weights=weights,
            )

    for weights in (
        (0.25, 0.25, 0.25, 0.25),
        (0.20, 0.35, 0.35, 0.10),
        (0.15, 0.40, 0.35, 0.10),
    ):
        add_reliability(
            "R9_full_hybrid",
            "full_hybrid",
            "a*conf + b*stability + c*impostor_diff + d*balance",
            [0.06, 0.08],
            hybrid_weights=weights,
        )

    return configs

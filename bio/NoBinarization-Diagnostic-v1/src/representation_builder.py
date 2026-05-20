from __future__ import annotations

import csv
from pathlib import Path
from typing import Any


def write_representation_inventory(config: dict[str, Any], specs: list[dict[str, Any]]) -> None:
    path = Path(config["experiment_root"]) / "results" / "representation_inventory.csv"
    fields = [
        "method_id",
        "source_method_id",
        "source_experiment",
        "source_family",
        "checkpoint_tag",
        "representation_type",
        "beta",
        "tau",
        "w_max",
        "selected_dims_used",
        "selected_resource_mode",
        "effective_dim",
        "average_effective_dim",
        "notes",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for spec in specs:
            writer.writerow({key: spec.get(key, "") for key in fields})


def _add(specs: list[dict[str, Any]], source: Any, rep: str, suffix: str, *, beta: float | None = None, tau: float | None = None, w_max: float | None = None, selected: bool = False, effective_dim: int = 1024, selected_mode: str = "none", notes: str = "") -> None:
    params = []
    if beta is not None:
        params.append(f"b{beta:g}")
    if tau is not None:
        params.append(f"tau{tau:g}")
    if w_max is not None:
        params.append(f"w{w_max:g}")
    params.append(suffix)
    method_id = f"{source.method_id}__{rep}__{'__'.join(params)}"
    specs.append(
        {
            "method_id": method_id,
            "source_method_id": source.method_id,
            "source_experiment": source.source_experiment,
            "source_family": source.source_family,
            "checkpoint_tag": source.checkpoint_tag,
            "representation_type": rep,
            "beta": "" if beta is None else beta,
            "tau": "" if tau is None else tau,
            "w_max": "" if w_max is None else w_max,
            "selected_dims_used": selected,
            "selected_resource_mode": selected_mode,
            "effective_dim": effective_dim,
            "average_effective_dim": effective_dim,
            "notes": notes,
        }
    )


def build_representation_specs(config: dict[str, Any], embeddings: list[Any], selected_available: bool) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    beta_grid = [float(x) for x in config.get("beta_grid", [31])]
    tau_grid = [float(x) for x in config.get("tau_grid", [0.05])]
    w_grid = [float(x) for x in config.get("w_max_grid", [1.0])]
    selected_mode = "profile_cache_seed0" if selected_available else "unavailable"
    for source in embeddings:
        dim = int(source.z_test.shape[1])
        selected_dim = 768 if selected_available else 0
        _add(specs, source, "hard_binary_sign", "full1024", effective_dim=dim, notes="diagnostic hard sign over all dimensions")
        for beta in beta_grid:
            _add(specs, source, "soft_tanh_beta", "full1024", beta=beta, effective_dim=dim, notes="diagnostic soft tanh similarity over all dimensions")
        _add(specs, source, "continuous_raw_cosine", "full1024", effective_dim=dim, notes="diagnostic continuous cosine over raw z")
        _add(specs, source, "continuous_l2norm_cosine", "full1024", effective_dim=dim, notes="diagnostic continuous cosine after implicit L2 normalization")
        _add(specs, source, "continuous_euclidean", "full1024", effective_dim=dim, notes="diagnostic normalized Euclidean distance over z")
        for w in w_grid:
            _add(specs, source, "confidence_weighted_hamming", "full1024", w_max=w, effective_dim=dim, notes="diagnostic confidence weighted bit mismatch")
        for tau in tau_grid:
            _add(specs, source, "ternary_code", "full1024", tau=tau, effective_dim=dim, notes="diagnostic ternary code; average effective bits computed during evaluation")
        if selected_available:
            _add(specs, source, "hard_binary_sign", "selected_finald4", selected=True, effective_dim=selected_dim, selected_mode=selected_mode, notes="diagnostic Final-D4 seed0 selected hard sign")
            for beta in beta_grid:
                _add(specs, source, "soft_tanh_beta", "selected_finald4", beta=beta, selected=True, effective_dim=selected_dim, selected_mode=selected_mode, notes="diagnostic Final-D4 seed0 selected soft tanh")
            _add(specs, source, "continuous_raw_cosine", "selected_finald4", selected=True, effective_dim=selected_dim, selected_mode=selected_mode, notes="diagnostic Final-D4 seed0 selected continuous cosine")
            for w in w_grid:
                _add(specs, source, "confidence_weighted_hamming", "selected_finald4", w_max=w, selected=True, effective_dim=selected_dim, selected_mode=selected_mode, notes="diagnostic Final-D4 seed0 selected weighted hamming")
            for tau in tau_grid:
                _add(specs, source, "ternary_code", "selected_finald4", tau=tau, selected=True, effective_dim=selected_dim, selected_mode=selected_mode, notes="diagnostic Final-D4 seed0 selected ternary")
    return specs

from __future__ import annotations

from pathlib import Path

import numpy as np

PLOT_NAMES = [
    "global_local_fused_ctm_eer.png",
    "fused_vs_global_gate_allpairs.png",
    "branch_cosine_over_training.png",
    "fusion_gate_statistics.png",
    "ctm_eer_over_training.png",
    "recomputed_vs_frozen_ctm.png",
    "unknown_vs_ctm_eer.png",
    "bitflip_vs_ctm_eer.png",
    "fusion_vs_representation_v1.png",
    "guardrail_heatmap.png",
]


def _series(rows: list[dict], key: str) -> list[float]:
    vals = []
    for row in rows:
        try:
            vals.append(float(row.get(key)))
        except Exception:
            vals.append(np.nan)
    return vals


def create_plots(rows: list[dict], out_dir: str | Path, guard: dict) -> dict:
    out_dir = Path(out_dir)
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover
        return {"plots_skipped": True, "reason": repr(exc), "plot_paths": []}
    plot_paths = []
    train_rows = [r for r in rows if r.get("group_name") not in {"FZ0_R0_Z0"}]
    x = np.arange(len(train_rows))
    labels = [f"{r.get('group_name')}:{r.get('epoch')}" for r in train_rows]

    def save(name: str) -> None:
        path = out_dir / name
        plt.tight_layout()
        plt.savefig(path, dpi=160)
        plt.close()
        plot_paths.append(str(path))

    plt.figure(figsize=(10, 4))
    plt.plot(x, _series(train_rows, "global_recomputed_ctm_eer"), label="global")
    plt.plot(x, _series(train_rows, "local_recomputed_ctm_eer"), label="local")
    plt.plot(x, _series(train_rows, "fused_recomputed_ctm_eer"), label="fused")
    plt.axhline(guard["representation_v1_best_eer"], color="black", linestyle="--", linewidth=1, label="repr v1 best")
    plt.xticks(x, labels, rotation=80, fontsize=6)
    plt.ylabel("CTM EER")
    plt.legend()
    save("global_local_fused_ctm_eer.png")

    plt.figure(figsize=(9, 4))
    plt.plot(x, _series(train_rows, "global_gate_eer"), label="global gate")
    plt.plot(x, _series(train_rows, "fused_gate_eer"), label="fused gate")
    plt.plot(x, _series(train_rows, "global_allpairs_eer"), label="global allpairs")
    plt.plot(x, _series(train_rows, "fused_allpairs_eer"), label="fused allpairs")
    plt.axhline(guard["raw_full1024_gate_eer"], color="gray", linestyle="--", linewidth=1)
    plt.xticks(x, labels, rotation=80, fontsize=6)
    plt.legend()
    save("fused_vs_global_gate_allpairs.png")

    plt.figure(figsize=(9, 4))
    plt.plot(x, _series(train_rows, "branch_cosine_mean"), label="branch cosine")
    plt.xticks(x, labels, rotation=80, fontsize=6)
    plt.ylim(0, 1.05)
    plt.legend()
    save("branch_cosine_over_training.png")

    plt.figure(figsize=(9, 4))
    plt.plot(x, _series(train_rows, "fusion_gate_mean"), label="gate mean")
    plt.plot(x, _series(train_rows, "fusion_gate_std"), label="gate std")
    plt.xticks(x, labels, rotation=80, fontsize=6)
    plt.legend()
    save("fusion_gate_statistics.png")

    plt.figure(figsize=(9, 4))
    plt.plot(x, _series(train_rows, "fused_recomputed_ctm_eer"), label="recomputed")
    plt.plot(x, _series(train_rows, "fused_frozen_ctm_eer"), label="frozen")
    plt.axhline(guard["main_ctm_stolen_key_eer"], color="gray", linestyle="--", linewidth=1, label="main")
    plt.xticks(x, labels, rotation=80, fontsize=6)
    plt.legend()
    save("ctm_eer_over_training.png")

    plt.figure(figsize=(5, 5))
    plt.scatter(_series(train_rows, "fused_frozen_ctm_eer"), _series(train_rows, "fused_recomputed_ctm_eer"))
    plt.xlabel("frozen CTM EER")
    plt.ylabel("recomputed CTM EER")
    save("recomputed_vs_frozen_ctm.png")

    plt.figure(figsize=(5, 5))
    plt.scatter(_series(train_rows, "unknown_key_eer"), _series(train_rows, "fused_recomputed_ctm_eer"))
    plt.xlabel("unknown EER")
    plt.ylabel("fused CTM EER")
    save("unknown_vs_ctm_eer.png")

    plt.figure(figsize=(5, 5))
    plt.scatter(_series(train_rows, "bit_flip_vs_R0"), _series(train_rows, "fused_recomputed_ctm_eer"))
    plt.xlabel("bit flip vs R0")
    plt.ylabel("fused CTM EER")
    save("bitflip_vs_ctm_eer.png")

    plt.figure(figsize=(6, 4))
    vals = _series(train_rows, "fused_recomputed_ctm_eer")
    plt.bar(np.arange(len(vals)), vals)
    plt.axhline(guard["representation_v1_best_eer"], color="black", linestyle="--", linewidth=1)
    plt.xticks(x, labels, rotation=80, fontsize=6)
    plt.ylabel("fused CTM EER")
    save("fusion_vs_representation_v1.png")

    plt.figure(figsize=(7, 4))
    matrix = np.asarray(
        [
            _series(train_rows, "safe_feasible"),
            _series(train_rows, "strict_deploy"),
            [1.0 if r.get("fused_improves_over_global") else 0.0 for r in train_rows],
            [1.0 if r.get("local_nontrivial") else 0.0 for r in train_rows],
        ],
        dtype=float,
    )
    plt.imshow(matrix, aspect="auto", vmin=0, vmax=1)
    plt.yticks(np.arange(4), ["safe", "strict", "fused>global", "local"])
    plt.xticks(x, labels, rotation=80, fontsize=6)
    plt.colorbar()
    save("guardrail_heatmap.png")
    return {"plots_skipped": False, "plot_paths": plot_paths}


def expected_plot_paths(root: str | Path) -> list[Path]:
    return [Path(root) / name for name in PLOT_NAMES]


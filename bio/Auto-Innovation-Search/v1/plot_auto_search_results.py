from __future__ import annotations

import csv

from auto_search_common import REFERENCE_VALUES, ROOT


def _rows(path):
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _save_empty(path, title: str) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.text(0.5, 0.5, title, ha="center", va="center")
    ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_results() -> None:
    import matplotlib.pyplot as plt

    rows = _rows(ROOT / "results" / "candidate_eval.csv")
    labels = [r["config_name"].replace("SEC_QEC_", "") for r in rows]
    eers = [float(r["test_stolen_key_eer"]) for r in rows]
    colors = ["#4c78a8" if r["method_name"] == "Exact-Final-D4" else "#f58518" for r in rows]

    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.bar(range(len(rows)), eers, color=colors)
    ax.axhline(REFERENCE_VALUES["main_ctm_eer"], color="#333333", linestyle="--", linewidth=1, label="main CTM")
    ax.axhline(REFERENCE_VALUES["representation_v1_best"], color="#54a24b", linestyle=":", linewidth=1, label="representation v1")
    ax.set_ylabel("stolen-key EER")
    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=8)
    ax.legend()
    fig.tight_layout()
    fig.savefig(ROOT / "plots" / "candidate_eer_comparison.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.8))
    ax.scatter([float(r["union_coverage"]) for r in rows], [float(r["revocation"]) for r in rows], c=colors, s=70)
    for r in rows:
        ax.annotate(r["config_name"].replace("SEC_QEC_", ""), (float(r["union_coverage"]), float(r["revocation"])), fontsize=7)
    ax.axhline(REFERENCE_VALUES["revocation_guardrail"], color="#333333", linestyle="--", linewidth=1)
    ax.axvline(0.75, color="#333333", linestyle=":", linewidth=1)
    ax.set_xlabel("union coverage")
    ax.set_ylabel("revocation")
    fig.tight_layout()
    fig.savefig(ROOT / "plots" / "candidate_security_tradeoff.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.8))
    ax.scatter([float(r["test_stolen_key_eer"]) for r in rows], [float(r["revocation"]) for r in rows], c=colors, s=70)
    ax.axvline(REFERENCE_VALUES["main_ctm_eer"], color="#333333", linestyle="--", linewidth=1)
    ax.axhline(REFERENCE_VALUES["revocation_guardrail"], color="#333333", linestyle=":", linewidth=1)
    ax.set_xlabel("stolen-key EER")
    ax.set_ylabel("revocation")
    fig.tight_layout()
    fig.savefig(ROOT / "plots" / "pareto_ctm_vs_security.png", dpi=180)
    plt.close(fig)

    err_path = ROOT / "results" / "candidate_error_pair_analysis.csv"
    if err_path.exists():
        err = _rows(err_path)[0]
        fig, ax = plt.subplots(figsize=(6, 4))
        names = ["FA resolved", "FR resolved", "new FA", "new FR"]
        vals = [int(err["false_accepts_resolved"]), int(err["false_rejects_resolved"]), int(err["new_false_accepts"]), int(err["new_false_rejects"])]
        ax.bar(names, vals, color=["#54a24b", "#54a24b", "#e45756", "#e45756"])
        ax.set_ylabel("pairs")
        fig.tight_layout()
        fig.savefig(ROOT / "plots" / "error_pair_resolved.png", dpi=180)
        plt.close(fig)
    else:
        _save_empty(ROOT / "plots" / "error_pair_resolved.png", "error analysis unavailable")

    train_path = ROOT / "cache" / "sec_qec_train_alpha_selection.json"
    if train_path.exists():
        import json

        train = json.loads(train_path.read_text(encoding="utf-8"))
        fig, ax = plt.subplots(figsize=(8, 4.8))
        ax.bar(range(min(10, len(train))), [float(x["train_eer"]) for x in train[:10]], color="#72b7b2")
        ax.set_ylabel("train EER")
        ax.set_xlabel("config index")
        fig.tight_layout()
        fig.savefig(ROOT / "plots" / "method_ablation.png", dpi=180)
        plt.close(fig)
    else:
        _save_empty(ROOT / "plots" / "method_ablation.png", "ablation unavailable")


def main() -> None:
    plot_results()


if __name__ == "__main__":
    main()

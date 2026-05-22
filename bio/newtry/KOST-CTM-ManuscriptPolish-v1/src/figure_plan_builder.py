from __future__ import annotations

from . import FIGURE_PLAN_DIR, write_text


FIGURES = [
    {
        "id": "Figure 1",
        "title": "Pipeline overview",
        "design": "Fingerprint image -> G2 prebinary -> KOST orthogonal transform -> key-gated storage -> correct-key unwrap -> zNorm/T11 matching.",
        "caption": "Overview of the KOST-KG-H2-zNorm-T11 protected matcher pipeline. The figure should emphasize score preservation under correct-key alignment and strict key/tag rejection for wrong-key access.",
    },
    {
        "id": "Figure 2",
        "title": "Failure history",
        "design": "A left-to-right timeline: H1 distill, QCTF, KSP, KOST v1, Phase2B, Phase2C-D.",
        "caption": "Failure-driven development path showing how score distillation, protected quantization, sketching, orthogonal protection, key-gating, and zNorm/T11 thresholding led to the final current-protocol candidate.",
    },
    {
        "id": "Figure 3",
        "title": "Score geometry preservation",
        "design": "Compare G2 oracle, KSP CountSketch, and KOST orthogonal geometry with paired score scatter or rank-preservation schematic.",
        "caption": "Conceptual comparison of score geometry preservation. Orthogonal KOST is intended to preserve correct-key inner-product geometry better than lossy sketching or protected quantization.",
    },
    {
        "id": "Figure 4",
        "title": "Security transition",
        "design": "Two-panel diagnostic transition: KOST v1 unknown/leakage failure -> key-gated wrapper repair.",
        "caption": "Security diagnostic transition from KOST v1 to key-gated storage. The caption should state that unknown-key behavior depends on strict key/tag rejection and that leakage improvement is not zero leakage.",
    },
    {
        "id": "Figure 5",
        "title": "Threshold transfer",
        "design": "Show raw dev EER threshold failure, raw T4 partial repair, and zNorm T11 frozen confirm.",
        "caption": "Frozen current-protocol threshold-transfer summary. zNorm/T11 fixes the diagnostic FAR/FRR balance observed in Phase2D, while fresh held-out validation remains required.",
    },
]


def run() -> tuple[str, str]:
    plan_lines = ["# Figure Plan", ""]
    caption_lines = ["# Figure Captions", ""]
    for figure in FIGURES:
        plan_lines.extend(
            [
                f"## {figure['id']}. {figure['title']}",
                "",
                f"Design: {figure['design']}",
                "",
                "Required caveat: current-protocol diagnostic evidence only; fresh held-out validation remains required where performance transfer is discussed.",
                "",
            ]
        )
        caption_lines.extend([f"**{figure['id']}.** {figure['caption']}", ""])
    plan_path = write_text(FIGURE_PLAN_DIR / "figure_plan.md", "\n".join(plan_lines))
    captions_path = write_text(FIGURE_PLAN_DIR / "figure_captions.md", "\n".join(caption_lines))
    return plan_path, captions_path

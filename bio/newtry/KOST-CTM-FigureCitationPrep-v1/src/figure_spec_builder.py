from __future__ import annotations

from . import CANONICAL, FIGURES_DIR, write_text


FIGURE_SPECS = [
    {
        "file": "figure_1_pipeline_spec.md",
        "title": "Figure 1. KOST-KG pipeline",
        "purpose": "Show how the protected matcher transforms a fingerprint representation into a key-gated score-preserving template and frozen zNorm/T11 matcher.",
        "panel_layout": "Single left-to-right pipeline with six blocks: image, prebinary z, G2 u/t/a, Hadamard q8 KOST, key-gated storage, correct-key unwrap and zNorm/T11.",
        "data_source": "ManuscriptPolish method section; FinalCandidate method equations.",
        "metrics": [
            "method = KOST-KG-H2-zNorm-T11",
            "threshold = -2.097459635896624",
            "reference EER = 0.0642036125",
        ],
        "caption": "Pipeline of the KOST-KG-H2-zNorm-T11 current-protocol candidate. The figure should show score-sufficient statistics, orthogonal score preservation, key-gated storage, and frozen zNorm/T11 matching.",
        "caveat": "Current-protocol frozen diagnostic success only; fresh held-out validation remains required.",
        "visual": "Use icons or labeled boxes for image, vector z, u/t/a equations, Hadamard block, key/salt lock, unwrap, and threshold decision.",
        "drawing": "Manual drawing recommended; formulas and metrics can be copied from tables.",
    },
    {
        "file": "figure_2_failure_history_spec.md",
        "title": "Figure 2. Failure-driven development",
        "purpose": "Make the method story visible: failures motivated the final orthogonal and key-gated design.",
        "panel_layout": "Timeline with nodes for H1, G2 oracle, QCTF, KSP, KOST v1, Phase2B, and final KOST-KG-H2-zNorm-T11.",
        "data_source": "FinalCandidate failure history and ManuscriptPolish failure-driven development section.",
        "metrics": [
            "H1 baseline reference EER = 0.0724236453",
            "G2 oracle EER = 0.0668308703",
            "QCTF protected best EER = 0.0760262726",
            "KSP protected best EER = 0.0717569787",
            "KOST v1 / final reference EER = 0.0642036125",
        ],
        "caption": "Failure-driven development path from hard-binary and score-level baselines to the final current-protocol KOST-KG-H2-zNorm-T11 candidate.",
        "caveat": "Use as design motivation, not as evidence of external validation.",
        "visual": "Timeline with red failure tags, green repair tags, and one final frozen node.",
        "drawing": "Manual drawing recommended; metrics are available from paper tables and failure-history artifacts.",
    },
    {
        "file": "figure_3_score_geometry_spec.md",
        "title": "Figure 3. Score geometry preservation",
        "purpose": "Explain why QCTF and KSP lost signal while KOST preserved correct-key score geometry.",
        "panel_layout": "Three panels: QCTF quantization, KSP CountSketch, KOST orthogonal transform.",
        "data_source": "FinalCandidate failure history; QCTF/SystemB and KSP summaries; KOST final metrics.",
        "metrics": [
            "G2 oracle EER = 0.0668308703",
            "QCTF protected EER = 0.0760262726",
            "KSP protected EER = 0.0717569787",
            "KOST final reference EER = 0.0642036125",
            "allpairs = 0.0901580460",
        ],
        "caption": "Conceptual score-geometry comparison. KOST uses an orthogonal map to preserve the inner-product geometry used by the correct-key soft and ternary matcher.",
        "caveat": "Do not present the schematic as a formal security proof.",
        "visual": "Use paired scatter/rank schematics or distance-distribution cartoons; label QCTF/KSP as signal-losing and KOST as score-preserving.",
        "drawing": "Manual schematic recommended unless existing score tables are converted into a simple bar chart.",
    },
    {
        "file": "figure_4_key_gating_security_spec.md",
        "title": "Figure 4. Key-gating security transition",
        "purpose": "Show the transition from KOST v1 unknown/leakage failures to key-gated storage diagnostics.",
        "panel_layout": "Two panels: before key-gating and after key-gating; include strict key/tag rejection and no-key leakage metric.",
        "data_source": "FinalCandidate security table; ClaimAudit security and limitation audits.",
        "metrics": [
            "unknown pass = true under strict key/tag rejection",
            "stolen sub7 = true",
            "revocation pass = true",
            "leakage improved = true",
            "no-key NN top1 = 0.033333",
        ],
        "caption": "Key-gated storage repairs the current-protocol unknown-key and no-key leakage diagnostics while preserving correct-key matching.",
        "caveat": "Strict key/tag rejection is required; no-key leakage is improved but not zero; with-key invertibility risk remains.",
        "visual": "Before/after blocks with a rejected wrong-key path, a correct-key unwrap path, and a leakage diagnostic badge.",
        "drawing": "Manual drawing recommended; security metrics can be read from the final security table.",
    },
    {
        "file": "figure_5_threshold_transfer_spec.md",
        "title": "Figure 5. Threshold transfer",
        "purpose": "Summarize the threshold-transfer failure and the frozen zNorm/T11 diagnostic repair.",
        "panel_layout": "Three blocks or bars: raw dev EER failure, raw T4 near miss, zNorm T11 frozen confirm.",
        "data_source": "FinalCandidate threshold table; ManuscriptPolish threshold-transfer section.",
        "metrics": [
            "raw dev EER threshold: FAR = 0.000328, FRR = 0.961905",
            "raw T4: FAR = 0.096880, FRR = 0.052381, balanced = 0.074631",
            "zNorm T11: FAR = 0.0725779967, FRR = 0.0714285714, balanced = 0.0720032841",
            "threshold = -2.097459635896624",
        ],
        "caption": "Threshold-transfer history. The final zNorm/T11 result is a frozen current-protocol diagnostic threshold-transfer pass.",
        "caveat": "Fresh held-out validation remains required before broader threshold-transfer claims.",
        "visual": "Grouped FAR/FRR bars, with the T11 bar visually balanced and labeled frozen confirm.",
        "drawing": "Can be generated from the threshold table; manual label polishing recommended.",
    },
]


def _render(spec: dict[str, object]) -> str:
    metrics = "\n".join(f"- {metric}" for metric in spec["metrics"])
    return f"""# {spec['title']}

## Purpose
{spec['purpose']}

## Panel Layout
{spec['panel_layout']}

## Data Source
{spec['data_source']}

## Exact Metrics To Display
{metrics}

## Caption Draft
{spec['caption']}

## Claim Caveat
{spec['caveat']}

## Suggested Visual Elements
{spec['visual']}

## Manual Drawing Or Table-generated
{spec['drawing']}
"""


def run() -> list[dict[str, str]]:
    outputs: list[dict[str, str]] = []
    for spec in FIGURE_SPECS:
        path = write_text(FIGURES_DIR / str(spec["file"]), _render(spec))
        outputs.append({"file": path, "purpose": str(spec["purpose"])})
    return outputs

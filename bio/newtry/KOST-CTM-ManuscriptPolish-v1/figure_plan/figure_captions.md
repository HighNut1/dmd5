# Figure Captions

**Figure 1.** Overview of the KOST-KG-H2-zNorm-T11 protected matcher pipeline. The figure should emphasize score preservation under correct-key alignment and strict key/tag rejection for wrong-key access.

**Figure 2.** Failure-driven development path showing how score distillation, protected quantization, sketching, orthogonal protection, key-gating, and zNorm/T11 thresholding led to the final current-protocol candidate.

**Figure 3.** Conceptual comparison of score geometry preservation. Orthogonal KOST is intended to preserve correct-key inner-product geometry better than lossy sketching or protected quantization.

**Figure 4.** Security diagnostic transition from KOST v1 to key-gated storage. The caption should state that unknown-key behavior depends on strict key/tag rejection and that leakage improvement is not zero leakage.

**Figure 5.** Frozen current-protocol threshold-transfer summary. zNorm/T11 fixes the diagnostic FAR/FRR balance observed in Phase2D, while fresh held-out validation remains required.

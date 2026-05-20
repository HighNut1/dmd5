# Binarization Ablation

This experiment checks whether the current CTM-chaotic pipeline benefits from hard sign binarization, or whether raw continuous embeddings / soft tanh templates perform better.

It compares full-template matching and CTM selected-dimension matching across continuous embedding, hard binary, and soft-binary tanh templates. It does not train, does not edit checkpoints, does not edit raw embeddings, and does not edit raw binary values.

The protected-template reference is the final Deploy-Refine D4 selector:

`D4_chaos_w0p3_0p7_eta0p04_G768_o6_b100`

Continuous or soft-binary CTM candidates are only considered replaceable if they improve stolen-key EER while passing unknown-key and revocation guardrails. Final conclusions must separate recognition performance, protected-template performance, stolen-key EER, unknown-key EER, revocation unlinkability, and whether the method is suitable as the paper's main result.

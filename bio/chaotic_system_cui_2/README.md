# KC-NCT: Key-Conditioned Neural Chaotic Transform

This directory contains the `chaotic_system_cui_2` implementation of a key-conditioned neural chaotic template transform for cancellable fingerprint biometrics.

The first version freezes the existing fingerprint embedding model and trains only the protected-template transform:

```text
z = E(x)
c, b = G(z, key)
```

`G` uses the embedding as the initial dynamical state and the user/version/master key as control parameters for a multi-step Logistic-like neural chaotic iteration.

## Default Data Source

The default config reuses exported ArcFace embeddings from:

```text
bio/chaotic_system_2/results/embeddings/train_embeddings.npz
bio/chaotic_system_2/results/embeddings/test_embeddings.npz
```

Run the export wrapper first to copy or regenerate caches:

```bash
python -m bio.chaotic_system_cui_2.pipeline.run_export_embeddings
```

## Training

```bash
python -m bio.chaotic_system_cui_2.pipeline.run_train_all
```

Stages:

1. `stage1_base`: identity + same-key matching + different-key separation.
2. `stage2_key_sep`: adds 1-bit key perturbation sensitivity.
3. `stage3_lya`: adds lightweight Lyapunov-style and decorrelation regularization.

## Evaluation

```bash
python -m bio.chaotic_system_cui_2.pipeline.run_eval_all
python -m bio.chaotic_system_cui_2.pipeline.compare_results
```

Reports include raw embedding baseline, same-key matching, unknown-key attack, stolen-key attack, revocation/unlinkability, and trajectory statistics.


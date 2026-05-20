# KC-NCT: Key-Conditioned Neural Chaotic Transform

`chaotic_system_cui_3` implements a key-conditioned neural chaotic template transform for cancellable fingerprint biometrics.

The pipeline freezes an existing fingerprint backbone, exports continuous embeddings, then trains only the protected-template transform:

```text
z = E(x)
c, b = G(z, key)
```

`G` uses `z` as the initial dynamical state and the user/version/master key as control parameters for a multi-step Logistic-like neural chaotic iteration.

## What changed in c3

- Default embedding source is `/root/autodl-tmp/cui/bio/models` ResNet34 hash backbone.
- Default exported feature is `z_prebinary` from the hash layer, 1024 dimensions.
- The chaos block adds CML-style neighbor coupling, a small input skip, and output normalization to preserve same-key matchability.
- Training adds warmup, pairwise geometry consistency, quantization margin, and variance-floor regularization.
- A non-chaotic MLP key-transform baseline is available via `--model-type mlp`.

## Export embeddings

```bash
python -m bio.chaotic_system_cui_3_v1.pipeline.run_export_embeddings
```

Default checkpoint:

```text
bio/checkpoints/stage_margin_decorr/stage_margin_decorr_v2_best.pth
```

Outputs:

```text
results/embeddings/train_embeddings.npz
results/embeddings/test_embeddings.npz
results/embeddings/meta.json
results/reports/kc_nct_raw_embedding.json
```

Alternative sources:

```bash
python -m bio.chaotic_system_cui_3_v1.embedding.export_embeddings --source-kind arcface
python -m bio.chaotic_system_cui_3_v1.embedding.export_embeddings --source-kind copy
python -m bio.chaotic_system_cui_3_v1.embedding.export_embeddings --embedding-source hash
python -m bio.chaotic_system_cui_3_v1.embedding.export_embeddings --embedding-source backbone
```

## Train KC-NCT

```bash
python -m bio.chaotic_system_cui_3_v1.pipeline.run_train_all
```

Stages:

1. `stage1`: identity + same-key matching + different-key separation.
2. `stage2`: adds 1-bit key perturbation sensitivity.
3. `stage3`: adds Lyapunov-style and decorrelation regularization.

## Train MLP baseline

```bash
python -m bio.chaotic_system_cui_3_v1.pipeline.run_train_all \
  --experiment-name mlp_key \
  --model-type mlp
```

## KC-NCT + CTM

The original `kc_nct` experiment is not CTM; it directly matches the KC-NCT binary output. A CTM hybrid is now available:

```text
z -> binary pool -> CTM key selects G bits -> Hamming match
```

Evaluate an existing checkpoint with CTM-style user/version bit selection:

```bash
python -m bio.chaotic_system_cui_3_v1.pipeline.run_eval_ctm_hybrid \
  --experiment-name kc_nct \
  --select-bits 384 \
  --template-mode nct_binary
```

Available CTM template modes:

- `nct_binary`: use the KC-NCT binary output as the CTM bit pool.
- `raw_binary`: use the exported raw hash sign bits as the CTM bit pool.
- `raw_xor_key_mask`: use raw hash sign bits, then XOR a key/version-only KC-NCT chaos mask before CTM selection.
- `raw_xor_nct_mask`: use raw hash sign bits, then XOR the sample-dependent KC-NCT mask.

The most stable fusion so far is `raw_xor_key_mask`: it preserves the strong raw CTM Hamming structure while using KC-NCT as a cancellable key/version chaos mask.

For a `G=512` CTM comparison with a 1024-bit pool:

```bash
python -m bio.chaotic_system_cui_3_v1.train.train_stage1_base \
  --experiment-name kc_nct_ctm1024_binstrong \
  --template-dim 1024 \
  --epochs 12 \
  --input-skip 0.05 \
  --quant-input-skip 0.0 \
  --ctm-train-bits 512 \
  --best-metric binary_eer \
  --lambda-same 0.5 \
  --lambda-triplet 0.2 \
  --lambda-consistency 0.05 \
  --lambda-binary-triplet 2.0 \
  --lambda-binary-diff 1.0 \
  --lambda-bit-balance 0.1 \
  --margin-binary-triplet 0.45 \
  --margin-binary-diff-key 0.48

python -m bio.chaotic_system_cui_3_v1.pipeline.run_eval_ctm_hybrid \
  --experiment-name kc_nct_ctm1024_binstrong \
  --select-bits 512 \
  --template-mode raw_xor_key_mask \
  --distance-mode hamming
```

To reproduce the current best result, first export the stronger `best_hashing_model.pth` prebinary source, then evaluate confidence-weighted CTM:

```bash
python -m bio.chaotic_system_cui_3_v1.embedding.export_embeddings \
  --source-checkpoint bio/checkpoints/best_hashing_model.pth \
  --embedding-source prebinary \
  --train-output bio/chaotic_system_cui_3/results/embeddings_best_hash/train_embeddings.npz \
  --test-output bio/chaotic_system_cui_3/results/embeddings_best_hash/test_embeddings.npz \
  --meta-output bio/chaotic_system_cui_3/results/embeddings_best_hash/meta.json

python -m bio.chaotic_system_cui_3_v1.pipeline.run_eval_ctm_hybrid \
  --experiment-name kc_nct_ctm1024_binstrong \
  --embeddings-path bio/chaotic_system_cui_3/results/embeddings_best_hash/test_embeddings.npz \
  --select-bits 736 \
  --template-mode raw_xor_key_mask \
  --distance-mode confidence_hamming \
  --selector-mode random \
  --confidence-power 1.25
```

The CTM-aware losses can train against a random `--ctm-train-bits` subset to mimic CTM during training. Strong binary triplet weights are not always better: the current run shows `nct_binary` improves some attack separation but still hurts same-key/stolen-key EER. The safer direction is raw hash bits for matchability plus KC-NCT key mask for revocation and unknown-key protection.

Current summary:

```text
results/ctm_optimization_summary.csv
results/ctm_optimization_summary.json
results/ctm_optimization_summary_v2.csv
results/ctm_optimization_summary_v2.json
results/ctm_optimization_summary_v3.csv
results/ctm_optimization_summary_v3.json
```

Best current fusion:

```text
best_hashing_model prebinary
raw_hash_xor_kcnct_key_mask
G                    : 736
distance             : confidence_hamming
selector             : random CTM
confidence power     : 1.25
basic CTM EER        : 0.0036%
unknown-key EER      : 0.000%
stolen-key/same-key EER: 8.621%
basic intra weighted distance: 0.120991
basic impostor weighted distance: 0.500085
revocation unlinkability score: 0.376927
```

Reliability-pool selectors were tested (`reliable_pool`, `reliable_weighted`) using train-set bit reliability. They did not beat random CTM: high-reliability pools reduce some genuine distances, but also reduce impostor randomness. The current best keeps random CTM selection and optimizes the confidence weighting shape instead.

Best standard-Hamming fusion remains useful for direct comparison:

```text
best_hashing_model prebinary
raw_hash_xor_kcnct_key_mask
G                    : 768
distance             : hamming
basic CTM EER        : 0.920%
unknown-key EER      : 0.460%
stolen-key/same-key EER: 8.079%
basic intra flip rate: 0.267414
basic impostor Hamming mean: 0.499345
```

## Evaluate

```bash
python -m bio.chaotic_system_cui_3_v1.pipeline.run_eval_all
python -m bio.chaotic_system_cui_3_v1.pipeline.run_eval_all --experiment-name mlp_key
python -m bio.chaotic_system_cui_3_v1.pipeline.compare_results --experiment-names kc_nct mlp_key
```

Reports include raw embedding baseline, same-key matching, unknown-key attack, stolen-key attack, revocation/unlinkability, and trajectory statistics.

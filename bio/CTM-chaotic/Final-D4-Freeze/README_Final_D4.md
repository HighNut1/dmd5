# Final D4 Freeze

This directory freezes the final D4 hard-binary CTM candidate. It is not a new experiment or a new parameter search.

## Candidate

- Candidate: `D4_chaos_w0p3_0p7_eta0p04_G768_o6_b100`
- Short name: `D4_hard_binary_CTM_final`
- Embedding: `iter2_mix_embedding`
- Test embedding: `/root/autodl-tmp/cui/bio/chaotic_system_cui_3_v2_KC-NCT-improve/results/embeddings/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6/test_embeddings.npz`
- Train embedding: `/root/autodl-tmp/cui/bio/chaotic_system_cui_3_v2_KC-NCT-improve/results/embeddings/v1_protocol_hardmine_iter2_mix_te_l020_m030_pa05_pb8_lr1e6/train_embeddings.npz`

## Frozen Parameters

- `w_conf = 0.3`
- `w_stab = 0.7`
- `eta = 0.04`
- `G = 768`
- `map_type = chebyshev`
- `order = 6`
- `burn_in = 100`
- `fix_mode = stable_fixed_rank`
- `binarization = hard_sign`
- `distance = confidence_weighted_hamming`
- `confidence = abs(raw_embedding)`
- `confidence_power = 2.0`
- `normalize_method = rank_percentile`

## Binary Template

The template is frozen as `hard_binary = raw_embedding >= 0` with threshold `0` and binary length `1024`.
It keeps hard-binary templates because the final security and deploy checks pass without switching to continuous or soft-binary matching.

## Reliability

Reliability is train-only:

```text
score_i = 0.3 * rank_percentile(train_confidence_mean_i)
        + 0.7 * rank_percentile(train_genuine_stability_i)
train_confidence_mean_i = mean(abs(train_embedding[:, i]))
train_genuine_stability_i = 1 - train_genuine_flip_rate_i
```

It does not use test-global reliability, random reliability, shuffled reliability, constant reliability, or any hidden index prior.

## Selector

The selector is a reliability-aware Chebyshev chaotic CTM selector with stable fixed rank fusion.

- If reliability is constant, it falls back to pure chaos.
- Reliability ties use average rank.
- It does not use bit-index tie-break.
- It does not use old current rank_fusion.
- It does not allow hidden low-index prior.

## Matching

Matching uses `confidence_weighted_hamming` over `hard_binary[selected_bits]`.
Confidence is `abs(raw_embedding)`, raised with `confidence_power = 2.0`, with per-sample mean normalization.
Smaller distance is more similar.

## Explicit Non-Use

- No KC-NCT is used here.
- No KeyEncoder is used.
- No NeuralChaosBlock is used.
- No confidence gate is used.
- No trainable chaos block is used.
- No test-global reliability is used.
- No old current rank_fusion is used.
- No hidden bit-index tie-break is used.
- No continuous or soft-binary template is used.
- No model training, checkpoint change, raw embedding change, or raw binary change is performed.

## Main Frozen Result

- Full1024 hard-binary EER: `0.07816091954022988`
- D4 stability large_30 stolen-key EER: `0.07294471811713191`
- D4 stability large_50 stolen-key EER: `0.07290311986863711`
- D4 stability large_100 stolen-key EER: `0.07289326765188835`
- Unknown-key EER: `0.0`
- Revocation unlinkability: `0.4090328508615494`
- Multi-prefix large_100 mean: `0.07300656814449918`

## Why It Replaces R7

R7 original stability large_100 is `0.07398357963875206`.
Final D4 stability large_100 is `0.07289326765188835`, with `D4 - R7 = -0.0010903119868637123`.
D4 improves all four frozen prefixes while preserving the unknown-key and revocation guardrails.

## Next Step

Paper-Results should read this directory as the single frozen source for the final D4 candidate.

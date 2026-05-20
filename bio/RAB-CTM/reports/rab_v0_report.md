# RAB-v0 Report

RAB-v0 is a no-training diagnostic. It uses the existing Final-D4 embedding resource and treats the 1024-bit hard-binary code as 16 contiguous 64-bit block proxies. This is not yet a learned region tokenizer; it tests whether block-local error sets are complementary enough to justify the heavier RAB model.

- Final-D4 reference EER: 0.07289326765188835
- Recomputed static-mask global EER: 0.07323481116584563
- Full1024 hard-binary EER: 0.07955665024630544
- Best block: 7 with EER 0.10164203612479474
- Best global+region probe: global+best_multi_region / top3 / alpha=0.3 with EER 0.06592775041050902

The feature-map and patch-proxy branches are implemented as optional future diagnostics, but this default run kept v0 on reproducible cached embeddings so the subsequent v1-v3 experiments share the exact same protocol and pair ordering.

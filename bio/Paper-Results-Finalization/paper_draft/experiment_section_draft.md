# Experiment Section Draft

## 1. Dataset and protocol

Dataset, train/test partition, and protocol details should be filled in here according to the final experimental setup. The current draft assumes a fingerprint verification setting with a binary hashing backbone and protected-template evaluation under stolen-key, unknown-key, and revocation protocols.

## 2. Main comparison

We compare the proposed Reliability-aware Chaotic CTM against several protected-template baselines, including Random CTM, PRNG CTM, Pure Chaos CTM, Confidence-based CTM, and Confidence-Stability CTM, together with the raw 1024-bit hard-binary baseline.

The main result is not that the proposed method attains the smallest possible stolen-key EER among all explored variants. Rather, it is the only final candidate that remains deploy-feasible under the joint guardrails used in this work.

## 3. Unknown-key audit

To evaluate security beyond threshold-specific observations, we perform an unknown-key audit that reports unknown-key EER, bootstrap confidence intervals, and fixed-threshold unknown FAR. This audit is crucial for interpreting low-EER post-processing variants correctly.

## 4. Pareto analysis

We organize the methods under a Pareto analysis spanning authentication performance, unknown-key security, revocation, overlap behavior, and structural stability. This reveals that low authentication error alone is not sufficient as a final selection rule.

## 5. RawBinary tradeoff

We also analyze several RawBinary refinement variants, including Stable Freeze-BN Refinement, Light Tail-ranking Refinement, interpolation points, and ultra-light tail refinement. These variants enrich the safe frontier but do not produce a new deploy candidate. Their main value is to reveal a tradeoff between overlap reduction and protected-template discriminability.

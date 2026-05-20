# Introduction Draft

Fingerprint biometric template protection is often framed as an authentication problem, but in practice it is a constrained multi-objective problem. A usable cancelable template must preserve verification performance, resist unknown-key attacks, remain revocable under key changes, and avoid unstable structural transformations that make the protected representation fragile.

This tension becomes especially visible in binary hashing pipelines. Because the underlying representation is discrete, seemingly helpful refinements can improve one metric while quietly harming others. In our experiments, several variants reduce stolen-key EER, but some of them simultaneously increase unknown-key risk, degrade overlap behavior, or introduce structural drift. These observations make it difficult to justify a final method using a single headline number alone.

In this work, we focus on a reliability-aware chaotic protected-template construction for binary fingerprint hashing. The central idea is simple: train-only evidence about bit reliability should influence which bits are selected into the protected template, and the selected template should be matched with a confidence-weighted Hamming rule rather than a purely uniform binary metric. This yields a deployable method that remains interpretable and compatible with a hard-binary template pipeline.

Our study also emphasizes evaluation methodology. We complement main authentication experiments with an unknown-key security audit and a Pareto frontier analysis. These tools let us distinguish between a method that merely looks good on one axis and a method that is actually safe and usable under joint constraints.

The final outcome is intentionally modest and honest. The proposed Reliability-aware Chaotic CTM is not the absolute lowest-EER point in the entire search space. However, it is the method that best balances authentication, unknown-key security, revocability, and deployability under the current protocol. We believe this is the more meaningful criterion for cancelable fingerprint template design.

from __future__ import annotations

from pathlib import Path

from collect_final_results import PAPER_DRAFT_DIR, write_text


def write_paper_draft_sections() -> list[str]:
    PAPER_DRAFT_DIR.mkdir(parents=True, exist_ok=True)

    contents = {
        "paper_outline.md": """# Paper Outline

Title:
Reliability-aware Chaotic Cancelable Templates for Fingerprint Binary Hashing

Sections:
1. Introduction
2. Related Work
3. Method
4. Experiments
5. Discussion
6. Conclusion
""",
        "abstract_draft.md": """# Abstract Draft

Fingerprint biometric template protection must jointly optimize authentication accuracy, unknown-key security, revocability, and structural stability, yet many reported improvements are still judged mainly by a single error metric. We present a cancelable template framework for binary hashing that combines train-only bit reliability estimation, reliability-aware chaotic bit selection, and confidence-weighted Hamming matching. The method starts from a 1024-bit hard-binary fingerprint template and derives a protected template without using test-time global statistics. In the final configuration, the proposed Reliability-aware Chaotic CTM remains deploy-feasible under the joint security guardrails used in this work. We further analyze competing variants through an unknown-key security audit and a Pareto tradeoff study. The audit shows that a low-EER post-processing variant can obtain a smaller stolen-key error while still failing the unknown-key security guardrail and exhibiting structural drift. The Pareto analysis also reveals a tradeoff between overlap reduction and protected-template discriminability in RawBinary refinement. These results support a broader conclusion: for fingerprint binary hashing, low authentication EER alone is not sufficient to justify a final cancelable template design. Instead, the proposed method provides a more balanced solution under unknown-key security, revocability, and deployability constraints.
""",
        "introduction_draft.md": """# Introduction Draft

Fingerprint biometric template protection is often framed as an authentication problem, but in practice it is a constrained multi-objective problem. A usable cancelable template must preserve verification performance, resist unknown-key attacks, remain revocable under key changes, and avoid unstable structural transformations that make the protected representation fragile.

This tension becomes especially visible in binary hashing pipelines. Because the underlying representation is discrete, seemingly helpful refinements can improve one metric while quietly harming others. In our experiments, several variants reduce stolen-key EER, but some of them simultaneously increase unknown-key risk, degrade overlap behavior, or introduce structural drift. These observations make it difficult to justify a final method using a single headline number alone.

In this work, we focus on a reliability-aware chaotic protected-template construction for binary fingerprint hashing. The central idea is simple: train-only evidence about bit reliability should influence which bits are selected into the protected template, and the selected template should be matched with a confidence-weighted Hamming rule rather than a purely uniform binary metric. This yields a deployable method that remains interpretable and compatible with a hard-binary template pipeline.

Our study also emphasizes evaluation methodology. We complement main authentication experiments with an unknown-key security audit and a Pareto frontier analysis. These tools let us distinguish between a method that merely looks good on one axis and a method that is actually safe and usable under joint constraints.

The final outcome is intentionally modest and honest. The proposed Reliability-aware Chaotic CTM is not the absolute lowest-EER point in the entire search space. However, it is the method that best balances authentication, unknown-key security, revocability, and deployability under the current protocol. We believe this is the more meaningful criterion for cancelable fingerprint template design.
""",
        "method_section_draft.md": """# Method Section Draft

## 1. Baseline binary fingerprint hash

Let an input fingerprint image be denoted by x. A binary hash network produces a latent vector z in R^d and a 1024-bit hard-binary template b in {-1, +1}^1024 after hard-sign binarization. This raw template acts as the baseline cancelable representation before protected-template selection.

## 2. Train-only bit reliability estimation

For each bit position i, we estimate a reliability score r_i using training data only. The score combines two sources of evidence:

- confidence: the average absolute activation magnitude at bit i
- stability: the empirical bit-flip tendency of bit i under genuine variation

The goal is not to estimate reliability on the test set, but to build a stable prior over which bits are more trustworthy for protected matching.

## 3. Chaotic key-driven bit selection

Given a user key k, we generate a chaotic sequence and use it to rank or sample candidate positions. Reliability acts as a modulation term: the final selected protected-template subset should depend on both the key and the train-only reliability profile. This yields a protected template that is key-conditioned but not purely random.

## 4. Confidence-weighted Hamming

Matching is performed with confidence-weighted Hamming rather than plain Hamming distance. If w_i denotes the weight associated with selected bit i, the similarity score can be written as

S(x_a, x_b) = sum_i w_i * 1[b_i^(a) = b_i^(b)].

This weighting emphasizes bits that are not only key-selected, but also more reliable under the training protocol.

## 5. Algorithm sketch

1. Train a binary fingerprint hashing network and export the hard-binary embedding.
2. Estimate bit reliability using training-only confidence and genuine stability statistics.
3. Use a chaotic key-driven selector to generate the protected subset.
4. Match protected templates with confidence-weighted Hamming.
5. Evaluate authentication, unknown-key security, revocation, and structural stability jointly.

## 6. Notation

- x: input fingerprint image
- z: continuous latent embedding
- b: 1024-bit hard-binary template
- r_i: reliability of bit i
- k: user key
- S_k: chaotic key-driven selected subset under key k
- w_i: confidence-derived bit weight

## 7. Practical note

The final method deliberately avoids test-time global statistics and does not depend on strong post-processing modules. This design choice supports deployment realism and reduces the chance that a low-EER variant wins by introducing hidden structural side effects.
""",
        "experiment_section_draft.md": """# Experiment Section Draft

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
""",
        "discussion_draft.md": """# Discussion Draft

## 1. Why low EER is not enough

The strongest practical lesson from this study is that a smaller stolen-key EER does not automatically imply a better protected-template method. In particular, the low-EER post-processing variant shows that a one-dimensional improvement can coexist with worse unknown-key behavior and obvious structural drift.

## 2. Why fixed unknown FAR=0 is still not enough for PostLow

The fact that fixed unknown FAR is zero at one audited threshold must be interpreted carefully. It only tells us that no misaccept was observed at that threshold under that operating condition. It does not prove that the broader unknown-key distribution is safe. In our setting, the unknown-key bootstrap confidence interval remains above the target guardrail, so PostLow cannot be selected as the final method.

## 3. Why RawBinary refine stops here

Tail-v2 covers short-range interpolation and ultra-light micro-training between the two most informative RawBinary tradeoff points. This search does not produce a new deploy or near-deploy candidate. Continuing to Tail-v3 would therefore add tuning cost without changing the underlying conclusion.

## 4. Limitations

- The current study still focuses on a limited dataset/protocol scope.
- Some method variants are informative mainly as counterexamples rather than deployable competitors.
- A stronger future direction may require CTM-aware hash retraining rather than local post-hoc refinement.
""",
        "conclusion_draft.md": """# Conclusion Draft

We presented a reliability-aware chaotic protected-template method for fingerprint binary hashing and evaluated it under authentication, unknown-key security, revocation, and structural stability constraints. The final evidence shows that Reliability-aware Chaotic CTM is the most balanced deploy-feasible solution among the explored variants. It also shows that lower authentication EER alone is not a sufficient selection rule: the low-EER post-processing variant remains an informative but infeasible counterexample, and RawBinary tail refinement ultimately converges to a Pareto tradeoff rather than a better final method. Future work should focus on CTM-aware retraining rather than continuing the current tail-refine line.
""",
    }

    written: list[str] = []
    for file_name, text in contents.items():
        path = PAPER_DRAFT_DIR / file_name
        write_text(path, text)
        written.append(str(path))
    return written


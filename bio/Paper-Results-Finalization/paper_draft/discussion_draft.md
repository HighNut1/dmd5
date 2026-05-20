# Discussion Draft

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

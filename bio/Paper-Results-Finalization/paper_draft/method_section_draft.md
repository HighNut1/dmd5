# Method Section Draft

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

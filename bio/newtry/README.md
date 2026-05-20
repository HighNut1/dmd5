# newtry Experiment Sandbox

This directory is the clean sandbox for new performance-improvement attempts.

## Rules

- Each attempt lives in its own scheme directory.
- Old experiment directories are read-only inputs.
- Final-D4 remains the main frozen reference:
  - baseline frozen D4 EER: `0.07289326765188835`
  - full1024 gate EER: `0.07816091954022988`
  - allpairs EER: `0.0927801724137931`
  - unknown-key EER guardrail: `<= 0.001`
  - revocation guardrail: `>= 0.396`
- A scheme is only interesting if it improves Final-D4 without breaking full1024/allpairs/security guardrails.

## Current Schemes

- `HeadMarginDecorr-v1`: lightweight front-end refinement from the aligned iter2_mix checkpoint.


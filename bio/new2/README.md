# bio/new2

This directory contains new single-input, dual-backbone biometric hashing ideas
inspired by the gap between unimodal and multimodal performance in the paper.

Methods:

- `dual_resnet_concat`: two branches produce half-length codes and are fused by concatenation.
- `dual_resnet_gated`: two branches produce full-length codes and a learned gate mixes them bit-wise.
- `dual_resnet_interact`: two branches are fused with concat, absolute difference, and Hadamard product.

Each method is self-contained in its own folder with:

- `config.py`
- `model.py`
- `train.py`
- `test.py`

Typical usage:

```bash
python bio/new2/dual_resnet_concat/train.py
python bio/new2/dual_resnet_concat/test.py
```

For a quick smoke pass without downloading pretrained weights:

```bash
python bio/new2/dual_resnet_concat/train.py --epochs 1 --max-batches 1 --no-pretrained
python bio/new2/dual_resnet_concat/model.py
```

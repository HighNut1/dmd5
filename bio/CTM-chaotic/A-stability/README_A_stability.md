# CTM-chaotic/A-stability

This experiment validates the stability of the best Scheme A chaos-guided CTM bit selectors.

It keeps the same main pipeline as Scheme A:

```text
raw embedding
-> raw binary = sign(raw embedding)
-> raw confidence = abs(raw embedding)
-> CTM G = 768
-> confidence-weighted Hamming
```

Only the CTM selected bit indices change. The script does not train a model, does not modify embeddings or binary codes, does not use KC-NCT, KeyEncoder, NeuralChaosBlock, confidence selector, confidence gate, or a trainable chaos block.

Run:

```bash
python /root/autodl-tmp/cui/bio/CTM-chaotic/A-stability/run_ctm_chaotic_A_stability.py
```

Outputs:

```text
/root/autodl-tmp/cui/bio/CTM-chaotic/A-stability/results/ctm_chaotic_A_stability_summary.csv
/root/autodl-tmp/cui/bio/CTM-chaotic/A-stability/results/ctm_chaotic_A_stability_summary.json
/root/autodl-tmp/cui/bio/CTM-chaotic/A-stability/results/ctm_chaotic_A_stability_aggregate.csv
/root/autodl-tmp/cui/bio/CTM-chaotic/A-stability/results/ctm_chaotic_A_stability_aggregate.json
```

The `chaos_sequence_utils.py` file is copied from Scheme A so the A-best selectors are reproducible.

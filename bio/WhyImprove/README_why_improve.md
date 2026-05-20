# WhyImprove

Raw embedding attribution experiment for the current best protocol-aligned result.

Safety mode:

- Writes are restricted to `/root/autodl-tmp/cui/bio/WhyImprove` by `assert_inside_why`.
- Existing source/model/checkpoint directories are read-only inputs.
- KC-NCT is not trained.
- KeyEncoder and NeuralChaosBlock are not modified.
- Hard mining is intentionally disabled.

Main command:

```bash
cd /root/autodl-tmp/cui/bio/WhyImprove
python run_why_improve_attribution.py --groups core
```

Outputs:

- `results/why_improve_attribution_summary.csv`
- `results/why_improve_attribution_summary.json`
- `configs/R*.yaml`
- `checkpoints/R*/`
- `embeddings/R*_test_embeddings.npz`
- `reports/*`

Important reproduction note:

The historical E3 recipe was found in:

`/root/autodl-tmp/cui/bio/chaotic_system_cui_3_v2_KC-NCT-improve/checkpoints/v1_softsame_E3_l060_proto030_anchor008_g22to28_lr1e7/v1_softsame_E3_l060_proto030_anchor008_g22to28_lr1e7_history.json`

That history reports an E2 continuation checkpoint and protocol-hardmine terms. This experiment follows the new constraints and starts from `/root/autodl-tmp/cui/bio/checkpoints/best_hashing_model.pth` with hard mining disabled, so `R1_full_recipe` is a restricted approximate reproduction unless explicitly changed later.

# KC-NCT Effect Retest

Strict read-only retest of whether KC-NCT improves the current raw embedding protocol.

Safety rule:

- Inputs are read from existing experiment/model/checkpoint directories.
- Outputs and caches are written only under `/root/autodl-tmp/cui/bio/KC-NCT_effect_retest`.
- No training is performed.
- No existing checkpoint, model, source, or prior result file is modified.

Main command:

```bash
cd /root/autodl-tmp/cui/bio/KC-NCT_effect_retest
PYTHONDONTWRITEBYTECODE=1 python run_kcnct_effect_retest.py
```

Outputs:

- `results/kcnct_effect_retest_summary.csv`
- `results/kcnct_effect_retest_summary.json`
- `cache/*_own_outputs.npz`

The main comparison uses `G=768`, `num_ctm_seeds=10`, `seed_prefix=stability`, `selector_mode=random`, `confidence_power=2.0`, and per-record mean-normalized absolute confidence to match the previously verified protocol alignment.

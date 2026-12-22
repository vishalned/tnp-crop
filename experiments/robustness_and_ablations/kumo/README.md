# exp_17: Kumo Tabular, zero-shot and continued on WOFOST

**Question.** Does continued pretraining on WOFOST also help another tabular foundation model of the same size?

**Setup.**
- **Model:** NVIDIA Kumo Tabular, small regressor (28.5M parameters, HF `nvidia/Kumo-Tabular` v1.0.1, package
  `structured-data-models` 0.4.0).
- **Adapter:** `nanotabicl/kumo.py`. It applies Kumo's own feature preprocessing (standardise on the context rows, clip at ±100,
  ClipSigma(4, log)) and uses its 999-quantile output, so the training loop, pinball loss and target standardisation are the same as for
  TabICLv2. `init: kumo` in `configs/model/kumo_small.yaml`.
- **Training:** `configs/experiment/exp_17_kumo_continued.yaml`, the exact exp_8 recipe: the same table (irrigation map + TSUM),
  log-uniform sampler, 2000 steps x 8 tables, lr 1e-5, seeds 0-2. No SCM control.
- **Benchmark:** EU maize, 18 countries, single pass (Kumo's default inference is an ensemble over column orders; single pass keeps it
  comparable with TabICL default single).
- **Environment:** sdm needs torch >= 2.7, but the CY-Bench poetry env has 2.6. The Kumo benchmark jobs therefore run in a separate
  environment, `/projects/prjs1788/tnp-crop/venvs/cybench-kumo`: the CY-Bench packages plus torch 2.14 and sdm
  (`scripts/slurm/run_europe_venv.sh`, `VENV=` in `submit_generalization_eval.sh`). All other models ran on torch 2.6.

**Results** (mean over 18 countries):

| Model | NRMSE | R² | spatial r | temporal r | anomaly r |
|---|---|---|---|---|---|
| TabICL default | 0.214 | -0.075 | 0.69 | 0.61 | 0.30 |
| Our model (TabICLv2 continued) | 0.200 | 0.079 | 0.76 | 0.70 | 0.39 |
| Kumo zero-shot | 0.197 | 0.111 | 0.77 | 0.61 | 0.33 |
| Kumo continued (3 seeds) | 0.198 ± 0.001 | 0.122 | 0.78 | 0.55 | 0.33 |

**Conclusion.**
- **Kumo zero-shot is a strong baseline.** It is as good as our model on NRMSE and better on R² and spatial r, but clearly worse on
  the year-to-year signal (temporal r 0.61 vs 0.70, anomaly r 0.33 vs 0.39).
- **Continued WOFOST pretraining does not help Kumo.** NRMSE is unchanged, and temporal r drops from 0.61 to 0.55.
- **For TabICLv2 the same recipe gives the gain** (0.214 to 0.200). So the benefit of the exact exp_8 recipe is specific to the model,
  or the recipe would need tuning for Kumo; lr 1e-5 was taken from TabICLv2 unchanged.

Figure: `figures/kumo.png`. Order sensitivity of Kumo: `experiments/robustness_and_ablations/modality_order`.

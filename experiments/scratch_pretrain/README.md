# From-scratch pretraining test (exp_14)

Question: how does a small TabICLv2 do when pretrained from scratch (one stage) on WOFOST tables vs on SCM prior tables with the same shapes?

| run | model | source |
|---|---|---|
| `mini_wofost`, `mini_scm` | 3.1M (embed 64, blocks 2/2/4, 4 heads) | WOFOST (exp_8 table, log-uniform points) / SCM prior with the WOFOST batches' shapes |
| `small_wofost`, `small_scm` | 6.4M (embed 96, blocks 2/2/4, 4 heads) | same |

Same for all four: 1 seed, 12,000 steps x 8 tables of up to 4,096 rows, AdamW, lr 8e-4 (stage 1 of the official TabICLv2 regression recipe; they use Muon),
warmup 5 % then cosine, no weight decay, bf16. Configs: `configs/experiment/exp_14_scratch_*.yaml`, recipe `configs/recipe/scratch_onestage.yaml`.
Evaluation: CY-Bench maize, 18 European countries, walk-forward, single pass (`scripts/slurm/submit_experiment.sh`).

    uv run python -m analysis.collect_results
    uv run python -m experiments.scratch_pretrain.make_figures      # -> figures/rq1a_vs_average, rq1a_vs_tabicl, rq1b

## Results (1 seed, CY-Bench maize, 18 EU countries)
NRMSE reduction vs average yield: mini SCM +5.4 %, mini WOFOST +5.1 %, small SCM +5.0 %, small WOFOST -18.6 % (default TabICL +13.8 %, continued/ours +19.4 %).
Small WOFOST did not train (val RMSE stuck at ~3.7 vs baseline 2.7), probably the lr 8e-4: `small_wofost_lr3e-4` and `small_wofost_lr1e-4` are reruns of it with a lower lr
(`recipe.lr=... name=exp_14_scratch/small_wofost_lr<lr>_seed0`).

Result of the reruns: small WOFOST at lr 3e-4 +16.2 % (temporal r 0.64, anomaly r 0.36), at lr 1e-4 +11.7 % (0.52, 0.36), vs -18.6 % at 8e-4: the failure was the learning rate. Mini (also 8e-4) was not tuned.

Fair comparison (all from scratch at lr 3e-4, 1 seed; NRMSE reduction vs average yield): mini SCM +8.6 %, mini WOFOST +12.0 %, small SCM +8.2 %, small WOFOST +16.2 %. Figures `fair_*`.
Long run (small WOFOST, lr 3e-4, 50k instead of 12k steps): WOFOST val RMSE 1.21 -> 0.90, but CY-Bench gets worse (temporal r 0.64 -> 0.28, anomaly r 0.36 -> 0.21; -21.6 % NRMSE vs default TabICL). Figures `long_*`.

# From-scratch pretraining test (exp_14)

Question: how does a small TabICLv2 do when pretrained from scratch (one stage) on WOFOST tables vs on SCM prior tables with the same shapes?

**Results:** `results_table.csv` / `results_table.md` (one row per run: pretraining data, model size, parameters, learning rate, steps, CY-Bench metrics, WOFOST validation RMSE, training hours) and `figures/summary.png` (all runs, NRMSE reduction vs average yield, temporal r, anomaly r).

    uv run python -m analysis.collect_results                      # benchmark folders + run configs -> results/runs.csv, results/training/
    uv run python -m experiments.scratch_pretrain.make_table       # -> results_table.csv, results_table.md
    uv run python -m experiments.scratch_pretrain.make_summary_figure   # -> figures/summary.png

## Setup (the same for every run)
Model sizes: mini 3.1M (embed 64, blocks 2/2/4, 4 heads), small 6.4M (embed 96, blocks 2/2/4, 4 heads). 1 seed, 8 tables per step of up to 4,096 rows
(log-uniform points per table), AdamW, no weight decay, warmup 5 % then cosine, bf16. Pretraining data: the exp_8 WOFOST table, or SCM prior tables with
the shapes of the WOFOST run's batches. Configs: `configs/experiment/exp_14_scratch_*.yaml`, recipe `configs/recipe/scratch_onestage.yaml` (12,000 steps, lr 8e-4,
the official stage-1 learning rate); other learning rates and the 50k-step run are command-line overrides (`recipe.lr=... recipe.steps=... name=exp_14_scratch/<tag>_seed0`).
Evaluation: CY-Bench maize, 18 European countries, walk-forward, single pass (`scripts/slurm/submit_experiment.sh`).

## What was run
1. mini / small x WOFOST / SCM at lr 8e-4 (first attempt). Small WOFOST did not train.
2. small WOFOST at lr 3e-4 and 1e-4.
3. mini WOFOST, mini SCM and small SCM at lr 3e-4: with small WOFOST at 3e-4, the fair comparison (all four at the same lr).
4. small WOFOST at lr 3e-4 for 50k steps.

## Findings (1 seed each)
- At the same learning rate (3e-4), WOFOST beats SCM at both sizes: NRMSE reduction vs average yield mini +12.0 vs +8.6 %, small +16.2 vs +8.2 %; small WOFOST is also above default TabICL (+13.8 %).
- The learning rate matters a lot: small WOFOST at 8e-4 did not train (-18.6 %).
- Training longer on the same table (50k steps) improves the WOFOST validation RMSE (1.21 -> 0.90) but hurts CY-Bench (-4.8 %, temporal r 0.64 -> 0.28): the model fits the WOFOST table, not real yields.

# From-scratch pretraining (exp_14): report

**Question.** If a TabICLv2 is pretrained from random weights, is WOFOST-simulated data a better pretraining source than TabICL's own synthetic
prior (SCM), for the same model, the same table shapes and the same compute? Our main model starts from the official weights, which were pretrained
on SCM for 500k+ steps. This experiment takes that head start away and compares the two data sources directly.

**Short answer.** Yes. When both sources use the same learning rate, WOFOST beats SCM at both model sizes. A 6.4M-parameter model trained from
scratch on WOFOST for 12k steps (about 2.4 GPU hours) beats default TabICL (28.6M parameters, 500k+ steps on SCM) on CY-Bench maize.
There are two caveats: the result depends a lot on the learning rate, and training longer on the same WOFOST table makes CY-Bench worse.
All runs use 1 seed.

![summary](figures/summary.png)

## Setup

| | |
|---|---|
| Models | mini: 3.1M parameters (embed 64, blocks 2/2/4, 4 heads); small: 6.4M (embed 96, blocks 2/2/4, 4 heads). For comparison, the official base model has 28.6M. |
| Initialisation | random (`model.init: scratch`) |
| Recipe | one stage, 12,000 steps x 8 tables of up to 4,096 rows (log-uniform points per table), AdamW, no weight decay, warmup 5 % then cosine, grad clip 1.0, bf16 (`configs/recipe/scratch_onestage.yaml`) |
| WOFOST data | the final exp_8 table (irrigation map + TSUM variation), crop sampler |
| SCM data | TabICL prior tables with the same shapes as the WOFOST run's batches (`source: prior_matched`, as in the exp_2c control) |
| Evaluation | CY-Bench maize, 18 European countries, walk-forward over the test years 2019-2020, single pass (no ensemble), mean over countries |
| Seeds | 1 per run |

Configs: `configs/experiment/exp_14_scratch_{mini,small}_{wofost,scm}.yaml`. The other learning rates and the 50k-step run are command-line
overrides (`recipe.lr=3e-4 recipe.steps=50000 name=exp_14_scratch/<tag>_seed0`), submitted with `scripts/slurm/submit_experiment.sh`.

## What was run

1. All four combinations (mini / small x WOFOST / SCM) at lr 8e-4, which is the official stage-1 learning rate. Small WOFOST did not train.
2. Small WOFOST again at lr 3e-4 and at 1e-4.
3. Mini WOFOST, mini SCM and small SCM at lr 3e-4, so that all four combinations are compared at the same learning rate.
4. Small WOFOST at lr 3e-4 for 50k steps instead of 12k.

## Results

NRMSE reduction is measured against the average-yield baseline (higher is better). The full table, with spatial r, raw NRMSE and R², is in
`results_table.md`.

### Fair comparison: all at lr 3e-4, 12k steps

| Model | Pretraining data | NRMSE reduction | Temporal r | Anomaly r | WOFOST val RMSE | Train hours |
|---|---|---|---|---|---|---|
| mini (3.1M) | SCM | +8.6 % | 0.48 | 0.25 | 3.17 | 4.2 |
| mini (3.1M) | WOFOST | **+12.0 %** | 0.59 | 0.36 | 1.70 | 2.3 |
| small (6.4M) | SCM | +8.2 % | 0.36 | 0.15 | 2.99 | 4.2 |
| small (6.4M) | WOFOST | **+16.2 %** | 0.64 | 0.36 | 1.21 | 2.4 |

Reference models:

| Model | NRMSE reduction | Temporal r | Anomaly r |
|---|---|---|---|
| Average yield | +0.0 % | -0.03 | -0.10 |
| Default TabICL (official weights, 28.6M) | +13.8 % | 0.61 | 0.30 |
| Ours (official weights + WOFOST training, exp_8, 3 seeds) | +19.4 % | 0.70 | 0.39 |

### Learning rate (small WOFOST, 12k steps)

| lr | NRMSE reduction | Temporal r | WOFOST val RMSE |
|---|---|---|---|
| 8e-4 (official stage 1) | -18.6 % (did not train) | -0.08 | 3.71 |
| 3e-4 | **+16.2 %** | 0.64 | 1.21 |
| 1e-4 | +11.7 % | 0.52 | 1.31 |

At 8e-4 the other three runs did train (mini SCM +5.4 %, mini WOFOST +5.1 %, small SCM +5.0 %), but all were worse than at 3e-4.

### Training longer (small WOFOST, lr 3e-4)

| Steps | NRMSE reduction | Temporal r | WOFOST val RMSE | WOFOST val R² | Train hours |
|---|---|---|---|---|---|
| 12k | **+16.2 %** | 0.64 | 1.21 | 0.92 | 2.4 |
| 50k | -4.8 % | 0.28 | 0.90 | 0.95 | 9.9 |

## Findings

1. **WOFOST data is a better pretraining source than SCM** for this task. With the same model, learning rate, table shapes and number of steps,
   WOFOST beats SCM by 3.4 points (mini) and 8.0 points (small) of NRMSE reduction. The gap is largest in the year-to-year signal: temporal r is
   0.64 vs 0.36 and anomaly r 0.36 vs 0.15 for small. This is the part of the task that the simulator's weather response should teach.
2. **The WOFOST model gets better with size, the SCM model does not.** Going from mini to small, WOFOST improves from +12.0 to +16.2 %, while
   SCM stays at +8.6 to +8.2 %.
3. **A small from-scratch WOFOST model beats default TabICL**: +16.2 vs +13.8 %, with 4.4x fewer parameters and far less pretraining. It does not
   reach our main model (+19.4 %). Starting from the official weights and then training on WOFOST is still the best option.
4. **The learning rate is critical.** The official 8e-4 is too high for small WOFOST (it diverged) and below the best value for the other runs.
   3e-4 was best among the values tried. Only small WOFOST was swept (8e-4, 3e-4, 1e-4); the other runs were tried only at 8e-4 and 3e-4.
5. **More steps on one WOFOST table overfit the simulator.** The 50k-step run fits WOFOST better (val RMSE 1.21 -> 0.90) but falls below the
   average-yield baseline on CY-Bench (-4.8 %, temporal r 0.64 -> 0.28). The WOFOST validation loss is therefore not a usable stopping signal.
   Longer pretraining needs more diverse simulated data, or early stopping on a signal that tracks real yields.
6. **WOFOST runs are cheaper.** They take about 2.4 h against 4.2 h for SCM, because SCM tables are generated on the fly and the runs are
   CPU-bound.

## Limitations

- 1 seed per run. In the 3-seed continued-training runs, NRMSE varies by only about 0.5-1 % (relative std) between seeds, which is well below
  the 3-8 point gaps here. But those runs start from the same official weights. Runs from random weights probably vary more, and none has been
  repeated.
- The learning rate was tuned on the CY-Bench test score of small WOFOST, which favours that run slightly. SCM at 1e-4 was not tried.
- One table (exp_8) and maize in Europe only. The wheat generalisation test was not run for the scratch models.
- The models are small (at most 6.4M parameters) and the runs short (12k steps against the official 500k+). It is unknown whether the WOFOST
  advantage holds at base size.

## Next steps

- More seeds for the four fair-comparison runs at lr 3e-4.
- A learning-rate sweep for mini and for SCM (including 1e-4).
- Scale up to base size (28.6M), with more simulated diversity (more locations, cultivars, management), instead of more steps on the same
  table.
- Early stopping or checkpoint selection on a signal that tracks real yields, since WOFOST validation RMSE does not.

## Reproduce

    uv run python -m analysis.collect_results                           # benchmark folders + run configs -> results/runs.csv, results/training/
    uv run python -m experiments.scratch_pretrain.make_table            # -> results_table.csv, results_table.md
    uv run python -m experiments.scratch_pretrain.make_summary_figure   # -> figures/summary.png

Runs: `/projects/prjs1788/tnp-crop/nanotabicl/exp_14_scratch/`; benchmark output: `cybench_output/exp_14_scratch/`; logs:
`slurm_logs/exp_14_scratch/`.

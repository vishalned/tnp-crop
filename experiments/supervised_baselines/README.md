# Tuned supervised baselines

**Question / setup.** How does our model compare with supervised models tuned the way CY-Bench tunes them? LightGBM and random forest (tabular `feature_design` features), LSTM and transformer (late-fusion networks on the daily sequences), each with the benchmark's protocol: screening with a Bayesian (Optuna TPE) search of 30 trials over the model's `_search_` space (the benchmark's `n_startup_trials: 25` means the first 25 are random), then walk-forward over 2017-2021 with that configuration frozen. Differences to the benchmark: the predictors `vpd`, `ndvi` and `drainage_class` are excluded (as for our models, which cannot get them from WOFOST), no mRMR, and 3 repetitions (benchmark: 5). 18 countries x 4 models x 30 trials = 2,160 tuning trials, 3,312 fits in total.

**Run.** `bash scripts/slurm/submit_supervised_baselines.sh` with `REPS=3` (4 array jobs x 18 countries; `PILOT=1` for a small test), per-country script `scripts/slurm/run_supervised_baseline.sh`, per-seed summary `summarize.py` (run in the benchmark's poetry env). Results: `cybench_output/exp_10_supervised_baselines/`.

**Figures and files.** `figures/supervised_baselines.png`: the four tuned baselines, default TabICL (single pass) and our model (log-uniform + TSUM + irrigation map, single pass, `exp_8`); NRMSE, R², anomaly r, temporal r per country and the mean. Error bars: +-1 std over seeds. For the baselines these are the 3 repetitions of the final fit (same tuned configuration, different training seeds), for our model the 3 pretraining seeds; default TabICL has none. `figures/supervised_baselines.csv`.

**Result (mean over countries; NRMSE / R² / anomaly r / temporal r).** LightGBM 0.2105 / -0.026 / 0.153 / 0.320; random forest 0.2199 / -0.106 / 0.134 / 0.371; LSTM 0.2225 / -0.210 / 0.117 / 0.257; transformer 0.2243 / -0.187 / 0.150 / 0.349; default TabICL 0.2142 / -0.075 / 0.296 / 0.609; our model 0.2004 / 0.079 / 0.392 / 0.702. The tuned baselines are far behind in anomaly and temporal r; LightGBM is closest in NRMSE. The deep models vary strongly between seeds in small countries (large error bars, e.g. HR, BG).

Index of all experiments: `docs/experiments.md`.

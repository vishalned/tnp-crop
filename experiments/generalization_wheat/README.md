# Generalisation to wheat

**Question / setup.** Does a model pretrained only on maize simulations carry over to another crop? Our final model (`exp_8`: log-uniform + TSUM + irrigation map, 3 pretraining seeds) and default TabICL are evaluated, single pass and without any wheat pretraining, on the CY-Bench wheat data of the 18 European countries (walk-forward, vpd/ndvi/drainage_class excluded, no HPO, no mRMR), next to four supervised baselines tuned on wheat the way CY-Bench tunes them (30 Optuna trials, 3 repetitions, same exclusions, no mRMR). Wheat yield-quality flags (`yield_quality_wheat_*`, the benchmark's own `assess_yield_quality.py`) were generated first, as for maize. SK has only the years 2017-2018, so the benchmark cannot form a validation window ("Not enough pre-test years"): it fails for every model and the plot has 17 countries.

**Runs.** `CROP=wheat NAME=exp_12_wheat bash scripts/slurm/submit_generalization_eval.sh` (our model, default TabICL); `NAME=exp_12_wheat_baselines CROP=wheat REPS=3 bash scripts/slurm/submit_supervised_baselines.sh` (tuned baselines). Results: `cybench_output/exp_12_wheat/`, `cybench_output/exp_12_wheat_baselines/`.

**Figures and files.** `figures/wheat.png` (NRMSE, R², anomaly r, temporal r; per country and the mean over the 17; +-1 std over seeds: baselines over the 3 final-fit repetitions, our model over the 3 pretraining seeds, default TabICL none), `figures/wheat.csv`.

**Result (mean over the 17 countries; NRMSE / R² / anomaly r / temporal r).** Default TabICL 0.159 / 0.124 / 0.224 / 0.293; our model 0.161 / 0.024 / 0.234 / 0.316; LightGBM 0.164 / 0.084 / 0.154 / 0.286; random forest 0.168 / 0.093 / 0.102 / 0.266; transformer 0.173 / 0.103 / 0.062 / 0.119; LSTM 0.188 / -0.137 / -0.055 / 0.013. No clear gain of our model over default TabICL on wheat (NRMSE equal, R² lower, anomaly and temporal r slightly higher, better NRMSE in 8 of 17 countries); both are ahead of the tuned supervised baselines on anomaly and temporal r. HR (9 test rows) and BG (15) are very noisy.

Index of all experiments: `docs/experiments.md`.

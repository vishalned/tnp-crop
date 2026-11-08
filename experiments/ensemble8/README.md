# Test-time ensemble (8 estimators)

**Question / setup.** Does the gain of the final model (log-uniform points + TSUM + irrigation map, `exp_8`) over default TabICL and the SCM control (`exp_2c`) hold when all three use TabICL's 8-view test-time ensemble (`n_estimators=8`)? Inference only: the checkpoints of exp_2c and exp_8 (seeds 0-2, `last.pt`) and the official weights are evaluated with `model.n_estimators=8`, CY-Bench walk-forward on the 18 countries (no HPO, no mRMR, one pass, `REPS=1`; the views are seeded by the benchmark's seed 42).

**Run.** `bash scripts/slurm/submit_ensemble_eval.sh` (results in `cybench_output/exp_9_ensemble8/`).

**Figures and files.** `figures/ensemble8.png` (NRMSE, R², anomaly r, temporal r; per country, mean of all, +-1 std over the 3 pretraining seeds; default TabICL has no seeds), `figures/ensemble8.csv`.

**Result (mean over countries and 3 seeds; NRMSE / R² / anomaly r / temporal r).** Default TabICL 0.209 / 0.002 / 0.306 / 0.593; SCM control 0.210 / -0.018 / 0.265 / 0.543; final model 0.206 / 0.030 / 0.353 / 0.655. The ensemble helps default TabICL (single pass: 0.214 / -0.075 / 0.296 / 0.609, anomaly r nearly unchanged), so the NRMSE gap to the final model shrinks (0.209 vs 0.206) while the gaps in anomaly r (+0.05) and temporal r (+0.06) stay.

Index of all experiments: `docs/experiments.md`.

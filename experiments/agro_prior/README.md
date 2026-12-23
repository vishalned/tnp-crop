# Agronomic SCM prior

This line of work asks whether a cheap, vectorised maize model (numpy, no crop-model run) can replace WOFOST as the continued-pretraining
prior of NanoTabICL. Branch `agro-prior`. Simulator: `src/data_pipeline/scm/prior_scm.py`. Regional worlds (v2/v3):
`src/data_pipeline/scm/regional_worlds.py`.

| Stage | What | Where |
|---|---|---|
| Spec | model specification and decisions | [SPEC.md](SPEC.md) |
| v1 prior + exp_21 | behavioural tests, WOFOST coverage, variability, pretraining (NRMSE 0.205 vs WOFOST 0.200) | [REPORT.md](REPORT.md) §1-6, `report/`, `figures/` |
| Variance structure | within/between-location variance and pooled-ridge R², SCM v1 vs WOFOST vs CY-Bench | [REPORT.md](REPORT.md) §7, `report/variance_structure.*` |
| v2 prior | regional worlds with their own structure (s, k, subsets); coverage check, no training | [REPORT.md](REPORT.md) §8, `report/prior_coverage.*` |
| v3 prior + exp_23 | widened draws, yield noise, 2 x 2 pretraining x 3 seeds, generalisation | [exp_23_scm_v3/](exp_23_scm_v3/README.md) |

**Headline (EU maize NRMSE, 3 seeds):** WOFOST exp_8 0.2004, SCM v1 0.2049, SCM v3 0.2054, TabICL default 0.2142. SCM v3 matches or
beats WOFOST on spatial r (0.767 vs 0.755), but not on NRMSE or temporal r. Yield noise has no measurable effect on NRMSE. On maize US/SN/ZA and EU wheat, default TabICL stays best on NRMSE, and SCM v3's year-to-year skill (temporal r) falls clearly behind WOFOST's.

**Scripts (run as modules from the repo root, heavy ones through SLURM):**
- `step3.py`: v1 checks (REPORT.md §1-5).
- `smoke_check.py`: smoke runs (`smoke/`).
- `variance_structure.py`: §7 (`scripts/slurm/run_agro_variance.sh`).
- `prior_coverage.py`: v2/v3 coverage (`run_agro_variance.sh SCRIPT=prior_coverage`; `--replot` redraws the figure from the CSVs).
- `results_v3.py`, `generalization_v3.py`: exp_23 tables from `results/runs.csv`.
- `plots.yaml`: the exp_21 bar plot (`analysis.make_plots`).

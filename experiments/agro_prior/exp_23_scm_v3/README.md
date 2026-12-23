# exp_23: SCM prior v3 and yield noise (2 x 2, 3 seeds)

**Question.** Does the v3 agronomic SCM prior, where each training table draws its own structure, match WOFOST as a
pretraining prior? Does yield noise added in training help either prior?

**Setup.**
- **Prior v3:** `src/data_pipeline/scm/regional_worlds.py --version v3`, table `/projects/prjs1788/tnp-crop/scm_agro_v3/`
  (1,520 regional worlds, 591,008 rows, 12 min on 16 CPUs). Each world draws:
  - a hierarchy spread s ~ logU(0.02, 1) over 38 physiology and management parameters (including `rho_loc` and `g_mgmt_spread`);
  - k ~ logU-int(1, 60) points averaged per row;
  - an irrigation multiplier u_irr ~ U(0.2, 2.5).
  The design and the v2 → v3 changes are in [../REPORT.md](../REPORT.md) §8.
- **Yield noise:** the training transform `nanotabicl.transforms.YieldNoise` (`configs/transform/yield_noise.yaml`). 25 % of tables
  are noise-free; on the others sigma = lam · sd(y), with lam ~ logU(0.02, 2).
- **Training:** the exp_8 recipe (log-uniform points, official TabICLv2 init), seeds 0-2. Configs `configs/experiment/exp_23_scm_v3_clean.yaml`,
  `exp_23_scm_v3_noise.yaml` and `exp_23_wofost_noise.yaml`. The fourth cell, WOFOST without noise, reuses exp_8.
- **Evaluation:** CY-Bench EU maize, 18 countries. Generalisation (maize US SN ZA, EU wheat; inference only) in
  [GENERALIZATION_v3.md](GENERALIZATION_v3.md).

**Results** (EU maize, mean over countries, ± sd over seeds; full tables in [RESULTS_v3.md](RESULTS_v3.md)):

| Run | NRMSE | spatial r | temporal r | anomaly r |
|---|---|---|---|---|
| TabICL default | 0.2142 | 0.691 | 0.609 | 0.296 |
| WOFOST exp_8 | **0.2004** ± 0.0014 | 0.755 | **0.702** | **0.392** |
| SCM v1 (exp_21) | 0.2049 ± 0.0032 | 0.714 | 0.684 | 0.352 |
| SCM v3 | 0.2054 ± 0.0031 | 0.767 | 0.678 | 0.382 |
| SCM v3 + noise | 0.2053 ± 0.0011 | **0.769** | 0.678 | 0.369 |
| WOFOST + noise | 0.2018 ± 0.0007 | 0.745 | 0.697 | 0.379 |

**Conclusion.**
- **SCM v3 vs v1:** same NRMSE (within seed noise), but a clearly better spatial r (0.714 → 0.767) and anomaly r (0.352 → 0.382).
- **SCM v3 vs WOFOST:** WOFOST keeps a small NRMSE lead (+0.005 clean, borderline; +0.0035 with noise, clear). SCM v3 has a higher
  spatial r, a similar anomaly r and a lower temporal r.
- **Yield noise:** no measurable effect on NRMSE for either prior; anomaly r drops slightly for both.
- **Spain is not fixed:** SCM v3 is better than WOFOST in Greece, worse in Spain and about the same in Italy.
- **Generalisation** (NRMSE; maize US SN ZA / EU wheat): TabICL default is best (0.260 / 0.159), ahead of WOFOST + noise (0.268 / 0.160),
  WOFOST (0.270 / 0.161), SCM v3 + noise (0.271 / 0.163) and SCM v3 (0.277 / 0.164). SCM v3's temporal r is clearly lower than WOFOST's
  (maize 0.36 vs 0.51, wheat 0.22 vs 0.32). Noise changes NRMSE only within seed noise, but raises anomaly r on maize.
- **Coverage:** CY-Bench's median within/between ratio and ridge R² lie inside the prior's 5-95 % range. Single countries remain
  outside, and WOFOST's irrigated countries are further outside than in v2.

**Files.**

| File | Content |
|---|---|
| [RESULTS_v3.md](RESULTS_v3.md) | interpretation, all tables, effects with seed noise, coverage, distribution gap |
| [GENERALIZATION_v3.md](GENERALIZATION_v3.md) | maize US SN ZA and EU wheat for the same checkpoints: interpretation (`generalization_interpretation.md`) + tables (`experiments/agro_prior/generalization_v3.py`) |
| [results_tables.md](results_tables.md) | the tables only (`experiments/agro_prior/results_v3.py` on `results/runs.csv`) |
| `coverage/` | prior coverage check (`experiments/agro_prior/prior_coverage.py`): `prior_coverage.png`, `.md`, per-table and reference CSVs |
| `distribution_gap/` | v3 table vs CY-Bench per feature (`nanotabicl.distribution_gap`; plots say "WOFOST" for the v3 table) |

**How to reproduce.**
- Table: `sbatch --cpus-per-task=16 --mem=160G --export=ALL,STEP=v2,OUT=/projects/prjs1788/tnp-crop/scm_agro_v3,GEN_ARGS="--version v3 --workers 16" scripts/slurm/run_agro_scm.sh`.
- Coverage: `sbatch --export=ALL,SCRIPT=prior_coverage,SCM=<table>,OUT=<dir> scripts/slurm/run_agro_variance.sh`.
- Training and benchmark: `SEEDS="0 1 2" bash scripts/slurm/submit_experiment.sh exp_23_scm_v3_clean` (and the other two).
- Tables: `analysis.collect_results`, then `experiments/agro_prior/results_v3.py`.

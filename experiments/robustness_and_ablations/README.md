# Robustness and ablations of the final model (exp_16 - exp_20)

Five tests of our final model. They ask whether it holds up when its input changes, whether the gain transfers to another foundation
model, whether yield is the part of WOFOST that matters, and how far it generalises:
1. the column order at inference;
2. another foundation model (Kumo Tabular);
3. a self-supervised target instead of yield;
4. mid-season prediction;
5. mixing SCM prior tables into training.

Each has its own folder (README with setup and full table, `plots.yaml`, `figures/`); this page is the summary.

| Folder | Experiment | Question |
|---|---|---|
| `modality_order/` | exp_16 | Does the model break when the feature groups are reordered at inference? |
| `kumo/` | exp_17 | Does the same WOFOST pretraining help NVIDIA Kumo Tabular? |
| `ssl_pretraining/` | exp_18 | Is the simulated yield what helps, or would predicting the features do the same? |
| `midseason/` | exp_19 | How does the model do mid-season, and does training on both horizons fix it? |
| `scm_mix_generalization/` | exp_20 | Does mixing SCM prior tables into training generalise better (new regions, wheat)? |

## Common setup
- **Final model (exp_8):** official TabICLv2 weights (28.6M), continued on the WOFOST irrigation-map + TSUM table:
  - log-uniform points per table;
  - 2000 steps x 8 tables, lr 1e-5;
  - 3 seeds.
- **Changes:** every experiment changes one thing relative to it (a config in `configs/experiment/exp_1[6-9]_*.yaml`, `exp_20_*`).
- **Benchmark:** CY-Bench EU maize, 18 countries, walk-forward, without vpd/ndvi/drainage_class, single pass for every model.
- **Numbers:** NRMSE (lower is better), mean over countries and over the pretraining seeds. All results are in `results/runs.csv`.
- **References:**

| Model | NRMSE | Temporal r | Anomaly r |
|---|---|---|---|
| TabICL default | 0.214 | 0.61 | 0.30 |
| Our model | 0.200 | 0.70 | 0.39 |

## exp_16: modality order at inference
**Setup.**
- The 16 feature groups (15 weather/soil variables + static) are put in 3 random orders.
- The time steps inside each group keep their order.
- Applied inside CY-Bench before fit and predict (env `TNP_GROUP_ORDER_SEED`).

**Results:**

| Model | Original order | Shuffled (range over the 3 orders) |
|---|---|---|
| Our model | 0.200 | 0.204 (0.202-0.205); temporal r 0.70 -> 0.66 |
| TabICL default | 0.214 | 0.213: unaffected |
| Kumo zero-shot | 0.197 | 0.198 |
| Kumo continued | 0.198 | 0.199 (one order 0.206) |

**Takeaway.** The model does not break; the hypothesis that it fails is not confirmed. It loses a little year-to-year signal and still
beats TabICL in every order. Training with a random group order would remove even that.

## exp_17: Kumo Tabular (NVIDIA, small, 28.5M)
**Setup.** The exact exp_8 recipe (same table, steps, batches and lr), no SCM control.

**Results:**

| Model | NRMSE | R² | Spatial r | Temporal r | Anomaly r |
|---|---|---|---|---|---|
| Our model | 0.200 | 0.08 | 0.76 | 0.70 | 0.39 |
| Kumo zero-shot | 0.197 | 0.11 | 0.77 | 0.61 | 0.33 |
| Kumo continued | 0.198 | 0.12 | 0.78 | 0.55 | 0.33 |

**Takeaway.**
- Kumo zero-shot is a strong baseline. It ties ours on NRMSE and is better across regions (spatial r), but worse year to year.
- WOFOST pretraining gives Kumo nothing, and its temporal r drops.
- The learning rate may simply be wrong for Kumo: it was copied from TabICLv2.

## exp_18: self-supervised pretraining (yield never used)
**Setup.** One weather/soil variable (and its cumulative twin) is hidden from X and predicted instead of yield.

**Results:**

| Model | NRMSE | Anomaly r |
|---|---|---|
| (a) Continued from the official weights, one time step as target (3 seeds) | 0.212 | 0.21 |
| (b) Mini model (3.1M) from scratch, multi-target head on all time steps of the variable (1 seed) | 0.251 | 0.06 |
| Mini from scratch on WOFOST yield (exp_14) | 0.219 | |
| Mini from scratch on SCM tables (exp_14) | 0.227 | |

**Takeaway.** The yield target is what matters. SSL brings no gain and hurts the year-to-year signal.

## exp_19: mid-season
**Setup.**
- (a) Our end-of-season model evaluated on features cut at mid-season (105 instead of 153 features).
- (b) Retraining where a coin (p = 0.5) picks the end-of-season or the mid-season version of the tables at each step. Only these two
  horizons are used, not a continuous cutoff.

**Results:**

| Model | End of season | Mid-season | Average |
|---|---|---|---|
| TabICL default | 0.214 | 0.217 | 0.216 |
| Our model | 0.200 | 0.226 | 0.213 |
| Random-horizon model | 0.205 | 0.222 | 0.213 |

**Takeaway.**
- Our model is worse than TabICL at mid-season.
- Training on both horizons halves that gap and gives the best mid-season year-to-year signal (anomaly r 0.27). It costs a little at
  end of season, so the average is a tie.
- If in-season prediction matters, a continuous random cutoff is the next step.

## exp_20: mixing SCM prior tables into training
**Setup.** 25 % or 50 % of the training tables replaced by SCM tables of the same shapes, 3 seeds each.

**Results:**

| Model | EU maize | New regions (US SN ZA) | EU wheat |
|---|---|---|---|
| TabICL default | 0.214 | 0.260 | 0.159 |
| Our model (0 %) | 0.200 | 0.270 | 0.161 |
| 25 % SCM | 0.201 | 0.263 | 0.157 |
| 50 % SCM | 0.202 | 0.263 | 0.156 |

**Takeaway.**
- Mixing costs almost nothing in Europe and generalises better.
- On wheat both mixes beat TabICL and our model. On the new regions they close most of our gap to TabICL, without overtaking it.
- 25 % is the best trade-off.

## Overall
- **WOFOST yield pretraining** is what helps TabICLv2; predicting the features (SSL) does not.
- **Column order:** the model is not very sensitive to it.
- **25 % SCM tables** are a nearly free way to improve generalisation.
- **Mid-season prediction** needs horizon-aware training.
- **Kumo zero-shot** is a competitive baseline that WOFOST pretraining does not improve.

## Code
- **Group reordering:** `nanotabicl/column_order.py`, plus the CY-Bench hook on its local branch `side-experiments`.
- **Kumo adapter:** `nanotabicl/kumo.py`, `configs/model/kumo_small.yaml`.
- **SSL targets:** `SelfSupervisedTarget` and `SelfSupervisedMultiTarget` in `nanotabicl/transforms.py`.
- **Multi-target model:** `nanotabicl/multitarget.py`.
- **Horizon mix:** `HorizonMixStream` in `nanotabicl/sources.py`.
- **Plots:** the simple bar-plot style (`analysis/bars.py: draw_simple`).
- **Tests:** `tests/test_side_experiments.py`.
- **Submitter options** in `scripts/slurm/submit_generalization_eval.sh`:
  - `ORDER_SEED`;
  - `CKPT_EXP` / `CKPT_TAG` / `CKPT`;
  - `SKIP_DEFAULT`, `HORIZON`, `MEM`, `AFTER`;
  - `VENV` (`scripts/slurm/run_europe_venv.sh`).

## Caveats
- **torch versions:** Kumo's package needs torch >= 2.7, so its benchmark runs used a separate environment
  (`/projects/prjs1788/tnp-crop/venvs/cybench-kumo`, torch 2.14). All other models ran on the CY-Bench env's torch 2.6.
- **Seeds:** the multi-target mini model (exp_18b) has only 1 seed.
- **Single pass:** every model is compared single pass; Kumo's own default inference averages over several column orders.
- **US memory:** with 26k context rows, the US falls back to CPU and needs 120 GB of host memory (`MEM=120G`).

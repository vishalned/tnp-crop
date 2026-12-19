# exp_16: modality order at inference

**Question.** Our model is trained on one fixed column order. Does it break when the order of the modalities is changed at inference?
Positions matter in TabICLv2: RoPE in the row attention, and adjacent columns are grouped into one feature token.

**Setup.**
- **Groups:** the 16 feature groups are the 15 weather/soil variables plus the static features (`nanotabicl/column_order.py`, same
  grouping as `analysis/feature_importance/groups.py`).
- **Orders:** 3 random group orders (seeds 1-3). The time steps inside a group keep their order; only whole groups move.
- **Where:** applied in CY-Bench's `TabularFoundationModel` before fit and predict (env `TNP_GROUP_ORDER_SEED`; CY-Bench local branch
  `side-experiments`).
- **Runs:** EU maize, 18 countries, end of season, single pass. Models: TabICL default, our model (exp_8, seeds 0-2), Kumo zero-shot and
  Kumo continued (exp_17, seeds 0-2). The original order is the existing exp_8 / exp_17 runs.
- **Submitted with** `scripts/slurm/submit_generalization_eval.sh` (`ORDER_SEED=k`; `VENV=...` for Kumo).

**Results** (mean over 18 countries; "shuffled" = mean of the 3 orders):

| Model | Order | NRMSE | R² | temporal r | anomaly r |
|---|---|---|---|---|---|
| TabICL default | original | 0.214 | -0.075 | 0.61 | 0.30 |
| TabICL default | shuffled | 0.213 | -0.058 | 0.59 | 0.29 |
| Our model | original | 0.200 | 0.079 | 0.70 | 0.39 |
| Our model | shuffled | 0.204 (0.202-0.205) | 0.034 | 0.66 (0.63-0.68) | 0.35 |
| Kumo zero-shot | original | 0.197 | 0.111 | 0.61 | 0.33 |
| Kumo zero-shot | shuffled | 0.198 (0.195-0.200) | 0.101 | 0.57 | 0.31 |
| Kumo continued | original | 0.198 | 0.122 | 0.55 | 0.33 |
| Kumo continued | shuffled | 0.199 (0.195-0.206) | 0.094 | 0.58 | 0.36 |

**Conclusion.**
- **Our model does not break.** It loses a little, mostly in the year-to-year signal (temporal r 0.70 to 0.66, anomaly r 0.39 to
  0.35), and is still better than TabICL default in every order. The hypothesis that it fails is not confirmed.
- **TabICL default is unaffected**, as expected for a model trained on columns with no fixed meaning.
- **Kumo:** order changes move it by about the same small amount, with one order (order 2) clearly worse for the continued model
  (0.206).
- **Fix to try, if wanted:** train with a random group order per table, a small transform.

Figures: `figures/modality_order.png`, `figures/modality_order_kumo.png` (`plots.yaml`).

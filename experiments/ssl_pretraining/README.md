# exp_18: self-supervised pretraining (a hidden weather/soil variable as the target, yield never used)

**Question.** Is WOFOST's value the simulated yield, or would predicting the features themselves (SSL-style) teach the same?

**Setup.**
- **(a) Continued from the official TabICLv2 weights, seeds 0-2**
  (`configs/experiment/exp_18_ssl_continued.yaml`, transform `SelfSupervisedTarget`):
  - per batch, pick one dynamic variable and one of its time steps as y;
  - remove all columns of that variable from X, and its cumulative twin as well (e.g. `prec` + `cum_prec`);
  - yield is not in X and not in y.

  Everything else is the exp_8 recipe.
- **(b) Mini model (3.1M) from scratch with a true multi-target head, seed 0**
  (`exp_18_ssl_multitarget_mini.yaml`, `nanotabicl/multitarget.py`, transform `SelfSupervisedMultiTarget`):
  - y is all time steps (up to 9 slots) of one hidden variable, standardised per slot;
  - a random subset of the slots is masked;
  - the loss is pinball averaged over the slots that are kept.

  Training: 12k steps, lr 3e-4 (the best from-scratch setting of exp_14). On CY-Bench, yield is predicted in slot 0.
- **Benchmark:** EU maize, 18 countries.

**Results** (mean over 18 countries):

| Model | NRMSE | R² | temporal r | anomaly r |
|---|---|---|---|---|
| TabICL default | 0.214 | -0.075 | 0.61 | 0.30 |
| Our model (yield target) | 0.200 | 0.079 | 0.70 | 0.39 |
| (a) SSL, continued (3 seeds) | 0.212 ± 0.001 | -0.068 | 0.51 | 0.21 |
| exp_14 mini WOFOST from scratch, lr 3e-4 (yield) | 0.219 | 0.006 | 0.59 | |
| exp_14 mini SCM from scratch, lr 3e-4 | 0.227 | -0.159 | 0.48 | |
| (b) SSL multi-target mini from scratch | 0.251 | -0.358 | 0.23 | 0.06 |

**Conclusion.**
- **The yield target is what matters.** Continued SSL keeps NRMSE about where TabICL default is, but damages the year-to-year signal
  (temporal r 0.61 to 0.51, anomaly r 0.30 to 0.21).
- **From scratch, the multi-target SSL mini is far worse** than the same model trained on WOFOST yield, and also worse than training it
  on SCM tables.

Figures: `figures/ssl_continued.png`, `figures/ssl_multitarget_mini.png`.

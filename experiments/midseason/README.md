# exp_19: mid-season prediction and a random-horizon model

**Question.** Our model is trained on end-of-season (eos) features. How does it do mid-season, and does training on both horizons fix it?

**Setup.**
- **(a) Inference only:** TabICL default and our model (exp_8, seeds 0-2) with `HORIZON=middle-of-season` in CY-Bench. That gives
  105 features instead of 153; the same column positions then mean a different calendar time.
- **(b) Random-horizon training, seeds 0-2** (`configs/experiment/exp_19_horizon_mix.yaml`, source `horizon_mix`):
  - each training step a coin (p = 0.5) chooses whether the whole batch uses the eos features or the same seasons cut at mid-season;
  - only these two horizons are used, not a continuous cutoff;
  - everything else is the exp_8 recipe.

  Evaluated at eos (`exp_19_horizon_mix`) and at mid-season (`exp_19_midseason`).
- **Benchmark:** EU maize, 18 countries.

**Results** (mean over 18 countries):

| Model | NRMSE eos | NRMSE mid | NRMSE average | temporal r eos / mid | anomaly r eos / mid |
|---|---|---|---|---|---|
| TabICL default | 0.214 | 0.217 | 0.216 | 0.61 / 0.46 | 0.30 / 0.23 |
| Our model (trained at eos) | 0.200 | 0.226 | 0.213 | 0.70 / 0.40 | 0.39 / 0.22 |
| Random-horizon model | 0.205 | 0.222 | 0.213 | 0.66 / 0.50 | 0.38 / 0.27 |

**Conclusion.**
- **Our eos-trained model is worse than TabICL default at mid-season** (0.226 vs 0.217), though better at eos.
- **The random-horizon model halves that gap.** At mid-season it has the best temporal r and anomaly r of the three, but it is still
  behind TabICL on NRMSE.
- **At eos it costs some accuracy** (0.205 vs 0.200). Averaged over both horizons it ties our model.
- **A continuous random cutoff** (many in-season horizons, not two) is the natural next step if in-season prediction matters.

Figures: `figures/midseason.png`, `figures/eos.png`.

# exp_20: mixing SCM prior tables into training, and generalisation

**Question.**
- Does mixing in SCM prior tables (the TabICL prior) during continued pretraining keep the model more general?
- Is that visible on regions WOFOST was never run on (US, Senegal, South Africa) and on wheat?

**Setup.**
- **Training:** the exp_8 recipe, with 25 % or 50 % of the tables replaced by SCM prior tables of the same shapes
  (`configs/source/mix_matched_25.yaml`, `mix_matched.yaml`; experiments `exp_20_scm_mix_25`, `exp_20_scm_mix_50`), seeds 0-2.
- **Evaluation:**
  - EU maize (18 countries);
  - new regions (maize US, SN, ZA; `exp_20_scm_mix_new_regions`);
  - EU wheat (17 countries; `exp_20_scm_mix_wheat`).
- **References:** TabICL default and our model (0 % SCM) from exp_8, exp_11 and exp_12.
- **Note:** the US with 26k context rows falls back to CPU and needs 120 GB of host memory (`MEM=120G`).

**Results** (NRMSE, mean over countries; temporal r in brackets):

| Model | EU maize | New regions (US SN ZA) | EU wheat |
|---|---|---|---|
| TabICL default | 0.214 (0.61) | 0.260 (0.56) | 0.159 (0.29) |
| Our model, 0 % SCM | 0.200 (0.70) | 0.270 (0.51) | 0.161 (0.32) |
| 25 % SCM | 0.201 (0.70) | 0.263 (0.50) | 0.157 (0.33) |
| 50 % SCM | 0.202 (0.67) | 0.263 (0.52) | 0.156 (0.30) |

**Conclusion.**
- **SCM mixing costs almost nothing on EU maize** (25 %: 0.201 vs 0.200, the same temporal r).
- **It helps generalisation.** On wheat, both mixes beat TabICL default and our model. On the new regions they close most of our
  model's gap to TabICL default (0.270 to 0.263 vs 0.260), but do not overtake it.
- **25 % is the better trade-off:** it is as good as our model in Europe and better outside it.

Figures: `figures/eu_maize.png`, `figures/new_regions.png`, `figures/wheat.png`.

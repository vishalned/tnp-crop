| Ours vs | Difference in NRMSE reduction, points (95 % CI, year blocks) | 95 % CI, countries resampled | NRMSE reduction vs the model, % (95 % CI) | Countries ours better | Wilcoxon p | Holm p |
|---|---|---|---|---|---|---|
| TabICL (default) | +5.5 [+2.2, +8.6] | [+1.5, +10.0] | +6.4 [+2.7, +9.8] | 11/18 | 0.038 | 0.077 |
| Light GBM | +4.1 [-1.6, +9.4] | [-0.6, +9.5] | +4.8 [-1.9, +10.7] | 10/18 | 0.495 | 0.495 |
| Random forest (exploratory) | +7.9 [+2.5, +13.0] | [+3.5, +12.4] | +8.9 [+3.0, +14.2] | 15/18 | 0.004 | 0.020 |
| LSTM (exploratory) | +8.9 [+2.1, +15.7] | [-0.9, +19.7] | +9.9 [+2.5, +16.7] | 12/18 | 0.119 | 0.356 |
| Transformer (exploratory) | +9.6 [+3.6, +15.9] | [-0.7, +21.9] | +10.7 [+4.3, +16.8] | 11/18 | 0.181 | 0.363 |
| WOFOST (exploratory) | +36.7 [+25.7, +47.3] | [+20.3, +55.7] | +31.4 [+23.9, +38.1] | 16/18 | <0.001 | 0.001 |

Positive differences: ours has the larger NRMSE reduction. Reduction = 100 (1 - mean NRMSE / mean NRMSE of average yield), mean over the 18 countries (reference 0.2485, fixed). Intervals: 10,000 paired bootstrap replicates; year blocks = the test years of each country resampled with their regions; countries resampled = the 18 per-country differences resampled. Wilcoxon: two-sided signed-rank test on the 18 per-country NRMSE differences. Holm over the two planned comparisons (default TabICL, LightGBM); for the exploratory rows (marked) over all six comparisons.

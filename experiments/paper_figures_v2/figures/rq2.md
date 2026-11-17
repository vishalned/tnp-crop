| Model | NRMSE ↓ | Spatial r ↑ | Temporal r ↑ | Anomaly r ↑ | Improved vs default (of 18) | Improved vs previous step (of 18) |
|---|---|---|---|---|---|---|
| TabICL (default) | 0.2142 | 0.690 | 0.609 | 0.296 | – | – |
| SCM control (log-uniform shapes) | 0.2155 (0.0020) | 0.669 (0.006) | 0.542 (0.024) | 0.251 (0.019) | 10 | – |
| + WOFOST prior (dense EU grid, no sowing jitter) | 0.2105 (0.0005) | 0.689 (0.008) | 0.585 (0.013) | 0.308 (0.004) | 9 | 9 |
| + sowing-date jitter (3 offsets of +-10 d) | 0.2103 (0.0010) | 0.728 (0.008) | 0.636 (0.004) | 0.327 (0.003) | 11 | 11 |
| + log-uniform points per table | 0.2089 (0.0027) | 0.741 (0.017) | 0.611 (0.025) | 0.359 (0.012) | 9 | 7 |
| + cultivar variation (TSUM) | 0.2023 (0.0012) | 0.749 (0.004) | 0.674 (0.014) | 0.382 (0.004) | 11 | 14 |
| + irrigation map (= ours) | 0.2004 (0.0014) | 0.755 (0.002) | 0.702 (0.015) | 0.392 (0.011) | 11 | 11 |

Mean over countries (SE and SK have no spatial r for some models: spatial r uses the countries all rows have); in brackets the std over seeds. Improved = countries with a lower NRMSE.

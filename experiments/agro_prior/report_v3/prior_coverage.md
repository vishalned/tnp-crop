1520 prior tables (regional worlds, /projects/prjs1788/tnp-crop/scm_agro_v3/scm_maize_daily.parquet). Quantiles over the tables:

|  | q5 | q25 | q50 | q75 | q95 |
|---|---|---|---|---|---|
| ratio | 0.284 | 0.943 | 2.18 | 4.39 | 9.97 |
| ratio_clean | 0.248 | 0.719 | 1.67 | 3.52 | 8.78 |
| ridge_r2 | -0.169 | 0.059 | 0.278 | 0.489 | 0.672 |
| ridge_r2_clean | -0.231 | 0.147 | 0.39 | 0.547 | 0.705 |
| ratio_detrended | 0.287 | 0.944 | 2.18 | 4.39 | 10.1 |
| ridge_r2_detrended | -0.197 | 0.031 | 0.228 | 0.452 | 0.645 |

Reference points (percentile in the prior's distribution with yield noise; outside = below 5 % or above 95 %):

| source | n | ratio_median | ratio_pct_median | ratio_outside | r2_median | r2_pct_median | r2_outside |
|---|---|---|---|---|---|---|---|
| cybench | 16 | 3.75 | 69.3 | 3 | -0.014 | 15.6 | 3 |
| cybench_detrended | 16 | 3.19 | 63 | 3 | 0.104 | 33.6 | 1 |
| cybench_sub10 | 55 | 3.36 | 65.9 | 17 | -0.004 | 17 | 5 |
| wofost | 19 | 0.62 | 16.8 | 5 | 0.388 | 61.5 | 1 |
| wofost_sub | 80 | 0.557 | 15.1 | 30 | 0.34 | 56.4 | 3 |

Single countries outside 5-95 % (CY-Bench raw / detrended, WOFOST own size):

| country | source | ratio | ratio_pct | ridge_r2 | ridge_r2_pct | locations |
|---|---|---|---|---|---|---|
| Lithuania | cybench | 9.07 | 93.7 | -0.403 | 1.32 | 10 |
| Netherlands | cybench | 15.7 | 98.3 | -0.263 | 3.42 | 9 |
| Netherlands | cybench_detrended | 15.9 | 98.3 | -0.215 | 4.21 | 9 |
| Portugal | cybench | 0.215 | 2.57 | -0.019 | 15.2 | 5 |
| Portugal | cybench_detrended | 0.065 | 0.066 | -0.03 | 16.4 | 5 |
| Slovakia | cybench | 9.85 | 94.8 | -0.253 | 3.55 | 8 |
| Spain | cybench | 0.141 | 0.526 | -0.097 | 7.89 | 50 |
| Spain | cybench_detrended | 0.081 | 0.066 | -0.016 | 17.9 | 50 |
| Bulgaria | wofost | 0.114 | 0.263 | 0.493 | 75.7 | 711 |
| France | wofost | 0.21 | 2.37 | 0.388 | 61.4 | 694 |
| Greece | wofost | 0.056 | 0.066 | 0.356 | 58.3 | 703 |
| Italy | wofost | 0.106 | 0.263 | 0.407 | 63.6 | 697 |
| Lithuania | wofost | 1.56 | 39.3 | -0.454 | 1.18 | 188 |
| Spain | wofost | 0.106 | 0.263 | 0.388 | 61.5 | 696 |

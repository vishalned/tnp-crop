1520 prior tables (regional worlds, /projects/prjs1788/tnp-crop/scm_agro_v2/scm_maize_daily.parquet). Quantiles over the tables:

|  | q5 | q25 | q50 | q75 | q95 |
|---|---|---|---|---|---|
| ratio | 0.235 | 0.734 | 1.67 | 3.14 | 7.52 |
| ratio_clean | 0.2 | 0.559 | 1.35 | 2.66 | 6.72 |
| ridge_r2 | -0.176 | 0.067 | 0.294 | 0.479 | 0.656 |
| ridge_r2_clean | -0.235 | 0.147 | 0.376 | 0.537 | 0.691 |
| ratio_detrended | 0.232 | 0.738 | 1.68 | 3.19 | 7.66 |
| ridge_r2_detrended | -0.213 | 0.046 | 0.248 | 0.445 | 0.645 |

Reference points (percentile in the prior's distribution with yield noise; outside = below 5 % or above 95 %):

| source | n | ratio_median | ratio_pct_median | ratio_outside | r2_median | r2_pct_median | r2_outside |
|---|---|---|---|---|---|---|---|
| cybench | 16 | 3.75 | 80.1 | 7 | -0.014 | 15.9 | 3 |
| cybench_detrended | 16 | 3.19 | 74.6 | 5 | 0.104 | 32.5 | 0 |
| cybench_sub10 | 55 | 3.36 | 76.6 | 18 | -0.004 | 17 | 5 |
| wofost | 19 | 0.62 | 20.9 | 5 | 0.388 | 62.8 | 1 |
| wofost_sub | 80 | 0.557 | 18.6 | 25 | 0.34 | 56.6 | 3 |

Single countries outside 5-95 % (CY-Bench raw / detrended, WOFOST own size):

| country | source | ratio | ratio_pct | ridge_r2 | ridge_r2_pct | locations |
|---|---|---|---|---|---|---|
| Czechia | cybench | 7.91 | 95.6 | 0.183 | 36.7 | 13 |
| Czechia | cybench_detrended | 7.77 | 95.3 | 0.294 | 56.4 | 13 |
| Lithuania | cybench | 9.07 | 96.6 | -0.403 | 1.45 | 10 |
| Netherlands | cybench | 15.7 | 99.1 | -0.263 | 3.29 | 9 |
| Netherlands | cybench_detrended | 15.9 | 99.3 | -0.215 | 5 | 9 |
| Portugal | cybench | 0.215 | 3.88 | -0.019 | 15.2 | 5 |
| Portugal | cybench_detrended | 0.065 | 0.132 | -0.03 | 16.1 | 5 |
| Romania | cybench | 7.63 | 95.2 | 0.354 | 58.3 | 42 |
| Slovakia | cybench | 9.85 | 97 | -0.253 | 3.42 | 8 |
| Slovakia | cybench_detrended | 9.8 | 97.2 | -0.197 | 5.33 | 8 |
| Spain | cybench | 0.141 | 1.45 | -0.097 | 8.75 | 50 |
| Spain | cybench_detrended | 0.081 | 0.263 | -0.016 | 17.8 | 50 |
| Bulgaria | wofost | 0.114 | 0.789 | 0.493 | 77.2 | 711 |
| France | wofost | 0.21 | 3.75 | 0.388 | 62.7 | 694 |
| Greece | wofost | 0.056 | 0.066 | 0.356 | 58.5 | 703 |
| Italy | wofost | 0.106 | 0.658 | 0.407 | 64.8 | 697 |
| Lithuania | wofost | 1.56 | 47.7 | -0.454 | 0.789 | 188 |
| Spain | wofost | 0.106 | 0.658 | 0.388 | 62.8 | 696 |

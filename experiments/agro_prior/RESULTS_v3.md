# SCM prior v3: pretraining results (exp_23)

> Tables built by scripts/slurm/finish_exp23.sh (job 30797373, 2026-12-22); interpretation below written after all 9 runs were benchmarked (none failed).

Runs: 3 seeds each, exp_8 recipe (log-uniform points, official TabICLv2 init), CY-Bench EU maize benchmark. exp_8 clean reused.
Tables: `experiments/agro_prior/results_v3.py` on results/runs.csv. CY-Bench inside the prior's 5-95 % for the median ratio and R²: yes (no flag).

## Interpretation

Numbers are means over the 18 EU maize countries; ± is the sd over 3 pretraining seeds (TabICL default is deterministic, 1 run).
"se" in the effects table is the standard error of the difference of the seed means; it covers seed noise only, not the choice
of countries or years.

- **SCM v3 vs SCM v1 (exp_21):** same NRMSE (0.2054 vs 0.2049, 0.2 se: seed noise), but clearly better ranking metrics:
  spatial r 0.767 vs 0.714 (≈ 7 seed sd) and anomaly r 0.382 vs 0.352 (≈ 2 sd). The per-table structure changes what the
  model learns, mostly between regions, without lowering the error.
- **SCM v3 vs WOFOST:** WOFOST still has a lower NRMSE, by a small margin: +0.0050 clean (2.5 se; one of the three seed pairs
  only +0.001) and +0.0035 with noise (4.7 se). SCM v3 is better in 6-7 of 18 countries. On the other metrics SCM v3 has a
  higher spatial r than WOFOST (0.767 vs 0.755), a similar anomaly r (0.382 vs 0.392, about one seed sd) and a lower temporal r
  (0.678 vs 0.702). So a numpy SCM without a crop model now gets close to WOFOST, but does not match it on error.
- **Yield noise:** no measurable effect on NRMSE for either prior: SCM -0.0001 (0.1 se), WOFOST +0.0014 (1.6 se), both
  within seed noise. It lowers anomaly r slightly for both (SCM 0.382 -> 0.369, WOFOST 0.392 -> 0.379, 1-2 seed sd). The
  noise draw (lam up to 2 on 75 % of tables) does not help at the CY-Bench admin scale; whether it helps on noisier or
  pixel-level targets is not tested here.
- **ES / EL / IT:** SCM v3 is better than WOFOST in EL (-0.013 clean, -0.023 noisy), worse in ES (+0.012 / +0.018) and about
  the same in IT (+0.005 / +0.009). v3 does not fix Spain; its v3 NRMSE (0.185) is the worst of all pretrained runs there,
  and TabICL default (0.158) is best in ES.
- **Against the baselines:** every pretrained run (0.200-0.205) beats TabICL default (0.214) and the generic SCM control
  exp_2c (0.216), by ≥ 4 seed sd.
- **Within seed noise:** v3 vs v1 NRMSE; noise vs clean NRMSE for both priors; v3 vs WOFOST anomaly r. Outside seed noise:
  v3 vs v1 spatial r and anomaly r; WOFOST's NRMSE lead with noise (the clean lead is borderline, 2.5 se with one seed pair
  near zero); all pretrained runs vs TabICL default and exp_2c.
- **Coverage (below):** CY-Bench's median ratio (69th pct) and R² (16th pct) are inside the prior's 5-95 % range, so no flag.
  Single countries remain outside: high ratio LT, NL, SK; low ratio ES, PT; low R² LT, NL, SK. WOFOST's irrigated countries
  (BG, FR, EL, IT, ES; ratio 0.06-0.2) are further outside than in v2, because k up to 60 shifted the ratio distribution up
  and the wider u_irr did not create enough low-ratio tables. The spread s still matters much less than k (corr of log ratio
  with log s -0.13, with log k 0.47), even with rho_loc and g_mgmt_spread following s. Not changed (per instructions).

## Results

Countries (18): AT BE BG CZ DE DK EL ES FR HR HU IT LT NL PL RO SE SK

### Mean over countries (mean ± sd over seeds)

| run | seeds | nrmse | spatial_r | temporal_r | anomaly_r |
|---|---|---|---|---|---|
| TabICL default | 1 | 0.2142 ± 0.0000 | 0.6905 ± 0.0000 | 0.6086 ± 0.0000 | 0.2962 ± 0.0000 |
| generic SCM control (exp_2c) | 3 | 0.2155 ± 0.0020 | 0.6686 ± 0.0061 | 0.5417 ± 0.0241 | 0.2510 ± 0.0191 |
| WOFOST exp_8 (clean) | 3 | 0.2004 ± 0.0014 | 0.7548 ± 0.0015 | 0.7015 ± 0.0150 | 0.3915 ± 0.0109 |
| agro SCM v1 (exp_21) | 3 | 0.2049 ± 0.0032 | 0.7137 ± 0.0079 | 0.6842 ± 0.0158 | 0.3519 ± 0.0143 |
| SCM v3 clean (exp_23) | 3 | 0.2054 ± 0.0031 | 0.7668 ± 0.0068 | 0.6776 ± 0.0031 | 0.3821 ± 0.0036 |
| SCM v3 + noise (exp_23) | 3 | 0.2053 ± 0.0011 | 0.7689 ± 0.0071 | 0.6779 ± 0.0029 | 0.3694 ± 0.0063 |
| WOFOST + noise (exp_23) | 3 | 0.2018 ± 0.0007 | 0.7448 ± 0.0096 | 0.6973 ± 0.0058 | 0.3793 ± 0.0093 |

### Per-country NRMSE (mean over seeds; ES, EL, IT in bold)

| NRMSE | AT | BE | BG | CZ | DE | DK | **EL** | **ES** | FR | HR | HU | **IT** | LT | NL | PL | RO | SE | SK |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| TabICL default | 0.123 | 0.184 | 0.203 | 0.182 | 0.172 | 0.26 | 0.266 | 0.158 | 0.152 | 0.181 | 0.281 | 0.216 | 0.335 | 0.207 | 0.146 | 0.36 | 0.173 | 0.258 |
| generic SCM control (exp_2c) | 0.128 | 0.212 | 0.182 | 0.179 | 0.167 | 0.268 | 0.276 | 0.16 | 0.151 | 0.157 | 0.266 | 0.213 | 0.322 | 0.222 | 0.138 | 0.343 | 0.222 | 0.273 |
| WOFOST exp_8 (clean) | 0.128 | 0.16 | 0.192 | 0.14 | 0.152 | 0.269 | 0.282 | 0.173 | 0.126 | 0.184 | 0.222 | 0.213 | 0.272 | 0.215 | 0.148 | 0.332 | 0.156 | 0.247 |
| agro SCM v1 (exp_21) | 0.124 | 0.188 | 0.196 | 0.141 | 0.173 | 0.265 | 0.28 | 0.172 | 0.13 | 0.169 | 0.27 | 0.218 | 0.273 | 0.21 | 0.137 | 0.332 | 0.18 | 0.229 |
| SCM v3 clean (exp_23) | 0.131 | 0.166 | 0.194 | 0.146 | 0.162 | 0.259 | 0.268 | 0.185 | 0.134 | 0.162 | 0.238 | 0.219 | 0.309 | 0.213 | 0.138 | 0.363 | 0.176 | 0.235 |
| SCM v3 + noise (exp_23) | 0.125 | 0.186 | 0.193 | 0.146 | 0.161 | 0.24 | 0.267 | 0.185 | 0.138 | 0.159 | 0.248 | 0.219 | 0.305 | 0.213 | 0.138 | 0.371 | 0.172 | 0.23 |
| WOFOST + noise (exp_23) | 0.124 | 0.177 | 0.197 | 0.145 | 0.156 | 0.256 | 0.289 | 0.166 | 0.129 | 0.185 | 0.225 | 0.209 | 0.282 | 0.215 | 0.147 | 0.34 | 0.159 | 0.232 |

### Effects (negative = a has lower NRMSE)

| effect (a - b), NRMSE | diff | se (seeds) | |diff| / se | per-seed diffs | countries a better | ES / EL / IT |
|---|---|---|---|---|---|---|
| SCM v3 vs WOFOST, clean | +0.0050 | 0.0020 | 2.5 | +0.0066 +0.0010 +0.0074 | 6/18 | +0.012 / -0.013 / +0.005 |
| SCM v3 vs WOFOST, noisy | +0.0035 | 0.0007 | 4.7 | +0.0025 +0.0042 +0.0038 | 7/18 | +0.018 / -0.023 / +0.009 |
| noise vs clean, SCM v3 | -0.0001 | 0.0019 | 0.1 | -0.0039 +0.0035 +0.0001 | 13/18 | -0.000 / -0.002 / +0.000 |
| noise vs clean, WOFOST | +0.0014 | 0.0009 | 1.6 | +0.0002 +0.0003 +0.0037 | 6/18 | -0.006 / +0.008 / -0.004 |
| SCM v3 clean vs SCM v1 | +0.0005 | 0.0026 | 0.2 | +0.0011 -0.0046 +0.0050 | 8/18 | +0.013 / -0.012 / +0.000 |


## Coverage of the v3 prior (no training)

![coverage](report_v3/prior_coverage.png)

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

## Distribution gap, v3 table vs CY-Bench (`nanotabicl.distribution_gap`; 'WOFOST' in the log = the v3 table)

Figures: report_v3/distribution_gap/. Per comparison: yield mean/sd, median |mean shift| (CY-Bench sd), median shape gap.

```
WOFOST all vs CY-Bench AT: yield mean 8.28 vs 9.67 t/ha, std 2.65 vs 1.59; median |mean shift| 0.90 std, median shape gap 0.17
WOFOST all vs CY-Bench BE: yield mean 8.28 vs 10.33 t/ha, std 2.65 vs 1.95; median |mean shift| 1.03 std, median shape gap 0.17
WOFOST all vs CY-Bench BG: yield mean 8.28 vs 4.88 t/ha, std 2.65 vs 1.48; median |mean shift| 0.91 std, median shape gap 0.17
WOFOST all vs CY-Bench HR: yield mean 8.28 vs 5.93 t/ha, std 2.65 vs 1.65; median |mean shift| 0.59 std, median shape gap 0.19
WOFOST all vs CY-Bench CZ: yield mean 8.28 vs 7.58 t/ha, std 2.65 vs 1.26; median |mean shift| 1.15 std, median shape gap 0.13
WOFOST all vs CY-Bench DK: yield mean 8.28 vs 6.18 t/ha, std 2.65 vs 1.43; median |mean shift| 1.65 std, median shape gap 0.24
WOFOST all vs CY-Bench FR: yield mean 8.28 vs 8.76 t/ha, std 2.65 vs 1.52; median |mean shift| 0.40 std, median shape gap 0.10
WOFOST all vs CY-Bench DE: yield mean 8.28 vs 9.11 t/ha, std 2.65 vs 1.60; median |mean shift| 0.90 std, median shape gap 0.11
WOFOST all vs CY-Bench EL: yield mean 8.28 vs 9.72 t/ha, std 2.65 vs 3.37; median |mean shift| 1.49 std, median shape gap 0.15
WOFOST all vs CY-Bench HU: yield mean 8.28 vs 6.40 t/ha, std 2.65 vs 1.76; median |mean shift| 0.62 std, median shape gap 0.13
WOFOST all vs CY-Bench IT: yield mean 8.28 vs 7.52 t/ha, std 2.65 vs 2.63; median |mean shift| 0.65 std, median shape gap 0.19
WOFOST all vs CY-Bench LT: yield mean 8.28 vs 4.90 t/ha, std 2.65 vs 2.17; median |mean shift| 1.99 std, median shape gap 0.16
WOFOST all vs CY-Bench NL: yield mean 8.28 vs 11.59 t/ha, std 2.65 vs 1.71; median |mean shift| 1.36 std, median shape gap 0.15
WOFOST all vs CY-Bench PL: yield mean 8.28 vs 5.95 t/ha, std 2.65 vs 1.13; median |mean shift| 1.39 std, median shape gap 0.14
WOFOST all vs CY-Bench PT: yield mean 8.28 vs 8.30 t/ha, std 2.65 vs 3.47; median |mean shift| 1.49 std, median shape gap 0.23
WOFOST all vs CY-Bench RO: yield mean 8.28 vs 4.09 t/ha, std 2.65 vs 1.57; median |mean shift| 0.54 std, median shape gap 0.12
WOFOST all vs CY-Bench SK: yield mean 8.28 vs 6.46 t/ha, std 2.65 vs 1.64; median |mean shift| 0.44 std, median shape gap 0.16
WOFOST all vs CY-Bench ES: yield mean 8.28 vs 8.88 t/ha, std 2.65 vs 3.48; median |mean shift| 0.98 std, median shape gap 0.19
WOFOST all vs CY-Bench SE: yield mean 8.28 vs 6.63 t/ha, std 2.65 vs 1.09; median |mean shift| 2.72 std, median shape gap 0.27
WOFOST AT vs CY-Bench AT: yield mean 8.58 vs 9.67 t/ha, std 1.84 vs 1.59; median |mean shift| 0.55 std, median shape gap 0.14
WOFOST BE vs CY-Bench BE: yield mean 7.68 vs 10.33 t/ha, std 1.99 vs 1.95; median |mean shift| 0.59 std, median shape gap 0.18
WOFOST BG vs CY-Bench BG: yield mean 7.57 vs 4.88 t/ha, std 2.79 vs 1.48; median |mean shift| 0.35 std, median shape gap 0.10
WOFOST HR vs CY-Bench HR: yield mean 8.88 vs 5.93 t/ha, std 2.63 vs 1.65; median |mean shift| 0.64 std, median shape gap 0.15
WOFOST CZ vs CY-Bench CZ: yield mean 7.74 vs 7.58 t/ha, std 1.90 vs 1.26; median |mean shift| 0.16 std, median shape gap 0.05
WOFOST DK vs CY-Bench DK: yield mean 6.87 vs 6.18 t/ha, std 1.64 vs 1.43; median |mean shift| 1.01 std, median shape gap 0.23
WOFOST FR vs CY-Bench FR: yield mean 9.02 vs 8.76 t/ha, std 2.37 vs 1.52; median |mean shift| 0.31 std, median shape gap 0.07
WOFOST DE vs CY-Bench DE: yield mean 7.79 vs 9.11 t/ha, std 1.90 vs 1.60; median |mean shift| 0.24 std, median shape gap 0.07
WOFOST EL vs CY-Bench EL: yield mean 10.16 vs 9.72 t/ha, std 2.83 vs 3.37; median |mean shift| 0.41 std, median shape gap 0.09
WOFOST HU vs CY-Bench HU: yield mean 9.01 vs 6.40 t/ha, std 2.39 vs 1.76; median |mean shift| 0.27 std, median shape gap 0.06
WOFOST IT vs CY-Bench IT: yield mean 10.18 vs 7.52 t/ha, std 2.87 vs 2.63; median |mean shift| 0.48 std, median shape gap 0.13
WOFOST LT vs CY-Bench LT: yield mean 6.74 vs 4.90 t/ha, std 1.57 vs 2.17; median |mean shift| 0.42 std, median shape gap 0.12
WOFOST NL vs CY-Bench NL: yield mean 7.65 vs 11.59 t/ha, std 1.79 vs 1.71; median |mean shift| 0.76 std, median shape gap 0.14
WOFOST PL vs CY-Bench PL: yield mean 7.79 vs 5.95 t/ha, std 1.96 vs 1.13; median |mean shift| 0.26 std, median shape gap 0.08
WOFOST PT vs CY-Bench PT: yield mean 5.01 vs 8.30 t/ha, std 2.79 vs 3.47; median |mean shift| 0.50 std, median shape gap 0.13
WOFOST RO vs CY-Bench RO: yield mean 8.45 vs 4.09 t/ha, std 2.85 vs 1.57; median |mean shift| 0.34 std, median shape gap 0.06
WOFOST SK vs CY-Bench SK: yield mean 8.44 vs 6.46 t/ha, std 2.28 vs 1.64; median |mean shift| 0.27 std, median shape gap 0.10
WOFOST ES vs CY-Bench ES: yield mean 10.03 vs 8.88 t/ha, std 3.03 vs 3.48; median |mean shift| 0.20 std, median shape gap 0.11
```

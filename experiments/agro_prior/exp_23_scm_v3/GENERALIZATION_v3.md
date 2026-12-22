# Generalisation of the exp_23 priors (maize US SN ZA, EU wheat)

Inference only (no retraining): the exp_8 and exp_23 checkpoints (`last.pt`, seeds 0-2) and default TabICL on the exp_20 tasks,
CY-Bench walk-forward, single pass. TabICL default and exp_8 clean are the exp_11 / exp_12 runs; the exp_23 checkpoints were
run as exp_23_new_regions / exp_23_wheat. Tables: `experiments/agro_prior/generalization_v3.py` on results/runs.csv.
± = sd over 3 pretraining seeds (TabICL default: deterministic, 1 run). se = standard error of the difference of the seed means
(seed noise only, not countries or years); |diff| < 2 se is marked *within seed noise*.

## maize, new regions (US SN ZA)

Countries (3): SN US ZA

### Mean over countries

| run | seeds | nrmse | spatial_r | temporal_r | anomaly_r |
|---|---|---|---|---|---|
| TabICL default | 1 | 0.2602 ± 0.0000 | 0.8467 ± 0.0000 | 0.5649 ± 0.0000 | 0.0820 ± 0.0000 |
| WOFOST exp_8 (clean) | 3 | 0.2701 ± 0.0025 | 0.8771 ± 0.0018 | 0.5079 ± 0.0300 | 0.0424 ± 0.0033 |
| SCM v3 clean | 3 | 0.2773 ± 0.0044 | 0.8853 ± 0.0019 | 0.3586 ± 0.0323 | 0.0498 ± 0.0074 |
| SCM v3 + noise | 3 | 0.2705 ± 0.0046 | 0.8777 ± 0.0017 | 0.3947 ± 0.0923 | 0.0692 ± 0.0050 |
| WOFOST + noise | 3 | 0.2676 ± 0.0012 | 0.8700 ± 0.0057 | 0.5097 ± 0.0299 | 0.0667 ± 0.0024 |

### Per-country NRMSE (mean over seeds)

| NRMSE | SN | US | ZA |
|---|---|---|---|
| TabICL default | 0.466 | 0.154 | 0.16 |
| WOFOST exp_8 (clean) | 0.484 | 0.157 | 0.169 |
| SCM v3 clean | 0.49 | 0.16 | 0.182 |
| SCM v3 + noise | 0.471 | 0.159 | 0.181 |
| WOFOST + noise | 0.475 | 0.161 | 0.167 |

### Effects (a - b; NRMSE: negative = a better; r: positive = a better)

| a - b | nrmse | spatial_r | temporal_r | anomaly_r | countries a lower NRMSE |
|---|---|---|---|---|---|
| SCM v3 clean - WOFOST exp_8 (clean) | +0.0073 (2.5 se) | +0.0082 (5.3 se) | -0.1494 (5.9 se) | +0.0074 (1.6 se) within seed noise | 0/3 |
| SCM v3 + noise - WOFOST + noise | +0.0029 (1.1 se) within seed noise | +0.0076 (2.2 se) | -0.1150 (2.1 se) | +0.0025 (0.8 se) within seed noise | 2/3 |
| SCM v3 + noise - SCM v3 clean | -0.0068 (1.8 se) within seed noise | -0.0076 (5.1 se) | +0.0362 (0.6 se) within seed noise | +0.0194 (3.8 se) | 3/3 |
| WOFOST + noise - WOFOST exp_8 (clean) | -0.0025 (1.5 se) within seed noise | -0.0071 (2.0 se) | +0.0018 (0.1 se) within seed noise | +0.0243 (10.3 se) | 2/3 |
| SCM v3 clean - TabICL default | +0.0171 (6.7 se) | +0.0386 (34.6 se) | -0.2063 (11.1 se) | -0.0322 (7.5 se) | 0/3 |
| WOFOST exp_8 (clean) - TabICL default | +0.0098 (6.7 se) | +0.0304 (28.6 se) | -0.0569 (3.3 se) | -0.0396 (21.0 se) | 0/3 |
| SCM v3 + noise - TabICL default | +0.0103 (3.9 se) | +0.0310 (31.0 se) | -0.1701 (3.2 se) | -0.0128 (4.5 se) | 0/3 |
| WOFOST + noise - TabICL default | +0.0074 (11.0 se) | +0.0233 (7.0 se) | -0.0552 (3.2 se) | -0.0153 (10.8 se) | 0/3 |

## wheat, EU

Countries (17): AT BE BG CZ DE DK EL ES FR HR HU IT LT NL PL RO SE

### Mean over countries

| run | seeds | nrmse | spatial_r | temporal_r | anomaly_r |
|---|---|---|---|---|---|
| TabICL default | 1 | 0.1585 ± 0.0000 | 0.8620 ± 0.0000 | 0.2933 ± 0.0000 | 0.2239 ± 0.0000 |
| WOFOST exp_8 (clean) | 3 | 0.1612 ± 0.0016 | 0.8855 ± 0.0006 | 0.3156 ± 0.0145 | 0.2341 ± 0.0005 |
| SCM v3 clean | 3 | 0.1636 ± 0.0012 | 0.8853 ± 0.0018 | 0.2211 ± 0.0088 | 0.1665 ± 0.0056 |
| SCM v3 + noise | 3 | 0.1627 ± 0.0008 | 0.8831 ± 0.0005 | 0.2105 ± 0.0147 | 0.1621 ± 0.0031 |
| WOFOST + noise | 3 | 0.1600 ± 0.0003 | 0.8832 ± 0.0016 | 0.3078 ± 0.0350 | 0.2290 ± 0.0077 |

### Per-country NRMSE (mean over seeds)

| NRMSE | AT | BE | BG | CZ | DE | DK | EL | ES | FR | HR | HU | IT | LT | NL | PL | RO | SE |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| TabICL default | 0.185 | 0.124 | 0.272 | 0.138 | 0.128 | 0.112 | 0.225 | 0.246 | 0.146 | 0.084 | 0.143 | 0.144 | 0.144 | 0.069 | 0.13 | 0.286 | 0.118 |
| WOFOST exp_8 (clean) | 0.209 | 0.12 | 0.246 | 0.154 | 0.113 | 0.096 | 0.243 | 0.216 | 0.135 | 0.13 | 0.157 | 0.15 | 0.133 | 0.082 | 0.133 | 0.319 | 0.106 |
| SCM v3 clean | 0.172 | 0.129 | 0.228 | 0.155 | 0.132 | 0.11 | 0.259 | 0.236 | 0.156 | 0.112 | 0.153 | 0.149 | 0.158 | 0.072 | 0.159 | 0.281 | 0.119 |
| SCM v3 + noise | 0.172 | 0.132 | 0.228 | 0.155 | 0.131 | 0.108 | 0.251 | 0.238 | 0.153 | 0.109 | 0.158 | 0.147 | 0.155 | 0.07 | 0.157 | 0.282 | 0.118 |
| WOFOST + noise | 0.197 | 0.12 | 0.251 | 0.151 | 0.113 | 0.099 | 0.247 | 0.215 | 0.134 | 0.13 | 0.157 | 0.146 | 0.137 | 0.079 | 0.132 | 0.309 | 0.103 |

### Effects (a - b; NRMSE: negative = a better; r: positive = a better)

| a - b | nrmse | spatial_r | temporal_r | anomaly_r | countries a lower NRMSE |
|---|---|---|---|---|---|
| SCM v3 clean - WOFOST exp_8 (clean) | +0.0023 (2.0 se) within seed noise | -0.0001 (0.1 se) within seed noise | -0.0944 (9.6 se) | -0.0676 (20.8 se) | 7/17 |
| SCM v3 + noise - WOFOST + noise | +0.0027 (5.7 se) | -0.0002 (0.2 se) within seed noise | -0.0973 (4.4 se) | -0.0669 (13.9 se) | 5/17 |
| SCM v3 + noise - SCM v3 clean | -0.0009 (1.0 se) within seed noise | -0.0023 (2.1 se) | -0.0106 (1.1 se) within seed noise | -0.0044 (1.2 se) within seed noise | 13/17 |
| WOFOST + noise - WOFOST exp_8 (clean) | -0.0012 (1.3 se) within seed noise | -0.0022 (2.2 se) | -0.0078 (0.4 se) within seed noise | -0.0051 (1.1 se) within seed noise | 11/17 |
| SCM v3 clean - TabICL default | +0.0051 (7.1 se) | +0.0234 (22.5 se) | -0.0722 (14.2 se) | -0.0574 (17.7 se) | 5/17 |
| WOFOST exp_8 (clean) - TabICL default | +0.0027 (2.9 se) | +0.0235 (70.9 se) | +0.0223 (2.7 se) | +0.0102 (33.5 se) | 8/17 |
| SCM v3 + noise - TabICL default | +0.0042 (9.5 se) | +0.0211 (75.8 se) | -0.0828 (9.8 se) | -0.0618 (34.9 se) | 5/17 |
| WOFOST + noise - TabICL default | +0.0015 (10.0 se) | +0.0213 (22.7 se) | +0.0145 (0.7 se) within seed noise | +0.0051 (1.1 se) within seed noise | 8/17 |


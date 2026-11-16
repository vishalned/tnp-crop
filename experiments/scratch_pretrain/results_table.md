| run | init | pretraining_data | model | params_M | lr | steps | seed | nrmse_vs_average_pct | nrmse_vs_default_tabicl_pct | nrmse | spatial_r | temporal_r | anomaly_r | wofost_val_rmse | wofost_val_r2 | train_hours | n_countries | n_seeds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Average yield | none | none (statistical baseline) | - |  |  |  |  | +0.0 | -16.0 | 0.25 | 0.71 | -0.03 | -0.10 |  |  |  | 18 | 1 |
| TabICL default | official weights | SCM prior (official, 500k+ steps) | base | 28.56 |  |  |  | +13.8 | +0.0 | 0.21 | 0.69 | 0.61 | 0.30 |  |  |  | 18 | 1 |
| Continued, ours (exp_8) | official weights | WOFOST (exp_8 table) | base | 28.56 | 1e-5 | 2000 | 0,1,2 | +19.4 | +6.4 | 0.20 | 0.75 | 0.70 | 0.39 |  |  |  | 18 | 3 |
| Scratch mini_scm | random (from scratch) | SCM prior (same shapes as WOFOST batches) | mini | 3.08 | 8e-4 | 12000 | 0 | +5.4 | -9.8 | 0.24 | 0.51 | 0.33 | 0.17 | 3.07 | 0.46 | 4.1 | 18 | 1 |
| Scratch mini_scm_lr3e-4 | random (from scratch) | SCM prior (same shapes as WOFOST batches) | mini | 3.08 | 3e-4 | 12000 | 0 | +8.6 | -6.0 | 0.23 | 0.55 | 0.48 | 0.25 | 3.17 | 0.43 | 4.2 | 18 | 1 |
| Scratch mini_wofost | random (from scratch) | WOFOST (exp_8 table) | mini | 3.08 | 8e-4 | 12000 | 0 | +5.1 | -10.1 | 0.24 | 0.54 | 0.57 | 0.32 | 1.97 | 0.78 | 2.3 | 18 | 1 |
| Scratch mini_wofost_lr3e-4 | random (from scratch) | WOFOST (exp_8 table) | mini | 3.08 | 3e-4 | 12000 | 0 | +12.0 | -2.1 | 0.22 | 0.66 | 0.59 | 0.36 | 1.70 | 0.84 | 2.3 | 18 | 1 |
| Scratch small_scm | random (from scratch) | SCM prior (same shapes as WOFOST batches) | small | 6.44 | 8e-4 | 12000 | 0 | +5.0 | -10.2 | 0.24 | 0.55 | 0.42 | 0.17 | 2.99 | 0.49 | 4.2 | 18 | 1 |
| Scratch small_scm_lr3e-4 | random (from scratch) | SCM prior (same shapes as WOFOST batches) | small | 6.44 | 3e-4 | 12000 | 0 | +8.2 | -6.5 | 0.23 | 0.52 | 0.36 | 0.15 | 2.99 | 0.49 | 4.2 | 18 | 1 |
| Scratch small_wofost | random (from scratch) | WOFOST (exp_8 table) | small | 6.44 | 8e-4 | 12000 | 0 | -18.6 | -37.6 | 0.29 | -0.16 | -0.08 | -0.05 | 3.71 | 0.21 | 2.4 | 18 | 1 |
| Scratch small_wofost_lr3e-4 | random (from scratch) | WOFOST (exp_8 table) | small | 6.44 | 3e-4 | 12000 | 0 | +16.2 | +2.8 | 0.21 | 0.68 | 0.64 | 0.36 | 1.21 | 0.92 | 2.4 | 18 | 1 |
| Scratch small_wofost_lr3e-4_50k | random (from scratch) | WOFOST (exp_8 table) | small | 6.44 | 3e-4 | 50000 | 0 | -4.8 | -21.6 | 0.26 | 0.59 | 0.28 | 0.21 | 0.90 | 0.95 | 9.9 | 18 | 1 |
| Scratch small_wofost_lr1e-4 | random (from scratch) | WOFOST (exp_8 table) | small | 6.44 | 1e-4 | 12000 | 0 | +11.7 | -2.4 | 0.22 | 0.71 | 0.52 | 0.36 | 1.31 | 0.90 | 2.4 | 18 | 1 |

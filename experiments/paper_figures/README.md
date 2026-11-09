# Paper figures

Small, minimal figures drawn from `results/runs.csv` by one script, configured in one file.

    uv run python -m experiments.paper_figures.make_figures            # all
    uv run python -m experiments.paper_figures.make_figures rq1_2 rq3  # some

`config.yaml` holds everything you may want to change: the models (label, colour, which experiment/setting in the registry), the metrics, the ladder steps, the country sets and the figures themselves (kind, reference, methods, metrics, countries). Output: `figures/<name>.png`, `.pdf` and `.csv` (the plotted numbers). Run `analysis.collect_results` first when there are new results.

Convention for every figure: values are relative to a reference run and oriented so that higher = better: NRMSE as a reduction in % (`100 * (1 - NRMSE / NRMSE_reference)`), anomaly r (and R², temporal r) as a difference to the reference. Per pretraining seed: the mean over the countries first, then the relative value; bars show the mean over seeds, thin lines +-1 sample std over seeds (the default TabICL, the average yield and LPJmL have one run, so none; LightGBM's seeds are the 3 repetitions of its final fit). Single-estimator runs everywhere. Colours: our model blue (the ladder is the same blue light to dark), SCM control orange, default TabICL green, LightGBM violet, LPJmL yellow (palette checked with the dataviz skill's validator); every bar is also labelled on the axis.

| figure | question | reference | shows |
|---|---|---|---|
| `rq1_1` | do supervised and process-based models beat the statistical baseline? | average yield | LightGBM (tuned), LPJmL, default TabICL |
| `rq1_2` | is the crop-model prior useful? | default TabICL | SCM control, our model |
| `rq2` | which component adds what? | default TabICL | cumulative staircase: + WOFOST prior (dense EU grid), + log-uniform points, + cultivar variation (TSUM), + irrigation map (= our model) |
| `rq3`, `rq3_nrmse` | where do the gains come from? | default TabICL | one dot per country: our model's gain (anomaly r, or NRMSE reduction) against the share of irrigated locations and against the raw (uncalibrated) WOFOST anomaly r; Spearman rho |
| `gen_regions` | new regions (US, SN, ZA, maize) | default TabICL | per country and the mean; runs that do not exist (the SCM control) are skipped |
| `gen_wheat` | new crop (wheat, 17 EU countries, SK has no usable years) | default TabICL | the same |

Notes. "Average yield" is the benchmark's statistical baseline (`average_yield`); set `setting: "trend:dashboard"` in the config for the trend baseline. The irrigated share on the x axis of `rq3` is the share of a country's simulated locations that take the irrigated (PP) run (`irrigation_share: irrigated_share` in the config uses the mean MIRCA area share instead). Add the tuned baselines or other runs to a figure by adding them to `methods`.

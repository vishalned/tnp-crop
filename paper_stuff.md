# Paper notes: facts checked against the code

Everything below was read from the code, configs and result files of this repo and of `../AgML-CY-Bench-Modeling`
(the benchmark), not written from memory. Things I could not verify are marked **(not verified)**.
Dates: written 2026-12-04, branch `cleanup`.

---

## 0. Corrections to things said earlier in this project

Please read these first; some are relevant for the paper text.

1. **CY-Bench test years are not 2017-2021 for every country.** The benchmark's test block is the last 5 years of
   each country's yield data (`validation: test_years: 5-last`). In the walk-forward results of our runs
   (`cybench_output/exp_8_irrigation_map_tsum/.../walk_forward/`) the forecast years are:
   - DE: 2017-2021
   - EL: 2015-2019
   - SK: 2014-2018
   - the other 15 countries (AT, BE, BG, CZ, DK, ES, FR, HR, HU, IT, LT, NL, PL, RO, SE): 2016-2020.

   Write "the last five years of each country's data" in the paper, not "2017-2021". (A comment in
   `scripts/slurm/run_supervised_baseline.sh` says 2017-2021 for the walk-forward; that comment is wrong for the same reason.)
2. **Sweden is evaluated but has no pretraining tables.** The simulated table has 21 countries, but
   `data.min_points: 10` drops regions with fewer than 10 points from training. Latvia (4 locations) and Sweden
   (2 locations) fall below it, so pretraining uses **19 countries**. Sweden is therefore zero-shot as far as
   pretraining goes (see section 1).
3. **The simulated test years (2019-2020) are used, but not for any decision.** `scripts/slurm/run_gpu.sh` evaluates
   `last.pt` on them after every training run (`metrics_2019_2020.json`). They are not used for model selection, and
   nothing in the paper depends on them. See section 5.
4. **"No CY-Bench data are used for training or model selection" is not strictly true.** The learning rate (1e-5) and the
   number of steps (2,000) were chosen in the "learning-rate test" (`docs/results.md` section 7) on the benchmark's
   **screening split** (the validation years before the test block) for DE, FR and BE. The test block was not used
   for that choice, but CY-Bench validation years were. Suggested wording in section 5.

---

## 1. Countries: 21 in pretraining, 19 effectively trained on, 18 evaluated

- **Pretraining table:** `data/raw/locations/locations_maize_eu27_dense700_s42.csv`. The location script
  (`src/data_pipeline/locations/grid_sample_locations.py`) defaults to `--countries eu27`: every EU-27 country with
  maize points in the WorldCereal crop map. This is not a selection against CY-Bench. Retained locations per country
  (those with at least one successful season in `dataset_manifest.csv`, 12,070 in total):

  | Country | Locations | Country | Locations |
  |---|---|---|---|
  | Czechia | 893 | Belgium | 693 |
  | Slovakia | 811 | Denmark | 534 |
  | Germany | 791 | Portugal | 392 |
  | Poland | 723 | Slovenia | 350 |
  | Bulgaria | 713 | Netherlands | 292 |
  | Croatia | 710 | Lithuania | 261 |
  | Romania | 706 | **Latvia** | **4** |
  | Austria | 704 | **Sweden** | **2** |
  | Greece | 703 | | |
  | Hungary | 698 | | |
  | France | 697 | | |
  | Italy | 697 | | |
  | Spain | 696 | | |

- **Evaluated:** the 18 countries of the benchmark's `cybench/conf/dataset/europe.yaml` for maize: NL FR DE PL ES IT AT BE BG CZ DK EL HR HU LT RO SE SK.
  This list was written by the benchmark's original author (commit "version 4"); we did not choose it and only added `exclude_features` to the file.
- **Not evaluated although the data exists:** the benchmark's `cybench/data/maize/` also has yield files for EE (105 rows), FI (399), IE (63), LV (126) and PT (243),
  but `europe.yaml` does not list them. The reason is not recorded (probably too little data for some, not verified), so write "not part of the benchmark's European set".
  (`cybench/config.py` lists PT but not EE/FI/IE/LV among maize countries; what that list is used for was not checked, so do not cite it.)
- **Extra in pretraining, not evaluated:** Portugal, Slovenia, Latvia (LV is also not trained on).
- **Suggested sentence:** "Pretraining uses maize locations from all 21 EU-27 countries with maize in the WorldCereal map
  (19 after dropping countries with fewer than 10 locations); evaluation uses the 18 countries of CY-Bench's European maize benchmark."

### Spatial r in 16 countries

Spatial r is the correlation of the regions' mean predicted and mean observed yield (`aggregated_metrics.py`,
`calc_r_r2`; it returns NaN if fewer than 2 regions). In our results the 18 countries drop to 16 because:

- **SE:** only 1 region has test rows (5 region-years), so spatial r is NaN for every model.
- **SK:** the tuned **LightGBM predicts one constant value (6.225 t/ha) for all 8 regions in every year**, so its
  regional means have no variance and the correlation is NaN. Slovakia is valid for all other models. The figure code keeps only
  countries that every plotted model has.
- **HR:** only 2 regions, so spatial r is always +1 or -1 there (it stays in the plot, but says nothing).

---

## 2. WOFOST simulations (the table the calibrated WOFOST baseline and the pretraining data come from)

Code: `src/data_pipeline/wofost/` (`run_wofost_simulation.py`, `generate_wofost_dataset.py`,
`utils_wofost/{default_wofost_variables,pcse_runner,agromanagement}.py`), soil in `src/data_pipeline/soil/`, weather in
`src/data_pipeline/weather/`.

### Model and crop

| Item | Setting |
|---|---|
| Crop model | PCSE `Wofost81_WLP_MLWB`: water-limited ("rainfed") production, multi-layer water balance, no nitrogen |
| Crop parameters | `Grain_maize_201` from a local clone of the `herman-berghuijs/WOFOST_crop_parameters` fork, branch `wofost81` (has the C4/maize fix), not the upstream repo |
| Key maize parameters (read from `maize.yaml`) | TSUM1 = 695 and TSUM2 = 800 degC d, TSUMEM = 110, RDMCR = 100 cm (equals a layer boundary, so no override), `KDIFTB` = 0.6 at every DVS |
| Site parameters | `WAV = 50`, `CO2 = 360`, `NAVAILI = 80` (placeholders, `default_site_parameters()`; CO2 is constant, not a yearly series) |
| Yield | `TWSO` at maturity (kg/ha), divided by 1000 for t/ha |
| Max duration | 240 days after sowing |
| Years | sowing years 2005-2020 (for maize the harvest year equals the sowing year) |
| Sowing dates | 3 distinct offsets per location and year, drawn within +-10 days of the WorldCereal start of season (SOS); one seeded RNG, so the result does not depend on the worker count |
| Campaign | starts SOS - 60 days (bare-soil water balance before sowing), runs until max(sowing + 241 days, EOS + 1 day) (a trailing empty campaign keeps the water balance going after maturity) |
| Calendar | the location's WorldCereal `tc-maize-main_sos` / `eos` (`sos_doy`, `eos_doy`) |
| Seasons per location | 16 years x 3 offsets = 48 |
| Cultivar variation (final model only) | per location one factor U(0.8, 1.2) multiplies both TSUM1 and TSUM2 (`--tsum-factor-range 0.8 1.2`, seed 0). The range is a modelling choice, not derived from the cultivar file. |
| Irrigation (final model only) | irrigated locations (MIRCA-OS 2015 map) take the potential-production run (`Wofost81_PP`, same TSUM factor), the others the rainfed run. Soil moisture of irrigated rows comes from the rainfed twin. |

### Soil (SoilGrids via Google Earth Engine)

- Six layers: 0-5, 5-15, 15-30, 30-60, 60-100, 100-200 cm (`default_zs()`).
- Variables: `bdod, clay, phh2o, sand, silt, soc, nitrogen` with the fixed SoilGrids conversion factors.
- Organic matter: `OM = SOC / 0.58` ("OM-fix"; the earlier runs had a bug in this step, `docs/soc_fix_report.md`).
  The OM-fix table is the base table of all paper experiments.
- Van Genuchten parameters (alpha, n, lambda, K_sat, theta_s) from the Wosten pedotransfer functions
  (`PedotransferFunctionsWosten` in `generate_soil_files.py`), `theta_r = 0.01`; layers up to 100 cm count as topsoil.
- Field capacity pF 2.0, wilting point pF 4.2, critical air content 0.03, surface conductivity 70.
- Static features: `bulk_density` = SoilGrids `bdod` of the topmost layer (g/cm3); `awc` = SMFCF - SMW of the topmost
  layer from the van Genuchten curve (m3/m3; multiplied by 100 to cm/m, WISE's unit, in the processing step).

### Weather (ERA5-Land from Earth Engine)

- Collection `ECMWF/ERA5_LAND/DAILY_AGGR` (daily aggregates, UTC days), native 0.1 degree grid; points in the same 0.1 degree cell share the daily values.
- Conversions (`gee_weather.py`): temperatures K to degC; precipitation m to cm/day; radiation J/m2/day as is;
  vapour pressure (hPa) from the mean dew point with the Tetens formula; wind from the 10 m components, scaled to 2 m (`wind10to2`).
- **ET0** is PCSE's `reference_ET` (Penman-Monteith, "PM"), with the point's elevation from GMTED2010 (`USGS/GMTED2010_FULL`, band `mea`),
  and Angstrom A/B estimated from the data (defaults 0.29/0.49 if that fails). In CY-Bench ET0 is the AgERA5 FAO-56 value, so the two differ slightly.
- A weather cache miss makes the season fail. In the dense OM-fix run 312 of the 12,382 locations had no successful season (all 48 of their seasons failed, 14,976 failed episodes), leaving 12,070 locations.

### Calibrated WOFOST baseline (paper figures: "WOFOST")

Code: `experiments/wofost_baseline/run.py` and `calibrate.py`; results in `cybench_output/wofost_baseline/`.
It uses the **rainfed OM-fix table** (`name = omfix`, `Wofost81_WLP_MLWB` as above, no TSUM variation, no irrigation); nothing is simulated for the baseline itself.

1. **Regions.** CY-Bench gives a centroid and an area per region, no boundaries. Each simulated point goes to the nearest region
   centroid of its own country, unless it is farther than 1.5 x the region's radius sqrt(area / pi).
2. **Region-year yield** = mean of the simulated yields over the region's points and sowing dates (also seasons that did not mature);
   regions with fewer than 3 points are left out. Observed = CY-Bench `yield` (t/ha).
3. **Prediction for the benchmark's test rows** = the simulated region-year yield (a region with fewer than 3 points uses its 3 nearest points in the country).
   Years after 2020 get none (DE 2021 has no prediction).
4. **Calibration** (the same formula as the benchmark's `lpjml_bc`, `cybench/models/lpjml_model.py`). For each country and forecast year T,
   the history = every earlier region-year with both a simulated and an observed yield: the years 2005 to the year before the country's first test year, plus the earlier test years of the walk-forward. Per region:

       y_hat = mean_obs + (std_obs / std_sim) * (sim - mean_sim)      (std with ddof = 0)

   Fallback to country-wide moments if the region has fewer than 5 history years or `std_sim < 0.1`;
   `mean_obs` if `std_sim` is 0 or NaN. Rows with no history get no prediction. The fraction of fallback rows is in `experiments/wofost_baseline/omfix_calibrated_fallback.csv`.
5. The result is written in the benchmark layout (`maize_<CC>_wofost_eos_calibrated_omfix/walk_forward/<year>/0/test_preds.csv`) and scored by the benchmark's `summarize_exp.py`.

Note on fairness: like the benchmark's walk-forward, the calibration sees observed yields of earlier test years, which is allowed in the walk-forward protocol.

---

## 3. Making WOFOST outputs look like CY-Bench

Docs: `docs/cybench_features.md` (spec read from the benchmark code; commit `1af21b1`), code: `nanotabicl/cybench_features.py`,
`src/data_pipeline/wofost/process_wofost_dataset.py`. `tests/test_cybench_features.py` runs the benchmark's own functions on the same rows and checks equal names and values.

### Daily series, units (processing step)

The processed table has one row per season with daily columns over the CY-Bench window `[SOS - 60 days, EOS]`
(NaN after a row's EOS). CY-Bench units:

| Feature | Source in the simulation | Conversion |
|---|---|---|
| `tmin`, `tmax`, `tavg` | ERA5-Land `TMIN`, `TMAX`, `TEMP` | degC, none |
| `prec` | `RAIN` | cm/day x 10 = mm/day |
| `rad` | `IRRAD` | J/m2/day, none |
| `et0` | PCSE `ET0` | cm/day x 10 = mm/day |
| `cwb` | `RAIN - ET0` | mm/day |
| `fpar` | WOFOST canopy, formula below | fraction x 100 (%) |
| `ssm`, `rsm` | water balance, formulas below | kg/m2 (= mm) |
| `sos`, `eos` | WorldCereal calendar at the point | as CY-Bench (day of year) |
| `latitude`, `longitude` | location | to unit-sphere `loc_x/y/z` |
| `awc`, `bulk_density` | soil sidecar | `awc` x 100 (cm/m) |
| target | `TWSO` | t/ha |

### fPAR from LAI (`pcse_runner.py`, `merge_weather_and_derive_features`)

    fpar = 1 - exp( -k(DVS) * LAI )          then x 100 (%)

`k(DVS)` is the crop's own `KDIFTB` table (extinction coefficient for diffuse visible light, as a function of the development stage);
for `Grain_maize_201` it is the constant 0.6, so `fpar = 1 - exp(-0.6 * LAI)`. LAI is WOFOST's daily leaf area index. Before sowing and after
maturity there is no crop (DVS and LAI are empty), so `fpar = 0` (bare field). In the feature step only the **dekad dates** (days 1, 11 and 21 of each month)
are kept, like the JRC FPAR in CY-Bench.

### Soil moisture (`process_wofost_dataset.py`, `soil_moisture_columns`)

WOFOST's multi-layer water balance reports `WC_layer{i}`: the amount of water in layer i in **cm** (PCSE `WC`, "Water content in the different soil layers, cm").
With the six layers above, the water in the top `D` cm is the sum over layers of (overlap of the layer with 0-D cm) / (layer thickness) x `WC_layer{i}`, converted to mm:

    ssm (0-10 cm)   = 10 * ( WC_layer0 + 0.5 * WC_layer1 )                     [kg/m2 = mm]
    rsm (0-100 cm)  = 10 * ( WC_layer0 + WC_layer1 + WC_layer2 + WC_layer3 + WC_layer4 )

(layer 1 is 5-15 cm, so half of it lies above 10 cm; layers 0-4 end at 100 cm, layer 5, 100-200 cm, is not included). The per-episode CSV also has an older
`ssm` column (= `SM_layer0`, the volumetric moisture of the topmost layer); **it is not used**, the feature comes from the formula above. For the
potential-production (irrigated) runs there is no water balance, so soil moisture is NaN there and is taken from the rainfed twin (irrigation-map table).
Known mismatch (`docs/cybench_features.md` section 5): our `ssm` is about 37 kg/m2 against about 6 in CY-Bench's GLDAS file for Germany, while `rsm` agrees (about 200-400).
The model standardises every column, so a pure scale difference has no effect; the shapes are similar.

### Feature table (30-day blocks, 153 columns)

- Window `[SOS - 60 days, EOS]` (horizon `eos`); the daily series are cut into **30-day blocks counted back from EOS** (block 0 = the 30 days ending at EOS; the earliest block is usually partial). Not weekly.
- Created daily features: `gdd = clip(tavg - 10, 0, 35)` for maize; `cum_gdd`, `cum_prec`, `cum_cwb`, `cum_fpar` = running sums from the window start.
- Statistics per block: `tmin_min`, `tmax_max`, `tavg_mean`, `prec_sum`, `prec_max`, `rad_mean`, `et0_mean`, `cwb_mean`, `gdd_sum`, `cum_gdd_max`, `cum_prec_max`, `cum_cwb_mean`, `fpar_mean`, `cum_fpar_max`, `ssm_mean`, `rsm_mean`.
- Statics: `sos_sin, sos_cos, eos_sin, eos_cos, loc_x, loc_y, loc_z, awc, bulk_density`.
- Normalisation as the benchmark (`fit`): per variable mean/std pooled over blocks (and `awc`, `bulk_density`), fitted on the training years; columns with more than 5 % NaN are dropped; NaN becomes 0 (our model).
- **Left out because WOFOST has no counterpart:** `vpd`, the whole `ndvi` source (`ndvi_mean`, `cum_ndvi_max`) and `drainage_class` (one-hot, 6 columns).
- **Count:** with 9 blocks: 12 meteo variables x 9 = 108, fPAR 2 x 9 = 18, soil moisture 2 x 9 = 18, plus 9 statics = **153**. With everything CY-Bench provides it would be 186.
- **Not 153 everywhere:** the number of blocks depends on each country's season length, and columns with more than 5 % NaN are dropped. In the 7 countries where I counted (importance fold dumps):
  DE, FR, HU, IT, PL 153; **ES 135, RO 137** (the earliest, partial block 8 is missing for many regions; ES also loses two fPAR blocks). The other 11 countries were not counted.
  So for ES and RO the evaluation table has fewer columns than the pretraining table. Whether this costs accuracy was not tested. **(not verified for the other 11)**
- **Concept gaps** (from the check against CY-Bench DE, `docs/cybench_features.md` section 5): WOFOST fPAR is exactly 0 outside the crop's life (blocks near EOS and before sowing),
  while satellite FPAR is 30-60 % there; mid-season WOFOST fPAR is higher (about 90 % vs 67 %); temperatures are warmer in the simulation (mostly French points, ERA5-Land vs AgERA5); `awc` 21 vs 15.5 cm/m and `bulk_density` 1.24 vs 1.44 g/cm3 (SoilGrids topsoil vs WISE profile).

---

## 4. Pretraining of our models (what the paper figures show)

| Item | Setting (`configs/recipe/finetune.yaml`, `configs/data/crop.yaml`, experiment configs) |
|---|---|
| Starting weights | official TabICLv2 regression weights, `tabicl-regressor-v2-20260212.ckpt` (Hugging Face `jingang/TabICL`), converted to our plain-PyTorch NanoTabICLv2 (conversion tested exact) |
| Optimiser | AdamW, lr 1e-5, weight decay 0.01, gradient clip 1.0; 10 % linear warmup (200 steps) then cosine to 0 |
| Steps | 2,000; 8 tables per step (micro-batch 1 with activation checkpointing; bf16 autocast on CUDA) |
| Loss | pinball loss over 999 quantiles on the query rows; target standardised per table with the context rows' mean/std |
| Table size | at most 4,096 rows per table; number of points per table log-uniform from 1 up to the cap (`sampler: loguniform`) |
| Episodes | structured: target year T drawn from the training years with at least 5 earlier training years; 5-11 random earlier years as context rows, the point's rows at T as queries; one sowing-date jitter drawn per cell |
| Countries | a random lead country per table; countries with fewer than 10 points are dropped (19 trained) |
| Seeds | 0, 1, 2: the same simulated table, different table draws (starting weights are the same official ones) |
| Checkpoint | `last.pt` (final, annealed) |
| Test time | no fine-tuning: a forward pass with the region's earlier years as context; one pass (`n_estimators = null`); the ensemble results use 8 estimators (inference only) |
| Variants | SCM control: `exp_2c` (prior tables with the crop sampler's shapes, `prior_max_rows 1024`, `prior_max_features 100`; how this interacts with "matched" was not checked **(not verified)**); WOFOST uniform / log-uniform points; + TSUM; + irrigation map (final = `exp_8`); permuted yields (`exp_13`); no jitter (`exp_15`) |

---

## 5. Years: train / validation / test in pretraining, and why the test years are not used for decisions

### What each split is (simulated table, sowing years)

- **Train 2005-2016** (`data.train_years`): the target year T and the context years of every training table come from here. These years also fit the feature normaliser.
- **Validation 2017-2018** (`data.val_years`): walk-forward evaluation on the simulated tables every 500 steps (and at the end): for every country and year T, context = the region's points at **all earlier years** (up to 4,000 context rows per table, one jitter per cell), queries = the same points at T. It writes the validation RMSE/R2 to `log.csv` and saves `best.pt` when the RMSE improves.
- **Test 2019-2020**: the same walk-forward, run once after training by `scripts/slurm/run_gpu.sh` (`nanotabicl.evaluate --years 2019 2020`), for the record (`metrics_2019_2020.json`). Context includes the validation years.
- No year is a model input (no year feature), and WOFOST has no yield trend.

Numbers (final model `exp_8`, seed 0): validation RMSE 1.440 t/ha (R2 0.882) at the last check against 1.646 at step 500; simulated test RMSE 1.234 t/ha, R2 0.900 (point-mean baseline 1.785). Validation RMSE falls at every check in all three seeds, so the final checkpoint is also the best one.

### Where they are used

- **Validation:** only to monitor training and to save `best.pt`. `best.pt` is not used anywhere in the paper; every benchmark result uses `last.pt`.
- **Test (simulated 2019-2020):** a sanity check on the simulator after training. No hyper-parameter, checkpoint or experiment decision uses it. Your belief that it is not used is right for decisions, but it is computed, so the sentence "not used" should say "not used for selection".

### Reason for no selection on the simulated test years (an honest version)

- The recipe is fixed (2,000 steps, last checkpoint), so there is nothing to select with a test split, and the validation curve is monotone.
- The real test is CY-Bench. The simulated years only check that the model learned the simulator.
- **They are not aligned with the CY-Bench test blocks, and I would not claim they are.** CY-Bench's test years differ per country (2014-2018 for SK, 2015-2019 for EL, 2017-2021 for DE, 2016-2020 for the rest), whereas the simulated split is a single global one chosen as the last four simulated years. The simulation ends in 2020, so DE 2021 has no simulated year.
- **Possible reviewer question:** the simulated *training* years 2005-2016 include weather of years that are CY-Bench test years in some countries (2014-2016). The simulated yields there come from WOFOST, not from observed yields, so there is no label leakage, but the model has seen those years' weather paired with simulated yields.

### CY-Bench's own splits (for the evaluation section)

- **Screening** (benchmark): test = last 5 years, validation = the 2 years immediately before them, training = earlier years; HPO uses train to validation; the final model is fit on train + validation.
- **Walk-forward** (all reported numbers): one forecast per test year; training/context = all years strictly before it (including the screening validation years); the configuration is frozen from screening.
- The learning-rate test used the screening split of DE, FR, BE (`docs/results.md` section 7: LR 3e-6, 1e-5, 3e-5 on WOFOST and on the SCM control; best on screening: 1e-5; validation stops improving after about 2,000 steps).
  Suggested wording: "The learning rate and the number of steps were chosen once, on the validation years of the benchmark's screening split in three countries (DE, FR, BE); the test years were not used."

---

## 6. Baselines: settings and hyper-parameters

All benchmark models run through `cybench/runs/run_experiments.py`. Our supervised baselines were run by `scripts/slurm/run_supervised_baseline.sh` with the settings below; the statistical and LPJmL baselines are the published CY-Bench dashboard results (nothing was rerun).

### Statistical (dashboard)
- **Average yield** (`average_yield`): the region's mean yield over its training years (`group_by: admin`).
- **Trend** (`trend`): linear trend per region; default windows `min_trend_window 5`, `max_trend_window 10` (searchable 3-8 and 5-20). Whether the dashboard run used the defaults was not checked **(not verified)**.

### LPJmL (dashboard `lpjml_bc`)
- LPJmL yields shipped with CY-Bench (`lpjml_<crop>_<CC>.csv`, columns `lpj_yield_rainfed`, `lpj_yield_irrigated`); the model's default `variant: rainfed`. Whether the dashboard used the default variant was not checked **(not verified)**; the CY-Bench data copy on this cluster does not contain the LPJmL files.
- **Bias correction** (`LpjmlBiasCorrectedModel`, "variance matching"): per region, on the training years: `y_hat = mean_obs + (std_obs / std_mod) * (P - mean_mod)`; fallback to the pooled moments of all regions if the region has fewer than `min_location_years = 5` overlapping years or `std_mod < min_std_mod = 0.1`. An affine transformation with two parameters per region; the same formula is used for our calibrated WOFOST baseline.

### Supervised, tuned per country (our runs, `exp_10_supervised_baselines`; the same for new regions and wheat)
- **Features:** the benchmark's `feature_design` tabular features (LightGBM, RF) or daily sequences (LSTM, transformer), with `dataset.exclude_features=[vpd, ndvi, drainage_class]` (and the created features from them), **no mRMR**, horizon `eos`.
- **Tuning (screening):** Optuna TPE (`multivariate: true`), **30 trials**, the first 25 random (`n_startup_trials: 25`), objective = mean squared error on the validation years (the 2 years before the test block), minimise; train on the earlier years. Seed 42. A fresh SQLite study per job, so no warm start from earlier trials (`enqueue_n_best` has nothing to enqueue). 18 countries x 4 models x 30 = 2,160 trials. (The benchmark's own default in `bayesian.yaml` is 100 trials, its cluster scripts use 30.)
- **Final fits (walk-forward):** the tuned configuration frozen; one fit per forecast year (the country's last 5 years), 3 repetitions with seeds 42, 43, 44 (the benchmark uses 5).
- The tuned values per country are in `cybench_output/exp_10_supervised_baselines/maize_<CC>_<model>_eos_tuned/screening/42/*/optimal_model.yaml` (deep models also `optimal_epochs.yaml`).

**LightGBM** (`LGBMModel`). Default: `n_estimators 500, max_depth -1, learning_rate 0.1, num_leaves 31, subsample 0.9, subsample_freq 0, colsample_bytree 0.9, min_child_samples 20, min_child_weight 0.001, reg_alpha 0, reg_lambda 0`.
Search space: `n_estimators` 50-1000 step 50; `max_depth` 2-20 step 2; `learning_rate` 0.001-0.3 (log); `num_leaves` 20-150; `subsample` 0.5-1.0; `subsample_freq` 0-10; `colsample_bytree` 0.5-1.0; `min_child_samples` 5-100; `min_child_weight` 1e-4-10 (log); `reg_alpha`, `reg_lambda` 1e-9-10 (log).
Example (DE): `n_estimators 650, max_depth 2, learning_rate 0.067, num_leaves 143, subsample 0.89, subsample_freq 5, colsample_bytree 0.77, min_child_samples 80`.

**Random forest** (sklearn `RandomForestRegressor`). Default: `n_estimators 100, max_depth None, min_samples_split 2, min_samples_leaf 1, max_features 1.0, bootstrap true`.
Search space: `n_estimators` 50-500 step 50; `max_depth` 3-20; `min_samples_split` 2-20; `min_samples_leaf` 1-10; `max_features` in {0.3, 0.5, 0.7, 1.0, sqrt, log2}; `max_samples` in {None, 0.5, 0.7, 0.9}.

**LSTM and transformer** (`lstm_lf`, `transformer_lf`: "late fusion" networks, `TorchTrainer`). Inputs: daily sequences from `sos - 60` to EOS of the 10 temporal variables `tmin, tmax, tavg, prec, rad, cwb, et0, fpar, ssm, rsm` (`temporal_in_dim = 10`) and the static features (`context_in_dim` = 10 in the DE example).
- **Architecture:** a convolutional patch tokenizer (`patch_size 7`) feeds a temporal processor (LSTM for `lstm_lf`, transformer encoder for `transformer_lf`), then pooling (last step for the LSTM, attention pooling plus seasonal embedding for the transformer); a static context encoder (one hidden layer of `embed_dim`, dropout 0.2); **gated fusion** (layer norm) of the two; a regression head with two hidden layers of `embed_dim`, dropout 0.2.
- **Defaults:** `embed_dim 128`; LSTM processor: 1 layer, dropout 0.2, unidirectional; transformer processor: 1 layer, 4 heads, `dim_feedforward = embed_dim`, dropout 0.2.
- **Training:** AdamW (default lr 1e-3, betas 0.9/0.999, weight decay 0.01), cosine schedule with 10 warmup epochs and minimum lr 1e-6, up to 100 epochs, batch size 64 (shuffled), early stopping on the validation loss with patience 10 during screening (the stopping epoch E* is stored in `optimal_epochs.yaml` and reused in the walk-forward), data augmentation "extensive": Gaussian noise on the time series (std 0.01) and uniform "year noise" (range 0.3).
- **Search space:** `embed_dim` {128, 256}; `epochs` 25-100 step 25; `batch_size` 32-128 step 32; optimiser `lr` 1e-5-1e-2 (log) and `weight_decay` 1e-6-0.1 (log); context-encoder dropout 0-0.8; LSTM processor: layers 1-6, dropout 0-0.5, bidirectional {false, true}; transformer processor: layers 1-4, heads {4, 8}, dropout 0-0.8; tokenizer `patch_size` {1, 3, 5, 7, 9}.
- Example (DE, LSTM): `embed_dim 256`, 5 LSTM layers, bidirectional, dropout 0.19, context dropout 0.15.

### TabICL (default)
- The official TabICL package with its published regression weights (the TabICLv2 weights above), **a single forward pass** (`n_estimators = 1`) in all main figures; no tuning; features as for our models (the 153 columns, NaN to 0). The ensemble evaluation uses `n_estimators = 8`. The package version was not recorded in this repo **(not verified)**.

### Our models
- Settings in section 4. Evaluated in the benchmark through `cybench/models/tabular_foundation_model.py` (`TabICLWofostModel`, `model.checkpoint=<last.pt>`), screening then walk-forward with the benchmark's protocol, no HPO, no mRMR, one deterministic pass; a local branch (`context-years`) of the benchmark repo holds these additions (never pushed).

---

## 7. Seeds (for the "Experimental setup" text)

- **Pretraining seeds 0, 1, 2:** the same simulated table; they change which tables are drawn (locations, number of points, target and context years, sowing-date realisation) and, for the SCM control, which SCM datasets are sampled. All runs start from the same official weights.
- **Downstream:** a single deterministic forward pass, no fine-tuning, so no seed of its own. Default TabICL has no pretraining seed. The 8-estimator ensemble uses fixed shuffles (seeded).
- **Supervised baselines:** tuned once per country and model (seed 42), refit with seeds 42, 43, 44 for each forecast year.
- **Aggregation:** each metric per country, mean over the 18 countries (unweighted), then mean and standard deviation over the 3 seeds. Error bars = sample standard deviation over seeds (pretraining seeds for our models, refit seeds for the baselines); default TabICL has none.
- **Permutation importance** (7 countries: DE FR IT ES RO HU PL; **no selection criterion is recorded in the repo**): one random row permutation of the stacked context and query rows of a fold, applied to all columns of a feature group, 3 permutation draws, for both models; NRMSE pooled over the country's folds.

---

## 8. Other facts used in the paper (checked)

- **Effect of irrigation share, raw WOFOST skill and data size on the gain** (side plots): Spearman rho of the NRMSE gain over default TabICL against the irrigated share -0.44, raw WOFOST anomaly r +0.34, number of regions +0.08 (18 countries; SE has 1 region and HR 2, so those two points carry little information).
- **Per-country NRMSE reduction vs default TabICL (final model, mean over 3 seeds):** CZ 23.2, HU 21.0, LT 19.0, FR 17.0, BE 13.1, DE 11.3, SE 9.9, RO 7.7, BG 5.3, SK 4.3, IT 1.0, HR -1.3, PL -1.3, DK -3.2, AT -3.5, NL -3.9, EL -5.9, ES -9.4 (%). 11 of 18 countries improve. Seed standard deviations are 2-4 points for DK, AT, PL, HR and LT, so the small losses there are within noise.
- **Pretraining density map:** 12,070 locations in 6,503 ERA5-Land cells (0.1 degree), shown as a Gaussian-smoothed density (a 300 x 300 grid in EPSG:3035, sigma 3 bins, 8 contour levels, masked below 2 % of the maximum). Borders: Natural Earth 50m (public domain).
- **Learning-rate test and ensemble:** `docs/results.md` sections 7-8.

---

## 9. Statistical testing of the rq1a claim (what, why, results)

**Claim tested:** "Continued pretraining on the WOFOST prior gives the largest reduction of all models (19.4 %), improving on default TabICL and LightGBM."

**Why.** The rq1a bars are single numbers: the mean over 18 countries of the country-pooled NRMSE, turned into a reduction against the average-yield forecast. They come from only 5 test years per country, so a gap of a few points could be luck of those years or of the country mix. A reviewer asked for a significance test.

**What we did** (script `experiments/paper_figures_v2/stats_rq1a.py`, SLURM `scripts/slurm/run_stats_rq1a.sh`, 10,000 replicates, seed 0; no existing figure or table was changed):
1. **Same statistic as the bar:** reduction = 100 (1 - mean NRMSE / 0.2485), where 0.2485 is the average-yield mean NRMSE. It is a fixed scale because no region-year predictions exist for that baseline. The bars were reproduced exactly from region-year predictions (ours = mean of 3 seeds).
2. **Paired year-block bootstrap:** within each country the test years are resampled with replacement, taking all regions of a year together (keeps the spatial correlation and the year order inside the data). All models see the same resampled years, so the difference is paired. 95 % percentile CI of the difference in points.
3. **Country bootstrap:** resampling the 18 per-country differences (does the result depend on which countries are included).
4. **Wilcoxon signed-rank test** (two-sided, exact) on the 18 per-country NRMSE differences, with **Holm correction** over the 2 planned comparisons (default TabICL, LightGBM). RF, LSTM, Transformer and WOFOST are exploratory, corrected over all 6.
5. Test years differ per country (DE 2017-21, EL 2015-19, SK 2014-18, the other 15 countries 2016-20), so the resampling is done per country.

**Results** (positive = ours is better):

| Ours vs | difference (points) [95 % CI, years] | CI countries | better in | Holm p |
|---|---|---|---|---|
| TabICL (default) | +5.5 [+2.2, +8.6] | [+1.5, +10.0] | 11/18 | 0.077 |
| Light GBM | +4.1 [-1.6, +9.4] | [-0.6, +9.5] | 10/18 | 0.495 |
| Random forest (expl.) | +7.9 [+2.5, +13.0] | [+3.5, +12.4] | 15/18 | 0.020 |
| LSTM (expl.) | +8.9 [+2.1, +15.7] | [-0.9, +19.7] | 12/18 | 0.356 |
| Transformer (expl.) | +9.6 [+3.6, +15.9] | [-0.7, +21.9] | 11/18 | 0.363 |
| WOFOST (expl.) | +36.7 [+25.7, +47.3] | [+20.3, +55.7] | 16/18 | 0.001 |

Bars with 95 % CIs: ours 19.4 [14.6, 25.2], TabICL 13.8 [8.5, 20.7], LightGBM 15.3 [9.7, 21.7], RF 11.5, LSTM 10.5, Transformer 9.7, WOFOST -16.9.

**What it shows.**
- Ours is better than default TabICL: both bootstrap CIs exclude 0 and the gain is +5.5 points (6.4 % lower NRMSE). The Wilcoxon p is 0.038, 0.077 after Holm, so on the country-level test it is only suggestive.
- Ours vs LightGBM: the point estimate is +4.1 points but the CIs include 0, 10 of 18 countries improve, p = 0.50. **We cannot claim a significant improvement over LightGBM.**
- Ours is clearly better than random forest and WOFOST. For LSTM and Transformer the year CI excludes 0, but the country CI and the tests do not (large seed and country variation).
- Suggested wording: "...gives the largest reduction of all models (19.4 %), improving on default TabICL (+5.5 points, 95 % CI 2.2-8.6) and comparable to LightGBM." Do not write "significantly" for LightGBM.
- Limits: 5 test years per country, 18 countries, seeds averaged before the test (the seed spread is in the std column of the models table).

**Files** (all in `experiments/paper_figures_v2/figures/`):
- Main table: `stats_rq1a.md` (also `stats_rq1a.tex` for the paper, `stats_rq1a_table.csv` with every number and the raw/Holm p-values)
- Bars with CIs: `stats_rq1a_models.md` / `.csv`
- Figures: `stats_rq1a.pdf/.png` (forest plot of the differences), `stats_rq1a_countries.pdf/.png` (per-country differences)

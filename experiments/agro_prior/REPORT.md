# Agronomic SCM prior: report (step 3)

Branch `agro-prior`. The model is specified in [SPEC.md](SPEC.md) and implemented in `src/data_pipeline/scm/prior_scm.py`.
This report covers the behavioural tests, response curves, coverage of WOFOST, yield variability vs CY-Bench, runtime,
and open questions. Analysis code: `experiments/agro_prior/step3.py`. Outputs: `experiments/agro_prior/report/`.
The pretraining comparison (exp_21_agro_scm vs the WOFOST model exp_8) is in the last section.

## Settings of the generated table (v1)

- **Cultivar:** ρ_region ~ U(0.55, 0.90) per table × ρ_loc U(0.92, 1.08). GDD_avail is counted from the expected
  emergence at climatological temperatures to EOS.
- **TSUM_tot:** at least 850 °C·d in base 6 (Tb 6, Topt 30), converted to each location's own Tb, so the floor is the
  same hybrid everywhere. At most 2300 °C·d in own-Tb units.
- **Structure:** 3 replicates × 1 jitter. Tables are `<country>#<replicate>`. 12,133 locations × 16 sowing years.
- **Weather:** real ERA5-Land (no perturbation). Spin-up from 1 October of the previous year at 50 % AWC. ssm/rsm of
  irrigated worlds come from the rain-fed twin.
- **Output:** `/projects/prjs1788/tnp-crop/scm_agro_v1/scm_maize_daily.parquet`, 582,384 seasons, 6.3 GB. The 153
  CY-Bench features have the same names and order as WOFOST's.
- **Runtime:** 520 s on 8 CPU cores (rome), about 0.9 ms per season. WOFOST needs hours of CPU for a table of the same
  size.

**Partial-yield seasons** (ended by frost or the 240-day limit after flowering, yield kept): 0.97 % overall. The
highest are DE 4.3 %, CZ 3.9 %, DK 2.4 %, HR 1.5 %; every other country is under 1 %. The checks that set ρ and the
floor are in `smoke/partial_share_*.csv`: DK fell from 28 % to 3 % once the floor was counted in base 6.

## 1. Behavioural tests (`tests/test_prior_scm_behaviour.py`, synthetic weather, all pass)

| check | result |
|---|---|
| 50 dry days around flowering lower yield by > 10 % and lower f_drought | pass |
| the same dry spell at the end of grain filling costs less | pass |
| TMAX +12 °C for 14 days around flowering lowers yield by > 10 %; the same heat 45 days later changes nothing | pass |
| irrigated ≥ rain-fed for 64 sampled worlds; > 100 kg/ha gain in most of them | pass |
| irrigated: a later cultivar gains in a long season; in a short (frost-limited) season the latest does not mature and is not the best | pass |
| no negative/NaN yields; yield < 30 t DM/ha, HI ≤ 0.55, LAI ≤ 7, biomass < 50 t/ha over 200 worlds × 3 climates × 2 water regimes | pass |

Response curves for the median world are in `report/response_curves.png`:

- **(a) Drought timing:** a 40-day dry spell costs most (−26 %) when it is centred 10 days before flowering. It costs
  nothing 60 days or more away from flowering.
- **(b) Heat:** damage starts at about +6 °C on the base TMAX, i.e. about 32–34 °C. It is roughly linear after that and
  smaller in absolute terms for a drought-stressed crop.
- **(c) Cultivar length:** this is the one result the tests do not show.
  - Irrigated, long season: yield rises steadily with TSUM.
  - Short season: yield peaks near the cultivar that just matures, then falls.
  - **Rain-fed, a later cultivar always loses in this synthetic weather, even in the long season**, because it spends
    longer in summer drought.

  That is the behaviour of a water-limited system, and the reason the cultivar test runs irrigated. An agronomist
  should judge whether it is too strong (question 11 below).
- **(d) Water supply:** rain-fed yield rises with rain. Irrigated yield is flat at about 9.5 t/ha, with small dips from
  the timing of the irrigation rule.

## 2. Coverage: does the SCM distribution contain WOFOST on the same weather and locations?

A coverage run of 1,500 random locations × 20 replicates × 16 years (`/projects/prjs1788/tnp-crop/scm_agro_coverage`)
gives 20 SCM worlds for every location and year. Every matured WOFOST season on those locations is ranked among the
20 draws. Full tables: `report/coverage.md`, `coverage_yield.csv`, `coverage_features*.csv`.

**Yield** (% of WOFOST seasons below all 20 SCM draws / above all 20):

| country | rain-fed WOFOST (omfix) | final WOFOST (irrigation map + TSUM) |
|---|---|---|
| ES | 71 / 0 | 5 / 10 |
| IT | 76 / 0 | 10 / 0 |
| EL | 67 / 0 | 10 / 1 |
| RO | 70 / 0 | 53 / 1 |
| BG | 80 / 0 | 59 / 2 |
| FR | 30 / 2 | 19 / 13 |
| DE | 5 / 30 | 4 / 35 |
| NL | 4 / 52 | 1 / 61 |
| DK | 1 / 61 | 1 / 66 |
| AT, BE, HU, SK, SI | 4–19 / 0–9 | 6–20 / 0–9 |
| **all** | **30 / 11** | **16 / 12** |

- **The final WOFOST table is covered far better** than the rain-fed one: 72 % of its seasons fall inside the SCM's
  5–95 % range.
- **Not covered, low end:** rain-fed WOFOST in the dry south and south-east (ES, IT, EL, RO, BG, PT) collapses to
  1–3 t/ha, below every SCM world. The SCM's rain-fed crop is much less water-stressed than WOFOST's: mean Ks is
  0.84 in ES and BG, and 0.95–0.98 in central Europe.
- **Not covered, high end:** WOFOST in the north (DK, NL, DE, LT, PL, CZ) gives 10–12 t/ha, above all SCM draws in
  30–65 % of seasons. In the SCM the north is limited by short cultivars (the base-6 floor and ρ ≤ 0.90). WOFOST uses
  Grain_maize_201 (TSUM 1495) everywhere, and its DK seasons mature. The SCM gives DK 7.0 t/ha.
- **RO and BG stay below the SCM** even in the final table. Their irrigation share in the map is small, so they stay
  rain-fed and dry.

**Crop features** (fpar, cum_fpar, ssm, rsm): the share of WOFOST values outside the SCM's 1–99 % range at the same
location, over all years and worlds.
- Mostly 0–8 %.
- **Higher, by feature:**
  - **rsm in the first two 30-day blocks (before sowing):** below the SCM in IT 15 %, SI 12 %, AT 11 %. WOFOST's root
    zone is drier before sowing than the SCM's spin-up gives. WOFOST counts rsm over its own rooting depth; the SCM
    counts 0–100 cm.
  - **fpar early in the season:** WOFOST is above the SCM in DK 17 % and LT 15 %.
- ssm is essentially always covered.

## 3. Yield variability vs CY-Bench (`report/variability.md`, `variability.png`)

Per country, over harvest years 2005–2020. CY-Bench units are admin regions; simulated units are single points, so
points should vary more than regions, not less. Simulated yields are dry matter, CY-Bench yields are reported values,
so compare CVs, not means.

| | national-mean interannual CV: CY-Bench / SCM / WOFOST rain-fed | median per-unit detrended CV: CY-Bench / SCM / WOFOST rain-fed |
|---|---|---|
| typical (median of 18 countries) | 0.15 / 0.07 / 0.29 | 0.14 / 0.08 / 0.31 |
| RO | 0.33 / 0.15 / 0.34 | 0.29 / 0.21 / 0.45 |
| LT | 0.31 / 0.08 / 0.23 | 0.29 / 0.08 / 0.27 |
| BG | 0.23 / 0.20 / 0.48 | 0.22 / 0.26 / 0.59 |
| ES | 0.08 / 0.06 / 0.34 | 0.08 / 0.09 / 0.65 |
| DK | 0.19 / 0.04 / 0.22 | – / 0.06 / 0.18 |

**The main problem: the SCM's year-to-year variability is about half of CY-Bench's**, and less than a third in the
north and east (LT, SK, DK, HU, RO). Only BG, HR and PT come close.
- **Rain-fed WOFOST errs the other way:** about twice CY-Bench, and 5–8 × in irrigated ES, IT and EL.
- **The final WOFOST table** (irrigation map + TSUM) is closest to CY-Bench of the three.
- **Mean yields across countries are flat in the SCM** (7–9 t DM/ha nearly everywhere, apart from PT). CY-Bench ranges
  from 4 t/ha in RO to 11 t/ha in NL.

**Why the SCM is too stable:**
1. **Water stress rarely binds in rain-fed central Europe.** Mean Ks is 0.95–0.98 and f_drought 0.97–0.99. The bucket
   rarely runs low, because zr_max goes to 150 cm, W_cap is large, and there is no runoff on heavy rain beyond notinf.
2. **Heat at flowering almost never binds:** mean f_heat is 0.98–1.00.
3. **The cultivar is fitted to the location's average season**, so cool and warm years differ little in how well the
   crop fills its season.
4. **The yield gap g_mgmt is drawn per table and location, not per year**, so it adds spatial variance but no
   interannual variance. CY-Bench's interannual variance includes pests, lodging, harvest losses and the price-driven
   area shifts that the model leaves out.

The SPEC's optional per-year drift (§8, off by your decision 6) is the direct way to add this missing variance. Stronger
water stress (a smaller zr_max range or a lower AWC multiplier) is the other.

**I have not changed the generator for this.** Both are choices you have to make, and the training was started on v1
as you asked. See "Proposed next changes" below.

## 4. Open questions for an agronomist

SPEC §11 questions 1–10 stand. In 1, ρ is now [0.55, 0.90] with a base-6 floor of 850 °C·d. The new ones from step 3:

11. In the rain-fed SCM a later cultivar loses even in long seasons (response curve c). Is that realistic for
    European rain-fed maize? WOFOST and farm practice suggest longer hybrids pay off in the south-west when water allows.
12. Interannual yield CV of European sub-national maize (CY-Bench 0.08–0.33) is mostly not weather-driven. How much is
    pests, lodging, harvest timing and data noise? This sets the size of a per-year management factor.
13. Rooting depth up to 150 cm with no groundwater: too deep for typical European soils? It keeps rain-fed crops
    unstressed in the SCM.
14. Rain-fed maize at 1–3 t/ha in central Spain or southern Italy (WOFOST): is that real (marginal, mostly irrigated
    areas) or a WOFOST artefact? The SCM puts these seasons at 4–5 t/ha.

## 5. Caveats

- **Weather by pixel neighbour:** 3,441 locations have no weather cache file of their own. They use the first cache of
  the same ERA5-Land pixel, which is the same weather WOFOST's batch runner reuses.
- **Frost:** frost kills only after flowering. Before that, cold slows development (TMNFTB-like) without ending the
  season.
- **Tables and countries:** regions = country × replicate. Latvia (4 points per table) and Sweden (1) are below
  CropTables' minimum of 10 points and are dropped in training.

## 6. Pretraining comparison (exp_21_agro_scm vs WOFOST)

Config `configs/experiment/exp_21_agro_scm.yaml`: the exp_8 recipe (log-uniform points, official TabICLv2 init) with
`data.table=${paths.tables.agro_scm}`, 3 seeds. Each seed is benchmarked on the 18 European maize countries
(CY-Bench, eos), as for exp_8.

Results (`figures/agro_scm_vs_wofost.png`; CY-Bench walk-forward, single pass; mean over the 18 countries, ± sd over 3 seeds):

| model | NRMSE | R² | temporal r | anomaly r |
|---|---|---|---|---|
| TabICL default | 0.214 | −0.075 | 0.609 | 0.296 |
| generic SCM control (exp_2c) | 0.215 | −0.090 | 0.542 | 0.251 |
| **agronomic SCM v1 (exp_21)** | **0.205** ± 0.002 | 0.024 | 0.684 | 0.352 |
| WOFOST final model (exp_8) | 0.200 | 0.079 | 0.702 | 0.392 |

**About two thirds (67 %) of WOFOST's NRMSE gain over default TabICL comes from the agronomic SCM, with no crop model run.**
- **Overall:** NRMSE gain 0.0093 of WOFOST's 0.0138. The SCM also beats the generic SCM control clearly, so the gain
  comes from its agronomic structure, not from extra pretraining.
- **By country, vs WOFOST:**
  - Better in 8 of 18: AT, CZ, HR, NL, PL, SK, LT (tie), RO (tie).
  - Worse in BE, DE, HU and SE.
- **The south is not fixed:** ES (0.172 vs WOFOST 0.173, default 0.158), EL (0.280 vs 0.282, default 0.266) and IT
  (0.218 vs 0.213) stay worse than default TabICL. This was the motivation for the prior.

Section 3 offers an explanation: in the SCM, yields vary too little across years and countries. The two proposed
changes below are the obvious next experiment.

## 7. Variance structure: year-to-year vs between locations, and one shared weather response

Script: `experiments/agro_prior/variance_structure.py`, run with `scripts/slurm/run_agro_variance.sh` (11 min on rome).
Outputs: `report/variance_structure.{csv,md,png}`. No training.

**Tables.**
- SCM v1: one table per country × replicate (3 replicates). Its median is taken over countries after averaging the replicates.
- WOFOST: the exp_8 training table (irrigation map + TSUM) and the rain-fed omfix table, one table per country, jitter 0 only. That
  matches the SCM's one season per location-year.
- CY-Bench EU maize: one table per country, with admin regions as units. The features come from the benchmark's own
  `DataFactory`, with its quality-filtered yields. DK, HR and SE drop out because they have no unit with ≥ 8 years.

All tables use harvest years 2005-2020, locations with ≥ 8 years, and matured/harvested seasons that have a yield.

**Metrics.**
1. **Variance ratio:** within / between.
   - within = the mean over locations of the year-to-year variance of the location's yield;
   - between = the variance over locations of the location mean yields.
2. **Ridge R²:** a ridge regression of yield anomalies (yield − location mean) on the weather features, also demeaned per location,
   pooled over all locations of the table.
   - Weather features: the 108 CY-Bench meteo features (tmin, tmax, tavg, prec, rad, et0, cwb, gdd and their cumulative versions per
     block). fpar and soil moisture are left out.
   - Scoring: R² on held-out years, 5 folds grouped by year.
   - Penalty: chosen by an inner CV that is also grouped by year. RidgeCV's row-wise leave-one-out leaks the year, because all
     locations of a year share its weather.

   "Detrended" = a per-location linear trend in place of the mean.

**Results** (median over countries; within/between in (t/ha)²; CY-Bench yields are fresh weight, the simulations dry matter):

| Source | Ratio within / between | Ratio, detrended | Ridge R² | Ridge R², detrended | Within var | Between var |
|---|---|---|---|---|---|---|
| Agronomic SCM v1 | **0.34** | 0.31 | **0.25** | 0.24 | 0.97 | 3.18 |
| WOFOST, exp_8 table (irrigation map + TSUM) | 0.62 | 0.59 | 0.39 | 0.28 | 3.58 | 6.32 |
| WOFOST, rain-fed | 1.42 | 1.42 | 0.45 | 0.36 | 5.04 | 2.74 |
| CY-Bench (admin regions) | 3.75 | 3.19 | -0.01 | 0.10 | 2.21 | 0.70 |

**Expectation 1: the SCM's ratio is far smaller than WOFOST's. Confirmed, most strongly against rain-fed WOFOST.**
- **Against rain-fed WOFOST:** the SCM is lower in all 20 countries. The median is 0.34 vs 1.42, i.e. 4x smaller.
- **Against the exp_8 table:** the median is about half (0.34 vs 0.62), and the SCM is lower in 13 of 19 countries. The exceptions are
  the irrigated south and south-east (BG, RO, IT, EL, HR, FR), where irrigation already flattens WOFOST's year-to-year variation
  (exp_8 ratio 0.06-0.37).
- **Why:** in the SCM, locations differ through their hidden parameters much more than years differ through weather. Its within-location
  variance (0.97) is a quarter of WOFOST's, while its between-location variance stays large.
- **CY-Bench is the other way round** (3.75): real regions differ little from each other compared with how much they vary year to year.
  Admin-region averaging lowers the between-region variance, so its ratio is an upper bound for points. Even so, both simulators,
  and the SCM most, have far too little year-to-year variation relative to their spatial spread. This agrees with section 3 (SCM
  national CV about half of CY-Bench's).

**Expectation 2: one shared weather response explains the SCM clearly less well than WOFOST. Confirmed in the median, not
everywhere.**
- **Median R²:** 0.25 for the SCM vs 0.39 (exp_8 table) and 0.45 (rain-fed).
- **Against the exp_8 table:** the SCM is lower in 13 of 19 countries, most clearly in central Europe (AT, CZ, DE, HU, FR, NL, SK). It is
  higher in BG, RO, IT, PT, SI and LT. Replicates of the same country differ by up to 0.27 (HR), so single countries are noisy.
- **Reading:** the SCM's anomalies depend more on location-specific hidden parameters, so a pooled response fits them less well; and
  much of its little year-to-year variation is not a linear weather signal.
- **Detrended,** the gap narrows (0.24 vs 0.28).
- **CY-Bench:** a linear pooled weather response explains almost none of the real anomalies (R² about 0). So neither simulator's
  "weather explains the anomaly" share is realistic. That is not a target to match, but it limits how much a linear weather signal can
  transfer.

**Data issue found:** 53 SCM locations (2,544 seasons, 0.44 % of v1) have missing soil `awc`. The SCM gives them NaN biomass and
yield but marks them `harvested`. Training is not affected, because `crop_tables.py` drops non-finite targets. They are left out here
too. The SCM generator should mark them not harvested, or fill the soil value.

## 8. Prior v2: regional worlds with their own structure (coverage check, no training)

Generator `src/data_pipeline/scm/regional_worlds.py` (v1 simulator, new world sampling; `run_agro_scm.sh STEP=v2`). Each world
(= training table `<country>#<world>`) draws hierarchy spread s ~ logU(0.02, 1) (36 physiology/management parameters:
regional value + per-location deviation of at most s x range; soil, roots, sowing shift, irrigation draw, rho_loc and
g_mgmt_spread stay per location), spatial scale k ~ logU-int(1, 30) (each row = mean of k nearest points of the country,
daily series averaged before features), and a random subset of n_sites ~ logU-int(10, 60) groups. Yield noise is the
training transform `YieldNoise` (25 % noise-free, else sigma = lam sd(y), lam ~ logU(0.02, 1.5)); the check applies the same
draw. The 302 locations without weather, soil or awc are left out; seasons without a finite yield are no longer `harvested`.

Run (job 30791732, 16 CPUs): 1,520 worlds in 19 countries (80 per country; LV and SE too small), 634,800 rows (v1: 582,384),
4.75 M simulated point-seasons, 710 s, 8.7 GB at `/projects/prjs1788/tnp-crop/scm_agro_v2/`. Coverage: job 30791746 (21 min),
`experiments/agro_prior/prior_coverage.py`, outputs `report/prior_coverage.{png,md}`, `_tables.csv`, `_refs.csv`.

![prior coverage](report/prior_coverage.png)

| over the 1,520 prior tables (with noise) | q5 | q50 | q95 |
|---|---|---|---|
| within / between ratio | 0.24 | 1.67 | 7.5 |
| pooled-ridge R² | -0.18 | 0.29 | 0.66 |

| reference | ratio median (prior pct) | outside 5-95 % | R² median (prior pct) | outside 5-95 % |
|---|---|---|---|---|
| CY-Bench admin, 16 countries | 3.75 (80) | 7 (CZ LT NL RO SK high; ES PT low) | -0.01 (16) | 3 (LT NL SK, low) |
| CY-Bench detrended | 3.19 (75) | 5 | 0.10 (33) | 0 |
| CY-Bench, 10 regions (55 draws) | 3.36 (77) | 18 | 0.00 (17) | 5 |
| WOFOST exp_8, own size (19) | 0.62 (21) | 5 (BG FR EL IT ES, low) | 0.39 (63) | 1 (LT) |
| WOFOST exp_8, CY-Bench size (80 draws) | 0.56 (19) | 25 | 0.34 (57) | 3 |

- v1 sat at one point (ratio 0.34, R² 0.25); v2 spans 0.24-7.5 and -0.18-0.66, and CY-Bench's median lies inside, not at the centre.
- What moves the ratio is k (median 0.62 at k = 1, 2.7 at k > 10; corr of log ratio with log k 0.50), not s (corr -0.10): the
  differences between locations come mostly from the per-location soil, roots, irrigation and g_mgmt_spread, not the physiology.
- Sample size: subsampling WOFOST to CY-Bench's unit counts lowers R² a little (median 0.39 -> 0.34) and widens its spread
  (Lithuania, 7 units: -0.65); the ratio barely moves. The low-R² CY-Bench outliers are all small countries (8-10 units).

Outside the prior's 5-95 % range, and the draw to widen (none narrowed):
1. High ratio (CY-Bench CZ, LT, NL, RO, SK: 7.6-16): too little similarity between neighbouring units. Make rho_loc and
   g_mgmt_spread follow s as well (and optionally m_awc / zr_max with a separate spread), so s -> 0 gives near-identical sites;
   and/or widen k to logU-int(1, 60) where the country has the points.
2. Low ratio (CY-Bench ES, PT; WOFOST BG FR EL IT ES: 0.06-0.2, irrigated/rain-fed mixes): widen u_irr from U(0.5, 1.5) to
   U(0.2, 2.5), so some worlds mix fully irrigated and rain-fed sites.
3. Low R² (CY-Bench LT, NL, SK at 1.5-3.4 pct): widen lam to logU(0.02, 3) (or let n_sites go down to 5 if training allows
   smaller tables).

## Proposed next changes (not done; need your decision)

1. **Per-year management/yield-gap factor:** g_year ~ LogNormal(0, σ) per table and year, shared by the table's
   locations, with σ about 0.10–0.15. It would be set so the SCM's national CV matches CY-Bench's median. This is
   SPEC §8 drift, so it is your call.
2. **More water stress:** zr_max U(60, 120), and/or the AWC multiplier logU(0.6, 1.2). This would be checked against
   rain-fed WOFOST coverage in the south.
3. **The coverage run can be repeated in 7 minutes** (STEP=full, `--max-locations 1500 --replicates 20 --jitters 1`).
   The analysis takes 4 minutes (`scripts/slurm/run_agro_step3.sh`).

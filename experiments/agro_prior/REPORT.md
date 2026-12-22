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

## Proposed next changes (not done; need your decision)

1. **Per-year management/yield-gap factor:** g_year ~ LogNormal(0, σ) per table and year, shared by the table's
   locations, with σ about 0.10–0.15. It would be set so the SCM's national CV matches CY-Bench's median. This is
   SPEC §8 drift, so it is your call.
2. **More water stress:** zr_max U(60, 120), and/or the AWC multiplier logU(0.6, 1.2). This would be checked against
   rain-fed WOFOST coverage in the south.
3. **The coverage run can be repeated in 7 minutes** (STEP=full, `--max-locations 1500 --replicates 20 --jitters 1`).
   The analysis takes 4 minutes (`scripts/slurm/run_agro_step3.sh`).

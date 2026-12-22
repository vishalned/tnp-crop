# Agronomic SCM prior: specification (step 1, for review)

A fast, vectorised family of simplified maize models, one abstraction level above WOFOST 8.1, with
hidden parameters sampled per location. It is meant to generate pretraining tables that cover more
real crop behaviour than one WOFOST cultivar does, while keeping the agronomic structure.
Status: **step 1 approved 2026-12-18 with the changes in §12; step 2 implemented** (`src/data_pipeline/scm/`).

Notation: `[file:Class.method]` = PCSE 6.0.13 as installed in `.venv` (`pcse/...`);
`maize.yaml` = `data/crop_parameters/wofost81/maize.yaml` (herman-berghuijs `wofost81` fork, C4 fix),
variety `Grain_maize_201`, the one all our WOFOST runs use. **[?]** = uncertain, check with an
agronomist (collected in §11). **[ask]** = a choice I need you to make (§12).

---

## 0. Why, in numbers (from our data)

| | WOFOST runs: yields from `wofost_eu_grid_dense_irrmap_tsum` (irrigated + TSUM, 579k seasons); season lengths and LAImax from the rain-fed `wofost_eu_grid_dense_omfix` (rain-fed yields: ES 0.8, EL 3.1 t/ha, smoke sample) | CY-Bench (2005+) |
|---|---|---|
| Spain: yield mean / 5–95 % | 12.2 / 1.8–16.2 t DM/ha | 8.7 / 2.4–13.4 t/ha |
| Greece | 10.0 / 0.9–13.6 | 8.1 / 0.0–13.3 |
| Median sowing → maturity, ES / EL / IT | **115 / 106 / 114 days** | real FAO 600–700 hybrids: ~140–160 days **[?]** |
| Median sowing → maturity, DE / DK | 157 / 208 days | |
| LAImax (from fpar, 1–99 %) | 4.0–6.7 | |

`Grain_maize_201` (TSUM1 695, TSUM2 800 °C·d) is the Luxembourg/Germany cultivar. In the south it
matures in mid-August, so the southern runs are all short-season crops, and irrigation is all-or-nothing
(`Wofost81_PP` = no water stress at all). Even with TSUM × U(0.8, 1.2) the longest cultivar is
1.2 × 1495 = 1794 °C·d, about the same as `Grain_maize_205` (935 + 920 = 1855, "Greece, southern Italy
and southern Spain"). So the WOFOST prior never contains a late cultivar that is under deficit
irrigation and heat at flowering, which is the typical Spanish or Greek situation. Below, the nodes
that address this are cultivar adaptation (§3.2), the irrigation policy (§5.5) and the flowering
stresses (§6).

## 1. Scope and structure

**Unit** = season (location × sowing year × sowing date), as in the WOFOST pipeline. Daily time step,
one big-leaf canopy, a 5-layer tipping-bucket soil. No nitrogen, no organs other than "above-ground
biomass" and "grain", no pests.

**Three sampling levels**

| level | what is drawn | why |
|---|---|---|
| table (pseudo-region) | weather perturbation (§2.2); regional means of cultivar adaptation, irrigation intensity, management | one table = one region; farmers in a region share hybrids and practice; the perturbation is identical for all locations of a table, so spatial coherence holds |
| location | every crop, soil and management parameter below (deviation around the regional mean) | hidden "world" per location, constant over its years: what the model must infer from a location's context years |
| season | sowing jitter, optional drift (§8) | year-to-year variation not caused by weather |

**DAG** (exogenous weather W, soil S, management M; nodes evaluated per day unless marked):

```mermaid
flowchart TD
  W["weather (ERA5-Land)<br/>+ table perturbation"] --> TT["thermal time / DVS"]
  W --> ET["ET0, E0, ES0"]
  SOW["sowing date"] --> TT
  CUL["cultivar TSUM (adapted)"] --> TT
  TT --> LAIp["potential LAI(DVS)"]
  LAIp --> LAI["actual LAI"]
  KS["water stress Ks (Tr/Trmax)"] --> LAI
  LAI --> FPAR["fPAR = 1 - exp(-k LAI)"]
  FPAR --> B["biomass: RUE·fT·fPAR·PAR·Ks"]
  W --> B
  KS --> B
  LAI --> ET2["Trmax, Emax"]
  ET --> ET2
  ET2 --> SW["soil water (5 layers)"]
  W --> SW
  IRR["irrigation policy"] --> SW
  SW --> IRR
  ROOT["root depth"] --> SW
  TT --> ROOT
  SW --> KS
  ET2 --> KS
  TT --> FW["flowering window"]
  FW --> G["grain set: heat x drought"]
  W --> G
  KS --> G
  TT --> HI["dynamic HI"]
  B --> Y["yield"]
  HI --> Y
  G --> Y
  SW --> FEAT["features: ssm, rsm"]
  FPAR --> FEAT2["feature: fpar"]
```

---

## 2. Weather (exogenous)

### 2.1 Source

The cached ERA5-Land files `/projects/prjs1788/tnp-crop/data/raw/weather/weather_{lon}_{lat}_gee_era5_land.csv`
(13,431 files, 2005-01-01 … 2021-12-31, PCSE units: TMIN, TMAX, TEMP °C; RAIN cm/d; IRRAD J/m²/d;
VAP hPa; WIND m/s; E0, ES0, ET0 cm/d). They cover all 12,070 locations of the dense EU grid, so
**nothing needs downloading**. One preprocessing job packs them into a single float32 array
`[location, day, variable]` (~3 GB, one file) so that the SCM never reads 12k CSVs.

### 2.2 Table-level perturbation (optional; one draw per table, the same for every location and year in it)

| param | meaning | distribution | source / note |
|---|---|---|---|
| `dT` | added to TMIN, TMAX, TEMP | 0 with prob 0.5, else U(−1.5, +3.0) °C | sized to cover the CMIP6 European summer warming to ~2050 **[?]** |
| `sP` | multiplies RAIN | 1 with prob 0.5, else log-U(0.6, 1.4) | |
| VAP | rescaled to keep relative humidity: VAP × e_s(T+dT)/e_s(T) | — | constant-RH assumption **[?]** |
| E0, ES0, ET0 | **recomputed** with a numpy port of `pcse.util.reference_ET` (`penman`, `penman_monteith`), the function that produced the cached values (`gee_weather.py`) | — | test: identical to the cache at dT = 0 |

Not done: no weather generator, no change to radiation or wind, no per-year perturbation (the
year-to-year signal stays real).

---

## 3. Thermal time and phenology

### 3.1 Development rate

DVS: 0 = emergence, 1 = anthesis/silking, 2 = maturity, as in `[crop/phenology.py:DVS_Phenology.calc_rates]`.

- **Sowing → emergence:** `dTSUME = clip(TEMP − TBASEM, 0, TEFFMX − TBASEM)`; emergence when
  ΣdTSUME ≥ TSUMEM.
- **Emergence → maturity:** `dTT = DTSM(TEMP)`, with `DVS += dTT/TSUM1` before anthesis and `dTT/TSUM2` after.
  DTSM = piecewise linear: 0 below `Tb`, rising linearly to `Topt − Tb` at `Topt`, flat above (WOFOST's
  `DTSMTB` = [0,0, 6,0, 30,24, 35,24], held flat beyond 35).
- No photoperiod or vernalisation (`IDSL = 0` for `Grain_maize_201`).

| param | WOFOST 201 | range (location level) | source |
|---|---|---|---|
| `TBASEM` | 4 °C | fixed 4 | maize.yaml |
| `TEFFMX` | 30 °C | fixed 30 | maize.yaml |
| `TSUMEM` | 110 °C·d | U(70, 150) | maize.yaml; spread **[?]** |
| `Tb` | 6 °C | U(6, 10) | maize.yaml `DTSMTB`; 8 °C in CERES-Maize (Jones & Kiniry 1986); 10 °C in the usual GDD convention (and CY-Bench's `gdd`) |
| `Topt` | 30 °C | U(28, 34) | maize.yaml; 34 °C in CERES-Maize **[?]** |
| decline above `Topt` | none | off by default; option: linear to 0 at 44 °C | CERES-Maize; WOFOST has none **[?]** |

TEMP is the daily mean, as in the WOFOST code (`DTSMTB(drv.TEMP)`).

### 3.2 Cultivar = thermal requirement, adapted to the season [ask]

Farmers choose a hybrid's maturity class to fill their season (Parent et al. 2018, *Nat. Clim.
Change* 8:1003, flowering-time variability of European maize; FAO maturity classes 200–700). So
instead of an absolute TSUM range, the total requirement is drawn **relative to the location's
climatological thermal time**:

```
GDD_avail(i) = mean over 2005–2020 of Σ DTSM(TEMP) from the expected emergence to EOS (calendar, same Tb/Topt);
               expected emergence = sowing (SOS + d_sow) + TSUMEM at the climatological daily TEMP (changed 2026-12-18:
               was from SOS), so ρ = 1 matures by EOS in an average year
TSUM_tot     = min(max(ρ · GDD_avail, floor), 2300)    ρ = ρ_region · U(0.92, 1.08)
floor        = 850 °C·d base 6 (Tb 6, Topt 30) converted to the location's own Tb: 850 · GDD_avail / GDD_avail,base6
TSUM1        = f1 · TSUM_tot,  TSUM2 = (1 − f1) · TSUM_tot
```

| param | WOFOST | range | note |
|---|---|---|---|
| `ρ_region` | implied by 201: ~0.55 (ES) to ~1.0+ (DK) | U(0.55, 0.90) per table (was 1.05, then 0.95; changed 2026-12-18) | covers WOFOST's mismatch in the south **and** adapted late hybrids |
| `f1` = TSUM1/TSUM_tot | 0.465 (201) … 0.504 (205) | U(0.42, 0.53) | maize.yaml varieties 201–205 |
| floor 850 °C·d base 6, ceiling 2300 (own Tb) | 201×0.8 = 1196; 205 = 1855 | | floor = earliest grain hybrid, same at every location **[?]** |

Fallback if you prefer: an absolute TSUM_tot ~ U(1150, 2000) at every location (it covers 201 × 0.77 up to 205 × 1.08).

### 3.3 End of the crop

- Maturity at DVS = 2 (`DVSEND`).
- **Killing frost**: after flowering (DVS ≥ 1), TMIN ≤ `T_kill` kills the canopy (LAI = 0, growth stops). This is
  not in WOFOST for maize **[?]**. `T_kill` ~ U(−3, −1) °C. Implementation: only after flowering, because before
  ~V6 the growing point is below ground and spring frost injures leaves without killing the plant (domain knowledge).
- Forced end at sowing + 240 days (`default_max_duration_days`, as in the WOFOST runs).
- A crop that is killed or forced to end after DVS ≥ 1 is **harvested with what grain it has** (§7). This
  is how "late cultivar in a short season" turns into a yield loss [ask: keep these rows, or drop
  them like the WOFOST tables drop `reached_maturity == False`].

## 4. Canopy: LAI and fPAR

WOFOST computes LAI from leaf biomass × SLA, with an exponential juvenile phase, ageing by `SPAN`,
and water-stress and self-shading death `[crop/leaf_dynamics.py:WOFOST_Leaf_Dynamics_N.calc_rates]`.
One level up, LAI follows a **potential curve in DVS**, reduced by water stress (as in SAFY: Duchemin
et al. 2008, *Environ. Model. Softw.* 23:876; and AquaCrop's canopy cover: Steduto et al. 2009,
*Agron. J.* 101:426).

```
Lp(DVS) = LAImax · (σ(s(DVS − m)) − σ(−s m)) / (1 − σ(−s m))                  DVS ≤ DVS_sen
Lp(DVS) = LAImax · [1 − (1 − f_green) · ((DVS − DVS_sen)/(2 − DVS_sen))^q]    DVS > DVS_sen
growth:     ΔL⁺ = Ks_exp · max(0, Lp(t) − Lp(t−1))
ageing:     ΔL⁻ = LAI · max(0, Lp(t−1) − Lp(t)) / Lp(t−1)
drought:    ΔL_d = LAI · PERDL · (1 − Ks)                      (WOFOST DSLV1 = WLV·(1−RFTRA)·PERDL)
LAI(t)    = LAI(t−1) + ΔL⁺ − max(ΔL⁻, ΔL_d)                    (WOFOST takes the max of death terms)
Ks_exp    = Ks^a                                               (expansion more sensitive than transpiration)
fPAR      = 1 − exp(−k · LAI)
```

| param | WOFOST 201 / data | range | source |
|---|---|---|---|
| `LAImax` | 4.0–6.7 (our runs, 1–99 %) | U(3.0, 7.0) | data; field maize 3–6, dense irrigated up to ~7 **[?]** |
| `m` (DVS at half LAImax) | — | U(0.45, 0.65) | maize LAI peaks near silking |
| `s` (steepness) | — | U(8, 14) | gives ≥ 95 % of LAImax by DVS 0.85–1.0 |
| `DVS_sen` | `RFSETB`, `SPAN` 33 d | U(1.1, 1.5) | |
| `f_green` (LAI left at maturity) | — | U(0.1, 0.5) | stay-green spread **[?]** |
| `q` | — | U(1, 2.5) | |
| `PERDL` | 0.03 | U(0.01, 0.05) | maize.yaml |
| `a` | — | U(1, 2) | Sadras & Milroy 1996, *Field Crops Res.* 47:253 (expansion stops at higher soil water than transpiration) |
| `k` | `KDIFTB` 0.6 | U(0.45, 0.75) | maize.yaml; maize measurements 0.4–0.7 **[?]** |
| LAI at emergence | TDWI·FL·SLA ≈ 0.08 | fixed 0.05 | |

The **`fpar` feature** keeps the pipeline's definition (`pcse_runner.merge_weather_and_derive_features`):
`100 · (1 − exp(−k·LAI))`, 0 outside the crop's life. The feature uses the same `k` as the interception.

## 5. Soil water

### 5.1 Layers and soil properties

Five layers, **0–10, 10–30, 30–60, 60–100, 100–200 cm**. `ssm` (water in 0–10 cm) and `rsm` (0–100 cm) are
then exact sums of layers, in kg/m² = mm, total water as in `process_wofost_dataset.soil_moisture_columns`.
Per layer, θ_sat (pF −1), θ_FC (pF 2.0) and θ_WP (pF 4.2) are thickness-weighted from the location's PCSE
soil file `soilgrids_gee_omfix/soil_{lon}_{lat}.yaml` (SoilGrids + Wösten PTF, the same soils WOFOST used).

| param | WOFOST | range (location) | note |
|---|---|---|---|
| `m_awc`: θ_FC' = θ_WP + m_awc·(θ_FC − θ_WP), < θ_sat − 0.02 | 1 | log-U(0.7, 1.4) | PTF uncertainty in AWC ~ ±20–30 % **[?]** |
| `Zr_max` (max rooting depth) | min(RDMCR 100, RDMSOL 200) = 100 cm | U(60, 150) cm, ≤ 200 | we have no soil-depth layer [ask] |
| `RRI` (root growth) | 2.2 cm/d | U(1.5, 3.0) | maize.yaml; roots start at `RDI` = 10 cm and stop at DVS 1 (`FRTB` = 0 there; `[crop/root_dynamics.py]`) |
| initial soil water | WAV 50 = full at SOS − 60 | **bucket spin-up on bare soil from 1 October of the year before sowing** (layers at 50 % of AWC on 1 Oct; sowing year 2005: from 1 Jan 2005, starting from the location's mean 1-Jan state of 2006–2020, as the weather starts in 2005) | decision; sensitivity to the 1-Oct fill in the smoke check |

The static features **`awc` and `bulk_density` stay the observed SoilGrids top-layer values** (as in the
pipeline). The model sees them, while `m_awc` and `Zr_max` stay hidden.

### 5.2 Fluxes (daily, in this order)

1. **Infiltration** = (1 − NOTINF)·RAIN + η·IRR. NOTINF ~ U(0, 0.15) (`[soil/classic_waterbalance.py]`
   NOTINF; the MLWB's surface conductivity of 70 cm/d means almost no runoff in our WOFOST runs).
2. **Redistribution** (tipping bucket): layer by layer from the top, the water above θ_sat passes on at
   once, and a fraction τ of the water above θ_FC drains to the next layer. Drainage out of the bottom
   layer is lost. τ ~ U(0.3, 1.0) (AquaCrop drainage coefficient; Raes et al. 2009, *Agron. J.* 101:438).
   No groundwater and no capillary rise, as in our WOFOST runs **[?]** (Po plain, river valleys).
3. **Soil evaporation**, from the top layer: `Emax = ES0·exp(−KGLOB·LAI)`, `KGLOB = 0.75·k`. Two-stage
   by days since rain: `E = min(Emax, Emax·(√(D+1) − √D) + Inf_yesterday)`, with D reset when
   infiltration ≥ 1 cm (`[soil/multilayer_waterbalance.py]`, `[crop/evapotranspiration.py:EvapotranspirationCO2Layered]`).
   The top layer can dry down to θ_WP/3 (air-dry) **[?]**.
4. **Transpiration** (WOFOST's layered formula, kept exactly):
   ```
   Trmax   = CFET·ET0·(1 − exp(−KGLOB·LAI))·CO2TRA(CO2)
   p       = SWEAF(CFET·ET0, DEPNR)          (Doorenbos & Kassam 1979, in evapotranspiration.SWEAF)
   θ_cr,l  = (1 − p)(θ_FC,l − θ_WP,l) + θ_WP,l
   RFWS_l  = clip((θ_l − θ_WP,l)/(θ_cr,l − θ_WP,l), 0, 1)
   Tr      = Σ_l Trmax · RFWS_l · rootfrac_l            (rootfrac = layer's share of the rooted depth)
   Ks      = Tr / Trmax                                  (WOFOST RFTRA)
   ```
   | param | WOFOST | range |
   |---|---|---|
   | `CFET` | 1.0 | U(0.9, 1.15) |
   | `DEPNR` | 4.5 | U(3.5, 5.0) |
   | CO2 | 360 ppm, `CO2TRATB` = 1 there | fixed 360 (yearly CO2: §8) |
   No oxygen stress (`IOX = 0`).

### 5.3 Bare soil

Before emergence and after the crop ends, LAI = 0: only evaporation and drainage, as WOFOST does on bare
soil over the same window.

### 5.4 Soil-moisture features of irrigated locations [ask]

Default: `ssm`/`rsm` come from a **rain-fed twin bucket** (the same soil and crop, without irrigation).
This is what exp_3 does (irrigated rows take the rain-fed run's soil moisture) and what GLDAS (CY-Bench's
soil moisture) does: it doesn't model irrigation. Alternative: the irrigated bucket's own moisture.
`fpar` always comes from the actual (irrigated) canopy.

### 5.5 Irrigation policy (irrigated locations)

```
irrigated(i) ~ Bernoulli(clip(share_i · u_region, 0, 1))   share_i = MIRCA-OS 2015 maize (experiments/irrigation_map/location_irrigation.csv)
each day from sowing until DVS_stop:
   if depletion of the rooted zone ≥ MAD·TAW and season total < W_cap and ≥ 3 days since last:
       IRR = φ · (refill to field capacity),   capped by W_cap − season total
```

| param | range | source |
|---|---|---|
| `u_region` | U(0.5, 1.5) per table | spread around the map **[?]** |
| `MAD` (management-allowed depletion) | U(0.3, 0.7) | FAO-56 (Allen et al. 1998) p = 0.55 for maize; > 0.55 = deficit irrigation |
| `φ` (fraction of the deficit refilled) | U(0.6, 1.0) | |
| `W_cap` (seasonal water) | U(150, 800) mm | deficit to full; Fereres & Soriano 2007, *J. Exp. Bot.* 58:147. Spanish maize gets ~500–700 mm **[?]** |
| `η` (application efficiency) | U(0.7, 0.95) | WOFOST `_on_IRRIGATE(amount, efficiency)` |
| `DVS_stop` | U(1.6, 1.9) | |

This puts a continuum of deficit irrigation between rain-fed and WOFOST's PP (MAD → 0, W_cap → ∞).

---

## 6. Biomass

```
dB = RUE · g_mgmt · fT(TEMP) · fTmin(TMIN_7d) · fPAR · 0.5·IRRAD/1e6 · Ks · 10     [kg DM/ha/d; IRRAD J/m²/d]
```

- RUE is net (it includes respiration) and **above-ground**. The `· Ks` is WOFOST's
  `GASS = PGASS · RFTRA` `[crop/wofost81.py:Wofost81.calc_rates]`. PAR = 0.5 × global radiation.
- `fT` is piecewise linear in the daily mean: 0 below `T0`, 1 between `T1` and `T2`, 0 at `T3`.
  WOFOST's `TMPFTB` (0.05 at 9, 0.8 at 16, 1 at 20–30, 0.95 at 36, 0.56 at 42 °C) is applied in the code
  to `drv.TEMP`, the daily mean (its doc says daytime temperature) `[crop/assimilation.py:WOFOST81_Assimilation]`.
- `fTmin` = WOFOST's `TMNFTB` on the 7-day running mean of TMIN: 0 at ≤ 5 °C, 1 at ≥ 8 °C (kept exactly).
- CO2 has no effect on C4 assimilation here (`CO2AMAXTB` = `CO2EFFTB` = 1 at ≥ 360 ppm in the C4-fixed file).
- At emergence: B = 30 kg/ha (TDWI 50 × above-ground share 0.6).

| param | WOFOST | range | source |
|---|---|---|---|
| `RUE` | emergent (gross assimilation − respiration); to be measured from WOFOST runs in step 3 | U(2.8, 4.3) g DM/MJ intercepted PAR | Sinclair & Muchow 1999, *Adv. Agron.* 65:215; Lindquist et al. 2005, *Agron. J.* 97:72 (3.74 above-ground, optimal) |
| `g_mgmt` (nutrient and management yield gap) | 1 (no N) | U(0.6, 1.0), regional mean + location spread | EU maize yield gaps of 20–40 %: Schils et al. 2018, *Eur. J. Agron.* 101:109 **[?]** |
| `T0, T1, T2, T3` | TMPFTB ≈ 8, 19, 30, 47 | U(6,10), U(16,20), U(28,32), U(42,48) | maize.yaml |

## 7. Flowering stresses, harvest index and yield

WOFOST has **no** flowering-specific heat or drought response and no harvest index. Its grain is what
partitioning sends to storage organs (`FOTB`: from DVS 0.95 on, all growth after 1.2), and heat acts
only through `TMPFTB`. These nodes therefore come from the literature, and they're the most uncertain
part of the spec.

### 7.1 Flowering window

Days with DVS in [1 − w1, 1 + w2]. Kernel number is set by crop growth in a ~30-day period around
silking (Andrade et al. 1999, *Crop Sci.* 39:453). For `Grain_maize_201`, 15 days ≈ 0.19 DVS before
anthesis and ≈ 0.16 after.

| param | range |
|---|---|
| `w1` | U(0.10, 0.25) |
| `w2` | U(0.10, 0.25) |

### 7.2 Heat at flowering

The form is from Teixeira et al. 2013 (*Agric. For. Meteorol.* 170:206):

```
Tc_d    = TMAX_d − δ · Ks_d                             (a transpiring canopy is cooler; Siebert et al. 2014, ERL 9:044012) [?]
HSI_d   = clip((Tc_d − Tcrit)/(Tlim − Tcrit), 0, 1)
f_heat  = 1 − α_h · mean_window(HSI_d)
```

| param | range | source |
|---|---|---|
| `Tcrit` | U(32, 37) °C | Teixeira 2013 uses 35 for maize |
| `Tlim` | U(42, 47) °C | Teixeira 2013 uses 45 |
| `α_h` | U(0.5, 1.0) | **[?]** |
| `δ` (canopy cooling) | U(0, 4) °C | **[?]** |

### 7.3 Drought at flowering

```
R_fl   = Σ_window Tr / Σ_window Trmax
f_dro  = clip(1 − κ · (1 − R_fl), 0, 1)
```

`κ` ~ U(0.3, 1.5). FAO-33 (Doorenbos & Kassam 1979) gives maize a yield response factor ky = 1.5 at
flowering, against 0.4 vegetative and 0.5 at grain filling. Part of that 1.5 already acts through
biomass (dB ∝ Ks), so κ is the **extra** effect on grain set. How to split it between biomass and
grain set **[?]** is an open question.

Grain set: `G = f_heat · f_dro`. The multiplicative form leaves out the extra damage when heat and
drought come together **[?]**.

### 7.4 Harvest index and yield

```
HI(DVS)  = HI_pot · clip((DVS − DVS_lag)/(2 − DVS_lag), 0, 1)       dynamic HI over grain fill
sink     = G · HI(DVS_end) · B_end
source   = (B_end − B_lag) + r_remob · B_lag                        B_lag = biomass at DVS_lag
yield    = min(sink, source)                                        kg DM/ha (as WOFOST TWSO)
```

| param | WOFOST | range | source |
|---|---|---|---|
| `HI_pot` | emergent (TWSO/TAGP), to be measured in step 3 | U(0.42, 0.55) | Hay 1995, *Ann. Appl. Biol.* 126:197 (modern maize ~0.5) |
| `DVS_lag` (lag phase after silking) | `FOTB` starts at 0.95 | U(1.0, 1.15) | |
| `r_remob` | reallocation off for maize (`REALLOC_DVS` = 3; stem fraction 0.2 if it were on) | U(0.05, 0.25) | maize.yaml **[?]** |

DVS_end < 2 (frost, forced end) gives a partly filled grain. This is how a late cultivar loses in a
short season. The yield is in dry matter, like WOFOST's `TWSO`. CY-Bench yields are in t/ha at the
reporting moisture **[?]**; the per-table standardisation of y makes the unit irrelevant for training.

## 8. Optional per-year drift (off by default)

| drift | form | range | note |
|---|---|---|---|
| yield trend | `RUE`, `HI_pot` × (1 + g·(year − 2005)) | g ~ U(0, 0.015)/yr per table | EU maize trend ~0.5–1.5 %/yr **[?]**. **Caveat:** the model has no year feature, so a trend is unexplainable variance in the context. I'd only use it to test robustness. |
| cultivar replacement | each year, with prob λ, a location's `TSUM_tot` × U(0.97, 1.08) and `HI_pot` + U(0, 0.01) (persistent) | λ ~ U(0, 0.15) | slow shift to later hybrids (Parent et al. 2018) |
| CO2 | yearly Mauna Loa mean (380 ppm in 2005 → 414 in 2020) → `CO2TRATB` on Trmax | on/off | ~3 % less transpiration by 2020; C4 assimilation unchanged |

## 9. Sowing

As in the WOFOST runs: the location's WorldCereal SOS plus a per-season jitter of ±10 days (3 jitters).
On top of that, a **location-level shift** `d_sow` ~ U{−25, …, +10} days. The WorldCereal calendar has only
3 maize calendars over the whole grid (SOS doy 102–115), while Spanish sowing is often late March to
mid-April **[?]**. The feature window (SOS − 60 → EOS) and the static `sos_*`/`eos_*` features keep using
the calendar, as in the pipeline and CY-Bench.

## 10. Output and integration (for step 2)

- **Output = a processed table with the same schema as `process_wofost_dataset --align calendar`**:
  daily `<var>_dNNN` columns over [SOS − 60, EOS] (tmin, tmax, tavg, prec, rad, et0, cwb from the
  (perturbed) weather; fpar, ssm, rsm from the SCM), the same statics and metadata, `yield_kg_per_ha`
  / `yield_t_per_ha`, plus the hidden parameters as metadata columns. `CropTables` and
  `cybench_features` then build the 153 CY-Bench features **unchanged**, so the format is identical by
  construction. A test checks the column names and order against the WOFOST table.
- Regions: `country` = `<country>#<replicate>`. Each replicate has its own table-level draws (perturbation,
  regional means), so one training table never mixes perturbations. [ask: offline table, recommended,
  vs an online `sources.py` stream]
- Code: `src/data_pipeline/scm/prior_scm.py` (numpy, vectorised over seasons, seeded per
  (seed, location, component) like the worlds runner), SLURM CPU job, outputs to `/projects/prjs1788/tnp-crop/scm_*`.
- Rough cost: 12k locations × 16 years × 3 jitters × ~300 days ≈ 1.7·10⁸ season-days at ~100 flops
  each → about a minute of numpy per replicate. The weather load (packed once) and the parquet write
  dominate.

## 11. Open questions for an agronomist

1. Cultivar adaptation: is ρ ∈ [0.55, 1.05] of the calendar's SOS→EOS thermal time a fair range for
   European hybrid choice? Is FAO 100–800 ≈ 1000–2300 °C·d (base 6, emergence → maturity) right?
2. Heat at flowering: Tcrit 32–37 °C on air TMAX, a Teixeira-type linear damage, and canopy cooling
   of 0–3 °C for well-watered crops.
3. Drought at flowering: the size of the extra grain-set penalty κ on top of the biomass effect.
4. Harvest index 0.42–0.55 (dry matter) for European grain maize; remobilisation 5–25 %.
5. Irrigation practice in ES/EL/IT: seasonal amounts (150–700 mm), trigger depletion and stop stage.
6. Rooting depth 60–150 cm without soil-depth data; no groundwater (the Po plain?).
7. Killing frost −3 to −1 °C ends the season; is harvesting the partly filled grain realistic?
7b. Earliest grain hybrid ~850 °C·d base 6 (emergence → maturity): the floor of the cultivar range (it sets Denmark's
    cultivars and much of the Baltic/north German ones).
8. Initial soil water 60–100 % of AWC 60 days before sowing.
9. Yield gap factor 0.6–1.0 as a reduction of RUE (nutrients, pests, management).
10. Sowing shift −15 to +10 days around WorldCereal SOS.

## 12. Decisions I need from you before step 2

1. **Integration:** an offline processed table (recommended: exact format reuse, reproducible), or an
   online batch source?
2. **Irrigated rows' ssm/rsm:** the rain-fed twin (recommended, = exp_3 / GLDAS), or the irrigated bucket?
3. **Frost-killed or forced-end seasons after flowering:** keep them with their partial yield
   (recommended), or drop them like the WOFOST tables do?
4. **Cultivar:** adapted to the location's season (ρ, recommended), or an absolute TSUM range?
5. **Rooting depth:** U(60, 150) cm (recommended), or download a soil-depth layer (SoilGrids depth to
   bedrock / ESDB) via GEE?
6. **Drift:** off by default (trend not identifiable without a year feature)?
7. **Coverage test reference (step 3):** the rain-fed `Grain_maize_201` run (`wofost_eu_grid_dense_omfix`)
   and the irrigation + TSUM run (`wofost_eu_grid_dense_irrmap_tsum`). Planned test: for ~500 locations ×
   16 years, an SCM ensemble of 256 parameter draws on the same weather and sowing dates, with
   irrigation matched (PP ↔ W_cap = ∞, MAD → 0). Report the share of WOFOST yields inside the
   SCM's 90 % / 98 % bands (by country, irrigation and year), the same for season length, LAImax,
   and mean rsm/ssm, and per location the best SCM draw's RMSE to WOFOST's 16-year series against
   WOFOST's own interannual SD (can the SCM reproduce the year-to-year pattern, and not just the
   level?). Optional: the same coverage against real CY-Bench yields per region.

## 13. Decisions (2026-12-18) and implementation notes

Decisions: (1) offline table; (2) rain-fed twin for ssm/rsm; (3) keep partial-yield seasons, report their share
per country; (4) adapted cultivar (ρ); (5) `Zr_max` U(60, 150), no download; (6) drift off; (7) coverage test as
planned, plus per-country SCM vs CY-Bench yield CV and interannual SD. Range changes: `W_cap` U(150, 800),
`δ` U(0, 4), `κ` U(0.3, 1.5), `d_sow` U(−25, +10), spin-up from 1 October instead of `f0`; the weather
perturbation is implemented behind `--perturb-weather`, off for the first run.

Implementation choices (each one flagged in the code):
- **Rain-fed twin** = the same world simulated again without irrigation (crop included), like exp_3's rain-fed
  WOFOST twin; the irrigated run gives yield and fpar, the twin gives ssm/rsm.
- **Kept seasons**: `harvested` = the crop ended at DVS ≥ 1 (maturity, killing frost, or sowing + 240 days).
  `CropTables` keeps `harvested` rows when the column exists (WOFOST tables don't have it, so they are unchanged);
  a season that ends before flowering has yield 0 and is dropped. `reached_maturity` keeps its WOFOST meaning.
- **1-October fill** (spin-up start): 50 % of AWC in every layer (`--spinup-fill`); the smoke check runs 0 and 1.
- **Table size**: by default 1 replicate × 3 jitters (the WOFOST table's 579k-row shape, so they are directly
  comparable). `--replicates R --jitters J` gives R pseudo-regions per country (`<country>#r`, each with its own
  regional draws and `location_index = r · 100000 + site`).
- **Irrigation** counts gross water against `W_cap`; net = η · gross enters the top layer. Seasonal clock: from
  sowing to `DVS_stop`, at most every 3 days.
- **Weather perturbation**: E0/ES0/ET0 = cached + (PCSE formula with perturbed − original inputs), via a numpy port
  of `pcse.util.penman` / `penman_monteith` (tested against PCSE), so dT = 0 reproduces the cache exactly.

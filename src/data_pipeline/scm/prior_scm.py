"""Agronomic SCM prior: a vectorised, seeded family of simplified maize models one level above WOFOST 8.1.

Spec, with the source of every node and range: `experiments/agro_prior/SPEC.md`. This module writes a table with
the same schema as `process_wofost_dataset --align calendar` (daily `<var>_dNNN` columns over [SOS - 60, EOS],
statics, metadata, yield), so `CropTables` / `cybench_features` build the CY-Bench features unchanged.

Sampling levels (SPEC.md §1):
- table = pseudo-region (`<country>#<replicate>` when there is more than one replicate): `REGION_PARAMS`, and the
  weather perturbation (off unless `perturb_weather`);
- location ("world", constant over its years): `LOCATION_PARAMS`, irrigation on/off, the cultivar's TSUM;
- season: sowing jitter.
Every draw comes from its own stream, seeded by (seed, replicate, location or region, component), so a location's
world doesn't depend on which other locations are run.

A day of one season (all seasons in lockstep, vectorised):
  sowing -> emergence (TSUMEM) -> DVS 0..1 (TSUM1) -> 1..2 (TSUM2); end at maturity, killing frost after flowering,
  or sowing + 240 days. Water: 5-layer tipping bucket, Ritchie soil evaporation, WOFOST's layered transpiration
  stress (SWEAF/DEPNR), irrigation policy. Crop: potential LAI(DVS) reduced by water stress, biomass from RUE,
  flowering heat/drought grain set, dynamic harvest index with a source cap. Soil water is spun up on bare soil
  from 1 October of the year before sowing (sowing year 2005: from 1 January 2005, starting from the location's
  mean 1 January state over the later years; the weather starts in 2005).

    uv run python -m src.data_pipeline.scm.prior_scm --inputs-dir /projects/prjs1788/tnp-crop/scm_inputs \
        --out-dir /projects/prjs1788/tnp-crop/scm_agro_v1 [--replicates 3 --jitters 1] [--max-locations 200]
"""

import argparse
import datetime
import json
import os
import time
import zlib
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.data_pipeline.scm import et
from src.data_pipeline.scm.inputs import LAYER_BOUNDS, WEATHER_VARIABLES

V = {name: i for i, name in enumerate(WEATHER_VARIABLES)}
PRE_SEASON_DAYS = 60  # CY-Bench's sos-60
MAX_DURATION_DAYS = 240  # default_max_duration_days()["maize"]
TBASEM, TEFFMX = 4.0, 30.0  # maize.yaml emergence
TDWI_ABOVE = 30.0  # kg/ha at emergence: TDWI 50 x above-ground share (1 - FRTB(0) = 0.6)
LAI_EMERGENCE = 0.05
RDI = 10.0  # cm, maize.yaml initial rooting depth
SOIL_DEPTH = 200.0  # cm, as RDMSOL in the WOFOST soil files
MIN_IRRIGATION_INTERVAL = 3  # days
AIR_DRY_FRACTION = 1.0 / 3.0  # top layer can dry to theta_wp / 3 [?]
TSUM_FLOOR_BASE6 = 850.0  # earliest grain hybrid, °C·d emergence -> maturity in base 6 (WOFOST DTSMTB: Tb 6, Topt 30) [?]
TSUM_CEILING = 2300.0  # in the location's own Tb
BASE6 = (6.0, 30.0)
CROP = "maize"

# (name, kind, low, high): kind u = uniform, logu = log-uniform, int = integer uniform (both ends included)
REGION_PARAMS = [
    ("rho_region", "u", 0.55, 0.90),  # cultivar adaptation: TSUM_tot / thermal time emergence -> EOS (§3.2)
    ("u_irr", "u", 0.5, 1.5),  # irrigated-share multiplier (§5.5)
    ("g_mgmt_region", "u", 0.6, 1.0),  # yield-gap factor on RUE, regional mean (§6)
]
LOCATION_PARAMS = [
    ("rho_loc", "u", 0.92, 1.08),
    ("f1", "u", 0.42, 0.53),
    ("tsumem", "u", 70.0, 150.0),
    ("tb", "u", 6.0, 10.0),
    ("topt", "u", 28.0, 34.0),
    ("t_kill", "u", -3.0, -1.0),
    ("laimax", "u", 3.0, 7.0),
    ("lai_mid", "u", 0.45, 0.65),
    ("lai_steep", "u", 8.0, 14.0),
    ("dvs_sen", "u", 1.1, 1.5),
    ("f_green", "u", 0.1, 0.5),
    ("sen_q", "u", 1.0, 2.5),
    ("perdl", "u", 0.01, 0.05),
    ("a_exp", "u", 1.0, 2.0),
    ("k_ext", "u", 0.45, 0.75),
    ("m_awc", "logu", 0.7, 1.4),
    ("zr_max", "u", 60.0, 150.0),
    ("rri", "u", 1.5, 3.0),
    ("notinf", "u", 0.0, 0.15),
    ("tau", "u", 0.3, 1.0),
    ("cfet", "u", 0.9, 1.15),
    ("depnr", "u", 3.5, 5.0),
    ("mad", "u", 0.3, 0.7),
    ("phi", "u", 0.6, 1.0),
    ("w_cap", "u", 150.0, 800.0),  # mm, gross
    ("eta", "u", 0.7, 0.95),
    ("dvs_stop", "u", 1.6, 1.9),
    ("rue", "u", 2.8, 4.3),  # g DM / MJ intercepted PAR
    ("g_mgmt_spread", "u", 0.92, 1.08),
    ("t0", "u", 6.0, 10.0),
    ("t1", "u", 16.0, 20.0),
    ("t2", "u", 28.0, 32.0),
    ("t3", "u", 42.0, 48.0),
    ("w1", "u", 0.10, 0.25),
    ("w2", "u", 0.10, 0.25),
    ("tcrit", "u", 32.0, 37.0),
    ("tlim", "u", 42.0, 47.0),
    ("alpha_h", "u", 0.5, 1.0),
    ("delta_cool", "u", 0.0, 4.0),
    ("kappa", "u", 0.3, 1.5),
    ("hi_pot", "u", 0.42, 0.55),
    ("dvs_lag", "u", 1.0, 1.15),
    ("r_remob", "u", 0.05, 0.25),
    ("d_sow", "int", -25, 10),
    ("irr_draw", "u", 0.0, 1.0),  # Bernoulli draw for irrigated = irr_draw < share * u_irr
]
WEATHER_PERTURBATION = {"p_zero": 0.5, "dT": (-1.5, 3.0), "sP": (0.6, 1.4)}  # §2.2, per table, only with the flag
TIMESERIES = ["tmin", "tmax", "tavg", "prec", "rad", "et0", "cwb", "fpar", "ssm", "rsm"]  # process_wofost_dataset order
END_REASONS = np.array(["running", "maturity", "frost", "max_duration", "weather_end"])


def _draw(rng: np.random.Generator, specs: list) -> dict:
    out = {}
    for name, kind, lo, hi in specs:
        if kind == "u":
            out[name] = float(rng.uniform(lo, hi))
        elif kind == "logu":
            out[name] = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
        elif kind == "int":
            out[name] = int(rng.integers(lo, hi + 1))
        else:
            raise ValueError(kind)
    return out


def median_params(n: int, **overrides) -> dict:
    """Parameter arrays [n] of the "median world": every range's midpoint (geometric for log-uniform), g_mgmt from
    the region and location midpoints, TSUM1/TSUM2 from `tsum_tot` (default 1500 °C·d); `overrides` replace values.
    For response curves and behavioural tests."""
    p = {}
    for name, kind, lo, hi in REGION_PARAMS + LOCATION_PARAMS:
        p[name] = float(np.sqrt(lo * hi)) if kind == "logu" else (round((lo + hi) / 2) if kind == "int" else (lo + hi) / 2)
    p["g_mgmt"] = p["g_mgmt_region"] * p["g_mgmt_spread"]
    p["tsum_tot"] = 1500.0
    p.update(overrides)
    p.setdefault("tsum1", p["f1"] * p["tsum_tot"])
    p.setdefault("tsum2", (1 - p["f1"]) * p["tsum_tot"])
    return {k: np.broadcast_to(np.asarray(v, float), (n,)).copy() for k, v in p.items()}


def region_key(country: str) -> int:
    return zlib.crc32(country.encode())


def sample_regions(countries, seed: int, replicate: int, perturb_weather: bool, rho_range=None) -> pd.DataFrame:
    specs = [(n, k, *(rho_range if n == "rho_region" and rho_range else (lo, hi))) for n, k, lo, hi in REGION_PARAMS]
    rows = []
    for country in sorted(set(countries)):
        rng = np.random.default_rng([seed, replicate, region_key(country), 1])
        row = {"base_country": country, **_draw(rng, specs), "dT": 0.0, "sP": 1.0}
        prng = np.random.default_rng([seed, replicate, region_key(country), 3])
        p = WEATHER_PERTURBATION
        d_t = 0.0 if prng.random() < p["p_zero"] else float(prng.uniform(*p["dT"]))
        s_p = 1.0 if prng.random() < p["p_zero"] else float(np.exp(prng.uniform(np.log(p["sP"][0]), np.log(p["sP"][1]))))
        if perturb_weather:
            row["dT"], row["sP"] = d_t, s_p
        rows.append(row)
    return pd.DataFrame(rows).set_index("base_country")


def sample_worlds(locations: pd.DataFrame, irrigated_share: np.ndarray, seed: int, replicate: int,
                  perturb_weather: bool = False, rho_range=None) -> pd.DataFrame:
    """One hidden world per location (index = location_index): every location parameter, the region's parameters,
    `irrigated`, `g_mgmt`. The cultivar's TSUM needs the weather and is set in `cultivar_tsum`."""
    regions = sample_regions(locations["country"], seed, replicate, perturb_weather, rho_range)
    rows = []
    for loc, country in zip(locations.index, locations["country"]):
        rng = np.random.default_rng([seed, replicate, int(loc), 0])
        rows.append(_draw(rng, LOCATION_PARAMS))
    worlds = pd.DataFrame(rows, index=locations.index)
    worlds.index.name = "location_index"
    reg = regions.loc[locations["country"].to_numpy()].set_index(locations.index)
    worlds = pd.concat([worlds, reg], axis=1)
    share = np.nan_to_num(np.asarray(irrigated_share, float), nan=0.0)
    worlds["irrigated_share"] = share
    worlds["irrigated"] = worlds["irr_draw"].to_numpy() < np.clip(share * worlds["u_irr"].to_numpy(), 0.0, 1.0)
    worlds["g_mgmt"] = np.clip(worlds["g_mgmt_region"] * worlds["g_mgmt_spread"], 0.55, 1.0)
    worlds["replicate"] = replicate
    return worlds


def perturb_weather(wx: np.ndarray, d_t: np.ndarray, s_p: np.ndarray, lat: np.ndarray, elev: np.ndarray,
                    first_day: datetime.date) -> np.ndarray:
    """Table-level perturbation (§2.2) of a [location, day, variable] chunk: temperatures + dT, RAIN x sP, VAP at
    constant relative humidity, E0/ES0/ET0 = cached + (PCSE formula perturbed - PCSE formula original)."""
    wx = wx.copy()
    if not (np.any(d_t != 0) or np.any(s_p != 1)):
        return wx
    doy = pd.date_range(first_day, periods=wx.shape[1], freq="D").dayofyear.to_numpy()[None, :]
    lat_, elev_ = lat[:, None], elev[:, None]
    tmin, tmax, irrad, vap, wind = (wx[:, :, V[n]].astype(np.float64) for n in ("TMIN", "TMAX", "IRRAD", "VAP", "WIND"))
    dt = d_t[:, None]
    tmean = (tmin + tmax) / 2
    vap2 = vap * et.sat_vap_kpa(tmean + dt) / et.sat_vap_kpa(tmean)
    before = et.penman(doy, lat_, elev_, tmin, tmax, irrad, vap, wind)
    after = et.penman(doy, lat_, elev_, tmin + dt, tmax + dt, irrad, vap2, wind)
    pm0 = et.penman_monteith(doy, lat_, elev_, tmin, tmax, irrad, vap, wind)
    pm1 = et.penman_monteith(doy, lat_, elev_, tmin + dt, tmax + dt, irrad, vap2, wind)
    for name in ("TMIN", "TMAX", "TEMP"):
        wx[:, :, V[name]] += dt
    wx[:, :, V["RAIN"]] *= s_p[:, None]
    wx[:, :, V["VAP"]] = vap2
    for name, b, a in (("E0", before[0], after[0]), ("ES0", before[1], after[1])):
        wx[:, :, V[name]] = np.maximum(0.0, wx[:, :, V[name]] + (a - b) / 10.0)
    wx[:, :, V["ET0"]] = np.maximum(0.0, wx[:, :, V["ET0"]] + (pm1 - pm0) / 10.0)
    return wx


def dev_rate(temp, tb, topt):
    """Daily thermal time (°C·d): WOFOST's DTSMTB shape, 0 below tb, linear to topt - tb, flat above."""
    return np.clip(temp - tb, 0.0, topt - tb)


def expected_emergence_doy(temp: np.ndarray, first_day: datetime.date, years, sowing_doy, tsumem) -> np.ndarray:
    """Day of year of emergence in an average year: from `sowing_doy` (SOS + the location's sowing shift), the
    emergence thermal time (WOFOST: TEMP - TBASEM, capped at TEFFMX - TBASEM) of the location's climatological daily
    mean temperature (mean over `years` per day of year) summed until it reaches TSUMEM."""
    clim = np.zeros((temp.shape[0], 366))
    for year in years:
        y0 = (datetime.date(year, 1, 1) - first_day).days
        clim += temp[:, y0:y0 + 366] if y0 + 366 <= temp.shape[1] else np.pad(temp[:, y0:], ((0, 0), (0, y0 + 366 - temp.shape[1])), mode="edge")
    clim /= len(years)
    rate = np.clip(clim - TBASEM, 0.0, TEFFMX - TBASEM)
    doy = np.arange(1, 367)[None, :]
    after = doy >= np.asarray(sowing_doy)[:, None]
    cum = np.cumsum(np.where(after, rate, 0.0), axis=1)
    reached = cum >= np.asarray(tsumem)[:, None]
    return np.where(reached.any(axis=1), reached.argmax(axis=1) + 1, 366)


def cultivar_tsum(temp: np.ndarray, first_day: datetime.date, sos_doy, eos_doy, years, tb, topt, rho, tsumem, d_sow,
                  floor_base6=TSUM_FLOOR_BASE6, ceiling=TSUM_CEILING):
    """TSUM_tot = rho * GDD_avail (§3.2), at least the base-6 floor and at most `ceiling`. GDD_avail = mean over
    `years` of the thermal time (DTSM, the location's Tb/Topt) from the expected emergence (`expected_emergence_doy`,
    sowing = SOS + d_sow) to EOS, so rho = 1 is a cultivar that just matures by EOS in an average year.
    The floor is in base-6 thermal time (Tb 6, Topt 30, WOFOST's DTSMTB) so it is the same hybrid everywhere: a
    cultivar's base-6 requirement = its share of the season (TSUM_tot / GDD_avail) x the season's base-6 thermal time.
    `temp` [location, day]. Returns (TSUM_tot, GDD_avail, emergence doy, TSUM_tot in base 6)."""
    sos_doy, eos_doy = np.asarray(sos_doy, int), np.asarray(eos_doy, int)
    emerg = expected_emergence_doy(temp, first_day, years, np.clip(sos_doy + np.asarray(d_sow, int), 1, 366), tsumem)
    idx = np.arange(len(tb))

    def season_tt(base, opt):
        tt = np.nancumsum(dev_rate(temp, base[:, None], opt[:, None]), axis=1)
        totals = []
        for year in years:
            y0 = (datetime.date(year, 1, 1) - first_day).days
            e = np.minimum(y0 + eos_doy - 1 + np.where(eos_doy < sos_doy, 365, 0), temp.shape[1] - 1)
            totals.append(np.maximum(tt[idx, e] - tt[idx, y0 + emerg - 1], 0.0))
        return np.mean(totals, axis=0)

    gdd_avail = season_tt(np.asarray(tb, float), np.asarray(topt, float))
    gdd6 = season_tt(np.full(len(idx), BASE6[0]), np.full(len(idx), BASE6[1]))
    to_own = gdd_avail / np.maximum(gdd6, 1e-9)  # own-Tb °C·d per base-6 °C·d over this season
    tsum = np.minimum(np.maximum(rho * gdd_avail, floor_base6 * to_own), ceiling)
    return tsum, gdd_avail, emerg, tsum / np.maximum(to_own, 1e-9)


def sweaf(et0_cm, depnr):
    """WOFOST `evapotranspiration.SWEAF` (Doorenbos & Kassam 1979), vectorised; ET0 in cm/day."""
    out = 1.0 / (0.76 + 1.5 * et0_cm) - (5.0 - depnr) * 0.10
    out = np.where(depnr < 3.0, out + (et0_cm - 0.6) / (depnr * (depnr + 3.0)), out)
    return np.clip(out, 0.10, 0.95)


def lai_potential(dvs, p):
    """Potential LAI(DVS) (§4): normalised logistic rise to LAImax at DVS_sen, then decline to f_green·LAImax."""
    s, m = p["lai_steep"], p["lai_mid"]
    sig0 = 1.0 / (1.0 + np.exp(s * m))
    rise = lambda d: (1.0 / (1.0 + np.exp(-s * (d - m))) - sig0) / (1.0 - sig0)  # noqa: E731
    up = p["laimax"] * np.clip(rise(np.minimum(dvs, p["dvs_sen"])) / rise(p["dvs_sen"]), 0.0, 1.0)
    frac = np.clip((dvs - p["dvs_sen"]) / (2.0 - p["dvs_sen"]), 0.0, 1.0)
    down = p["laimax"] * (1.0 - (1.0 - p["f_green"]) * frac ** p["sen_q"])
    return np.where(dvs <= p["dvs_sen"], up, down)


def temperature_factor(temp, p):
    """fT for RUE (§6): 0 below t0, 1 in [t1, t2], 0 at t3 (WOFOST TMPFTB shape on the daily mean)."""
    rise = np.clip((temp - p["t0"]) / (p["t1"] - p["t0"]), 0.0, 1.0)
    fall = np.clip((p["t3"] - temp) / (p["t3"] - p["t2"]), 0.0, 1.0)
    return np.minimum(rise, fall)


@dataclass
class SoilLayers:
    """Per-season layer amounts (mm): sat, fc, wp [N, 5], top-layer air-dry limit [N], layer bounds (cm)."""
    sat: np.ndarray
    fc: np.ndarray
    wp: np.ndarray
    air_dry: np.ndarray
    thick_cm: np.ndarray = field(default_factory=lambda: np.diff(LAYER_BOUNDS))

    @classmethod
    def from_table(cls, soil: pd.DataFrame, m_awc: np.ndarray):
        n_l = len(LAYER_BOUNDS) - 1
        sat = soil[[f"theta_sat_l{i}" for i in range(n_l)]].to_numpy(float)
        fc = soil[[f"theta_fc_l{i}" for i in range(n_l)]].to_numpy(float)
        wp = soil[[f"theta_wp_l{i}" for i in range(n_l)]].to_numpy(float)
        fc = np.clip(wp + m_awc[:, None] * (fc - wp), wp + 0.01, sat - 0.02)
        thick_mm = 10.0 * np.diff(LAYER_BOUNDS)[None, :]
        return cls(sat=sat * thick_mm, fc=fc * thick_mm, wp=wp * thick_mm, air_dry=AIR_DRY_FRACTION * wp[:, 0] * thick_mm[0, 0])


def _layer_overlap(depth_cm):
    """[N, 5] cm of each layer above `depth_cm`."""
    z0, z1 = LAYER_BOUNDS[None, :-1], LAYER_BOUNDS[None, 1:]
    return np.clip(np.minimum(depth_cm[:, None], z1) - z0, 0.0, None)


def simulate(p: dict, wx: np.ndarray, loc: np.ndarray, start: np.ndarray, sow_t: np.ndarray, n_steps: int,
             w_init: np.ndarray, soil: SoilLayers, irrigate: np.ndarray, record_from: np.ndarray = None,
             record_days: int = 0, jan1_t: np.ndarray = None, last_day: int = None) -> dict:
    """Run N seasons in lockstep for `n_steps` days. `p`: parameter arrays [N]; `wx` [location, days, variables];
    season s uses location `loc[s]`, its step t is day `start[s] + t`, and it is sown on step `sow_t[s]`.
    `w_init` [N, 5] layer water (mm) at step 0; `irrigate` [N] bool. Records fpar (%), ssm, rsm (mm) for
    `record_days` days from step `record_from[s]` (NaN outside the run), and the layer water at step `jan1_t`.
    `last_day`: the last day with weather; a crop still alive then ends there (`weather_end`), later steps repeat
    that day's weather (they only matter after the season, outside the window)."""
    n = len(start)
    idx = np.arange(n)
    W = w_init.astype(np.float64).copy()
    stage = np.zeros(n, np.int8)  # 0 before sowing, 1 sown, 2 emerged, 3 ended
    tsume = np.zeros(n)
    dvs = np.zeros(n)
    lai = np.zeros(n)
    biomass = np.zeros(n)
    rd = np.full(n, RDI)
    dslr = np.ones(n)
    rin_old = np.zeros(n)
    tmin_buf = np.full((n, 7), np.nan)
    sum_tr = np.zeros(n)
    sum_trmax = np.zeros(n)
    sum_hsi = np.zeros(n)
    n_win = np.zeros(n)
    b_lag = np.full(n, np.nan)
    irr_total = np.zeros(n)
    last_irr = np.full(n, -10**6)
    end_t = np.full(n, -1)
    end_reason = np.zeros(n, np.int8)
    emerg_t = np.full(n, -1)
    flower_t = np.full(n, -1)
    lai_max = np.zeros(n)
    sum_ks = np.zeros(n)
    n_crop_days = np.zeros(n)
    zr = np.minimum(p["zr_max"], SOIL_DEPTH)
    kglob = 0.75 * p["k_ext"]
    rec = {k: np.full((n, record_days), np.nan, np.float32) for k in ("fpar", "ssm", "rsm")}
    w_jan1 = np.full_like(W, np.nan)
    flux = {k: np.zeros(n) for k in ("rain_in", "irr_in", "evap", "transp", "drain", "notinf")}

    for t in range(n_steps):
        day = start + t if last_day is None else np.minimum(start + t, last_day)
        w = wx[loc, day]  # [N, variables]
        temp, tmin, tmax = w[:, V["TEMP"]], w[:, V["TMIN"]], w[:, V["TMAX"]]
        rain = 10.0 * w[:, V["RAIN"]]  # mm
        et0_cm, es0 = w[:, V["ET0"]], 10.0 * w[:, V["ES0"]]
        irrad = w[:, V["IRRAD"]]
        tmin_buf[:, t % 7] = tmin
        tmin7 = np.nanmean(tmin_buf, axis=1)
        if jan1_t is not None:
            hit = jan1_t == t
            w_jan1[hit] = W[hit]

        stage = np.where((stage == 0) & (t >= sow_t), 1, stage)
        growing = stage == 2
        # --- water fluxes from the start-of-day state
        ekl = np.exp(-kglob * np.where(growing, lai, 0.0))
        trmax = np.where(growing, p["cfet"] * 10.0 * et0_cm * (1.0 - ekl), 0.0)  # mm (CO2 = 360 ppm: factor 1)
        crit = sweaf(p["cfet"] * et0_cm, p["depnr"])
        theta_cr = (1.0 - crit[:, None]) * (soil.fc - soil.wp) + soil.wp
        rfws = np.clip((W - soil.wp) / np.maximum(theta_cr - soil.wp, 1e-9), 0.0, 1.0)
        rooted = _layer_overlap(rd)
        rootfrac = rooted / rd[:, None]
        tr_layer = np.minimum(trmax[:, None] * rfws * rootfrac, np.maximum(W - soil.wp, 0.0))
        tr = tr_layer.sum(axis=1)
        ks = np.where(trmax > 0, tr / np.maximum(trmax, 1e-12), 1.0)

        emax = es0 * ekl
        wet = rin_old >= 10.0
        evap = np.where(wet, emax, np.minimum(emax, emax * (np.sqrt(dslr + 1) - np.sqrt(dslr)) + rin_old))
        dslr = np.where(wet, 1.0, dslr + 1.0)
        evap = np.clip(evap, 0.0, np.maximum(W[:, 0] - soil.air_dry, 0.0))

        # irrigation (from sowing until DVS_stop): refill phi of the rooted zone's deficit, gross = net / eta
        frac_in_zone = rooted / soil.thick_cm[None, :]
        taw = (frac_in_zone * (soil.fc - soil.wp)).sum(axis=1)
        deficit = (frac_in_zone * np.maximum(soil.fc - W, 0.0)).sum(axis=1)
        due = (irrigate & (stage >= 1) & (stage < 3) & (dvs < p["dvs_stop"]) & (deficit >= p["mad"] * taw)
               & (t - last_irr >= MIN_IRRIGATION_INTERVAL) & (irr_total < p["w_cap"]))
        gross = np.where(due, np.minimum(p["phi"] * deficit / p["eta"], p["w_cap"] - irr_total), 0.0)
        irr_total += gross
        last_irr = np.where(due, t, last_irr)

        infil = (1.0 - p["notinf"]) * rain + p["eta"] * gross
        flux["rain_in"] += rain
        flux["notinf"] += p["notinf"] * rain + (1.0 - p["eta"]) * gross
        flux["irr_in"] += gross
        flux["evap"] += evap
        flux["transp"] += tr
        W -= tr_layer
        W[:, 0] += infil - evap
        for layer in range(W.shape[1]):  # tipping bucket: excess over saturation at once, tau of excess over FC
            over = np.maximum(W[:, layer] - soil.sat[:, layer], 0.0)
            W[:, layer] -= over
            move = over + p["tau"] * np.maximum(W[:, layer] - soil.fc[:, layer], 0.0)
            W[:, layer] -= move - over
            if layer + 1 < W.shape[1]:
                W[:, layer + 1] += move
            else:
                flux["drain"] += move
        rin_old = infil

        # --- crop
        emerging = stage == 1
        tsume = np.where(emerging, tsume + np.clip(temp - TBASEM, 0.0, TEFFMX - TBASEM), tsume)
        emerged_now = emerging & (tsume >= p["tsumem"])
        dtt = dev_rate(temp, p["tb"], p["topt"])
        dvs_new = np.where(growing, np.minimum(dvs + np.where(dvs < 1.0, dtt / p["tsum1"], dtt / p["tsum2"]), 2.0), dvs)
        lp_old, lp_new = lai_potential(dvs, p), lai_potential(dvs_new, p)
        grow = (ks ** p["a_exp"]) * np.maximum(lp_new - lp_old, 0.0)
        age = lai * np.maximum(lp_old - lp_new, 0.0) / np.maximum(lp_old, 1e-9)
        drought = lai * p["perdl"] * (1.0 - ks)
        fpar_today = 1.0 - np.exp(-p["k_ext"] * lai)
        ft = temperature_factor(temp, p) * np.clip((tmin7 - 5.0) / 3.0, 0.0, 1.0)  # TMNFTB: 0 at 5, 1 at 8 °C
        d_b = p["rue"] * p["g_mgmt"] * ft * fpar_today * 0.5 * irrad * 1e-6 * ks * 10.0  # kg/ha
        in_window = growing & (dvs >= 1.0 - p["w1"]) & (dvs <= 1.0 + p["w2"])
        tcan = tmax - p["delta_cool"] * ks
        hsi = np.clip((tcan - p["tcrit"]) / (p["tlim"] - p["tcrit"]), 0.0, 1.0)
        sum_tr += np.where(in_window, tr, 0.0)
        sum_trmax += np.where(in_window, trmax, 0.0)
        sum_hsi += np.where(in_window, hsi, 0.0)
        n_win += in_window
        sum_ks += np.where(growing, ks, 0.0)
        n_crop_days += growing

        biomass = np.where(growing, biomass + d_b, biomass)
        lai = np.where(growing, np.maximum(lai + grow - np.maximum(age, drought), 0.0), lai)
        rd = np.where(growing & (dvs < 1.0), np.minimum(rd + p["rri"], np.maximum(zr, rd)), rd)
        newly_lag = growing & np.isnan(b_lag) & (dvs_new >= p["dvs_lag"])
        b_lag = np.where(newly_lag, biomass, b_lag)
        flower_t = np.where(growing & (flower_t < 0) & (dvs_new >= 1.0), t, flower_t)
        dvs = dvs_new
        lai_max = np.maximum(lai_max, np.where(growing, lai, 0.0))

        stage = np.where(emerged_now, 2, stage)
        emerg_t = np.where(emerged_now, t, emerg_t)
        lai = np.where(emerged_now, LAI_EMERGENCE, lai)
        biomass = np.where(emerged_now, TDWI_ABOVE, biomass)

        alive = (stage == 1) | (stage == 2)
        matured = (stage == 2) & (dvs >= 2.0)
        frost = (stage == 2) & ~matured & (dvs >= 1.0) & (tmin <= p["t_kill"])
        forced = alive & ~matured & ~frost & (t - sow_t >= MAX_DURATION_DAYS)
        no_weather = alive & ~matured & ~frost & ~forced & (last_day is not None) & (start + t >= (last_day or 0))
        ended = matured | frost | forced | no_weather
        end_reason = np.where(matured, 1, np.where(frost, 2, np.where(forced, 3, np.where(no_weather, 4, end_reason))))
        end_reason = end_reason.astype(np.int8)
        end_t = np.where(ended, t, end_t)
        stage = np.where(ended, 3, stage)
        lai = np.where(ended, 0.0, lai)

        if record_days:
            k = t - record_from
            ok = (k >= 0) & (k < record_days)
            if ok.any():
                rows, cols = idx[ok], k[ok]
                rec["fpar"][rows, cols] = np.where(stage[ok] == 2, 100.0 * (1.0 - np.exp(-p["k_ext"][ok] * lai[ok])), 0.0)
                rec["ssm"][rows, cols] = W[ok, 0]
                rec["rsm"][rows, cols] = W[ok, :4].sum(axis=1)

    # --- yield (§7)
    harvested = (end_t >= 0) & (dvs >= 1.0)
    b_lag = np.where(np.isnan(b_lag), biomass, b_lag)
    f_heat = 1.0 - p["alpha_h"] * sum_hsi / np.maximum(n_win, 1.0)
    f_dro = np.clip(1.0 - p["kappa"] * (1.0 - np.where(sum_trmax > 0, sum_tr / np.maximum(sum_trmax, 1e-12), 1.0)), 0.0, 1.0)
    hi = p["hi_pot"] * np.clip((dvs - p["dvs_lag"]) / (2.0 - p["dvs_lag"]), 0.0, 1.0)
    sink = f_heat * f_dro * hi * biomass
    source = (biomass - b_lag) + p["r_remob"] * b_lag
    yld = np.where(harvested, np.maximum(np.minimum(sink, source), 0.0), 0.0)
    return {
        "yield": yld, "biomass": biomass, "dvs_end": dvs, "end_t": end_t, "end_reason": end_reason,
        "harvested": harvested, "reached_maturity": end_reason == 1, "emerg_t": emerg_t, "flower_t": flower_t,
        "f_heat": f_heat, "f_dro": f_dro, "hi": np.where(biomass > 0, yld / np.maximum(biomass, 1e-9), 0.0),
        "lai_max": lai_max, "irrigation_mm": irr_total, "mean_ks": sum_ks / np.maximum(n_crop_days, 1.0),
        "w_final": W, "w_jan1": w_jan1, "flux": flux, **rec,
    }


def calendar_window(sowing_year, sos_doy, eos_doy):
    """(SOS date, window start, window end) as `process_wofost_dataset.calendar_window` (EOS < SOS: next year)."""
    sos = datetime.date(sowing_year, 1, 1) + datetime.timedelta(days=int(sos_doy) - 1)
    harvest_year = sowing_year + 1 if eos_doy < sos_doy else sowing_year
    eos = datetime.date(harvest_year, 1, 1) + datetime.timedelta(days=int(eos_doy) - 1)
    return sos, sos - datetime.timedelta(days=PRE_SEASON_DAYS), eos


def build_seasons(worlds: pd.DataFrame, locations: pd.DataFrame, years, n_jitters: int, seed: int, replicate: int,
                  jitter_days: int = 10) -> pd.DataFrame:
    """Seasons of the worlds: sowing = SOS + d_sow (location) + jitter (season; `n_jitters` distinct offsets in
    ±`jitter_days`, as `generate_wofost_dataset._sample_jitter_offsets`)."""
    rows = []
    for loc in worlds.index:
        sos_doy, eos_doy = int(locations.at[loc, "sos_doy"]), int(locations.at[loc, "eos_doy"])
        for year in years:
            rng = np.random.default_rng([seed, replicate, int(loc), int(year), 2])
            offsets = np.sort(rng.choice(np.arange(-jitter_days, jitter_days + 1), size=n_jitters, replace=False))
            sos, w_start, w_end = calendar_window(year, sos_doy, eos_doy)
            for j, off in enumerate(offsets):
                sow = sos + datetime.timedelta(days=int(worlds.at[loc, "d_sow"]) + int(off))
                rows.append((loc, year, j, sos_doy, eos_doy, sos, sow, w_start, w_end))
    return pd.DataFrame(rows, columns=["location_index", "sowing_year", "jitter_index", "sos_doy", "eos_doy", "sos_date",
                                       "sowing_date", "window_start", "window_end"])


def num_window_days(locations: pd.DataFrame, years) -> int:
    """Day columns of the table: the longest calendar window (as process_wofost_dataset)."""
    cal = locations[["sos_doy", "eos_doy"]].astype(int).drop_duplicates()
    return max((calendar_window(y, s, e)[2] - calendar_window(y, s, e)[1]).days + 1
               for y in years for s, e in cal.itertuples(index=False))


def run_chunk(locations: pd.DataFrame, worlds: pd.DataFrame, soil: pd.DataFrame, wx: np.ndarray, lat: np.ndarray,
              elev: np.ndarray, first_day: datetime.date, years, n_jitters: int, seed: int, replicate: int,
              num_days: int, spinup_fill: float = 0.5, n_replicates: int = 1, last_day: int = None,
              tsum_floor_base6: float = TSUM_FLOOR_BASE6) -> tuple:
    """Simulate every season of a chunk of locations (one replicate). `wx` [chunk location, day, variable] in the
    order of `locations`. Returns (table rows DataFrame, daily arrays dict {name: [rows, num_days]})."""
    wx = perturb_weather(wx, worlds["dT"].to_numpy(), worlds["sP"].to_numpy(), lat, elev, first_day)
    tsum_tot, gdd_avail, emerg, tsum6 = cultivar_tsum(
        wx[:, :, V["TEMP"]], first_day, locations["sos_doy"], locations["eos_doy"], years, worlds["tb"].to_numpy(),
        worlds["topt"].to_numpy(), (worlds["rho_region"] * worlds["rho_loc"]).to_numpy(), worlds["tsumem"].to_numpy(),
        worlds["d_sow"].to_numpy(), tsum_floor_base6)
    worlds = worlds.assign(tsum_tot=tsum_tot, tsum_tot_base6=tsum6, gdd_avail=gdd_avail, emergence_doy_clim=emerg,
                           tsum1=worlds["f1"] * tsum_tot,
                           tsum2=(1.0 - worlds["f1"]) * tsum_tot)
    seasons = build_seasons(worlds, locations, years, n_jitters, seed, replicate)
    pos = pd.Series(np.arange(len(locations)), index=locations.index)
    seasons["pos"] = pos.loc[seasons["location_index"]].to_numpy()
    seasons["spinup_start"] = [datetime.date(y - 1, 10, 1) if datetime.date(y - 1, 10, 1) >= first_day else first_day
                               for y in seasons["sowing_year"]]
    soil_by_pos = soil.set_index("location_index").loc[locations.index]

    param_names = [c for c in worlds.columns if worlds[c].dtype.kind in "fiub"]
    out_results = {}
    daily = {}
    later = seasons["spinup_start"].apply(lambda d: d.month == 10).to_numpy()
    # pass 1: seasons spun up from 1 October; pass 2: the rest (first weather year) from 1 January, starting from
    # the location's mean 1-January state of pass 1 (or the spin-up fill if pass 1 is empty)
    jan_state = {}
    for pass_mask in (later, ~later):
        if not pass_mask.any():
            continue
        s = seasons[pass_mask]
        pidx = s["pos"].to_numpy()
        p = {k: worlds[k].to_numpy(float)[pidx] for k in param_names}
        layers = SoilLayers.from_table(soil_by_pos.iloc[pidx], p["m_awc"])
        start = np.array([(d - first_day).days for d in s["spinup_start"]])
        sow_t = np.array([(a - b).days for a, b in zip(s["sowing_date"], s["spinup_start"])])
        rec_from = np.array([(a - b).days for a, b in zip(s["window_start"], s["spinup_start"])])
        end_needed = np.maximum(np.array([(a - b).days for a, b in zip(s["window_end"], s["spinup_start"])]),
                                sow_t + MAX_DURATION_DAYS)
        last = wx.shape[1] - 1 if last_day is None else last_day
        if (start + rec_from + num_days - 1 > last).any():
            raise ValueError("feature windows run past the end of the weather")
        n_steps = int(end_needed.max()) + 1
        jan1_t = np.array([(datetime.date(y, 1, 1) - b).days for y, b in zip(s["sowing_year"], s["spinup_start"])])
        if pass_mask is later:
            w_init = layers.wp + spinup_fill * (layers.fc - layers.wp)
        else:
            fill = layers.wp + spinup_fill * (layers.fc - layers.wp)
            w_init = np.stack([jan_state.get(int(q), f) for q, f in zip(pidx, fill)])
        rainfed = simulate(p, wx, pidx, start, sow_t, n_steps, w_init, layers, np.zeros(len(s), bool), rec_from,
                           num_days, jan1_t, last)
        res = dict(rainfed)
        irr = worlds["irrigated"].to_numpy()[pidx]
        if irr.any():
            sub = np.flatnonzero(irr)
            p_i = {k: v[sub] for k, v in p.items()}
            lay_i = SoilLayers(layers.sat[sub], layers.fc[sub], layers.wp[sub], layers.air_dry[sub])
            irrigated = simulate(p_i, wx, pidx[sub], start[sub], sow_t[sub], n_steps, w_init[sub], lay_i,
                                 np.ones(len(sub), bool), rec_from[sub], num_days, last_day=last)
            for key, value in irrigated.items():
                if key in ("ssm", "rsm", "w_jan1", "flux", "w_final"):
                    continue  # soil-moisture features from the rain-fed twin (decision 2)
                arr = np.array(res[key], copy=True)
                arr[sub] = value
                res[key] = arr
        if pass_mask is later:
            jan = pd.DataFrame(rainfed["w_jan1"]).groupby(pidx).mean()
            jan_state = {int(q): row.to_numpy() for q, row in jan.iterrows()}
        out_results[pass_mask is later] = (s, res)

    frames, arrays = [], {k: [] for k in TIMESERIES}
    for s, res in out_results.values():
        frames.append(_rows(s, res, worlds, locations, replicate, n_replicates))
        n_s = len(s)
        win_len = np.array([(b - a).days + 1 for a, b in zip(s["window_start"], s["window_end"])])
        after = np.arange(num_days)[None, :] >= win_len[:, None]
        days0 = np.array([(d - first_day).days for d in s["window_start"]])[:, None] + np.arange(num_days)[None, :]
        days0 = np.minimum(days0, wx.shape[1] - 1)
        wxs = wx[s["pos"].to_numpy()[:, None], days0]  # [n_s, num_days, variables]
        weather_daily = {
            "tmin": wxs[..., V["TMIN"]], "tmax": wxs[..., V["TMAX"]], "tavg": wxs[..., V["TEMP"]],
            "prec": 10.0 * wxs[..., V["RAIN"]], "rad": wxs[..., V["IRRAD"]], "et0": 10.0 * wxs[..., V["ET0"]],
            "cwb": 10.0 * (wxs[..., V["RAIN"]] - wxs[..., V["ET0"]]),
        }
        for name in TIMESERIES:
            values = (weather_daily[name] if name in weather_daily else res[name]).astype(np.float32)
            values = np.where(after, np.nan, values)
            arrays[name].append(values.reshape(n_s, num_days))
    table = pd.concat(frames, ignore_index=True)
    arrays = {k: np.concatenate(v) for k, v in arrays.items()}
    order = np.lexsort((table["jitter_index"].to_numpy(), table["sowing_year"].to_numpy(), table["location_index"].to_numpy()))
    table = table.iloc[order].reset_index(drop=True)
    arrays = {k: v[order] for k, v in arrays.items()}
    return table, arrays


def _rows(s: pd.DataFrame, res: dict, worlds: pd.DataFrame, locations: pd.DataFrame, replicate: int,
          n_rep: int) -> pd.DataFrame:
    loc = s["location_index"].to_numpy()
    spin = s["spinup_start"].to_numpy()
    end_date = [b + datetime.timedelta(days=int(t)) if t >= 0 else None for b, t in zip(spin, res["end_t"])]
    sow = s["sowing_date"].to_numpy()
    countries = locations.loc[loc, "country"].to_numpy()
    lon, lat = locations.loc[loc, "longitude"].to_numpy(), locations.loc[loc, "latitude"].to_numpy()
    w = worlds.loc[loc]
    world_index = replicate * 100_000 + loc
    out = pd.DataFrame({
        "sample_id": [f"{a}_{b}_{CROP}_{(e or d).year}_j{j}_r{replicate}" for a, b, e, d, j
                      in zip(lon, lat, end_date, sow, s["jitter_index"])],
        "location_index": world_index,
        "location_id": [f"{a}_{b}" for a, b in zip(lon, lat)],
        "country": [f"{c}#{replicate}" for c in countries] if n_rep > 1 else countries,
        "crop": CROP,
        "year": [(e or d).year for e, d in zip(end_date, sow)],
        "sowing_year": s["sowing_year"].to_numpy(),
        "jitter_index": s["jitter_index"].to_numpy(),
        "latitude": lat,
        "longitude": lon,
        "awc": 100.0 * locations.loc[loc, "awc"].to_numpy(),  # cm3/cm3 -> cm/m, as process_wofost_dataset
        "bulk_density": locations.loc[loc, "bulk_density"].to_numpy(),
        "sos_doy": s["sos_doy"].to_numpy(),
        "eos_doy": s["eos_doy"].to_numpy(),
        "sowing_doy": [d.timetuple().tm_yday for d in sow],
        "sowing_date": [d.isoformat() for d in sow],
        "sowing_offset_days": [(a - b).days for a, b in zip(sow, s["sos_date"])],
        "maturity_date": [(e or d).isoformat() for e, d in zip(end_date, sow)],
        "season_length_days": [(e - d).days if e else -1 for e, d in zip(end_date, sow)],
        "reached_maturity": res["reached_maturity"],
        "harvested": res["harvested"] & np.isfinite(res["yield"]),  # e.g. locations without soil awc: NaN yield, not harvested
        "end_reason": END_REASONS[res["end_reason"]],
        "window_start": [d.isoformat() for d in s["window_start"]],
        "window_end": [d.isoformat() for d in s["window_end"]],
        "yield_kg_per_ha": res["yield"],
        "yield_t_per_ha": res["yield"] / 1000.0,
        "site_index": loc,
        "base_country": countries,
        "replicate": replicate,
        "irrigated": w["irrigated"].to_numpy(),
        "irrigated_share": w["irrigated_share"].to_numpy(),
        "irrigation_mm": res["irrigation_mm"],
        "emergence_date": [(b + datetime.timedelta(days=int(t))).isoformat() if t >= 0 else "" for b, t in zip(spin, res["emerg_t"])],
        "flowering_date": [(b + datetime.timedelta(days=int(t))).isoformat() if t >= 0 else "" for b, t in zip(spin, res["flower_t"])],
        "dvs_end": res["dvs_end"],
        "biomass_kg_per_ha": res["biomass"],
        "harvest_index": res["hi"],
        "lai_max": res["lai_max"],
        "f_heat": res["f_heat"],
        "f_drought": res["f_dro"],
        "mean_ks": res["mean_ks"],
        "spinup_start": [d.isoformat() for d in spin],
        "weather_source": locations.loc[loc, "weather_source"].to_numpy() if "weather_source" in locations else "own",
    })
    for name in [n for n, *_ in REGION_PARAMS + LOCATION_PARAMS] + ["dT", "sP", "g_mgmt", "tsum_tot", "tsum_tot_base6", "tsum1", "tsum2", "gdd_avail", "emergence_doy_clim"]:
        if name != "irr_draw":
            out[f"scm_{name}"] = w[name].to_numpy(float)
    return out


def load_inputs(inputs_dir: str, locations_csv: str, irrigation_csv: str):
    locations = pd.read_csv(locations_csv, float_precision="round_trip")
    locations.index.name = "location_index"
    with open(os.path.join(inputs_dir, "weather_meta.json")) as f:
        meta = json.load(f)
    weather = np.load(os.path.join(inputs_dir, "weather.npy"), mmap_mode="r")
    soil = pd.read_parquet(os.path.join(inputs_dir, "soil_layers.parquet"))
    irr = pd.read_csv(irrigation_csv).set_index("location_index")["irrigated_share"]
    locations = locations.join(soil.set_index("location_index")[["awc", "bulk_density"]])
    locations["irrigated_share"] = irr.reindex(locations.index)
    locations["has_weather"] = np.asarray(meta["has_weather"], bool)[: len(locations)]
    locations["weather_source"] = list(meta.get("weather_source", ["own"] * len(locations)))[: len(locations)]
    locations["has_soil"] = locations.index.isin(soil["location_index"])
    return locations, weather, soil, meta


def columns_json(table: pd.DataFrame, num_days: int, args: dict) -> dict:
    return {
        "row": "one SCM-simulated growing season of one world (location x replicate); year = harvest year; "
               "day 0 = window_start, NaN after window_end",
        "resolution": "daily (unaggregated)", "num_days": num_days, "align": "calendar",
        "pre_season_days": PRE_SEASON_DAYS, "anchor_day_index": PRE_SEASON_DAYS,
        "units": {"tmin": "degC", "tmax": "degC", "tavg": "degC", "prec": "mm/day", "rad": "J/m2/day", "et0": "mm/day",
                  "cwb": "mm/day", "fpar": "%", "ssm": "kg/m2 (0-10 cm)", "rsm": "kg/m2 (0-100 cm)", "awc": "cm/m",
                  "bulk_density": "g/cm3", "yield_kg_per_ha": "kg dry matter/ha"},
        "ids": ["sample_id", "location_index", "location_id", "country", "crop", "year", "sowing_year", "jitter_index"],
        "metadata": [c for c in table.columns if c not in ("sample_id", "location_index", "location_id", "country", "crop",
                     "year", "sowing_year", "jitter_index", "yield_kg_per_ha", "yield_t_per_ha")
                     and not c.startswith("scm_")],
        "hidden_parameters": [c for c in table.columns if c.startswith("scm_")],
        "static_features": ["latitude", "longitude", "awc", "bulk_density", "sos_doy", "eos_doy", "sowing_doy"],
        "timeseries_features": {name: [f"{name}_d{k:03d}" for k in range(num_days)] for name in TIMESERIES},
        "targets": ["yield_t_per_ha", "yield_kg_per_ha"],
        "generator": args,
    }


def daily_frame(arrays: dict, num_days: int) -> pd.DataFrame:
    cols = {}
    for name in TIMESERIES:
        for k in range(num_days):
            cols[f"{name}_d{k:03d}"] = arrays[name][:, k]
    return pd.DataFrame(cols)


def generate(inputs_dir: str, locations_csv: str, irrigation_csv: str, out_dir: str, seed: int = 0, replicates: int = 1,
             jitters: int = 3, years=range(2005, 2021), perturb: bool = False, location_indices=None,
             max_locations: int = None, chunk_size: int = 500, spinup_fill: float = 0.5, rho_range=None,
             tsum_floor_base6: float = TSUM_FLOOR_BASE6) -> str:
    import pyarrow as pa
    import pyarrow.parquet as pq

    t0 = time.time()
    years = list(years)
    locations, weather, soil, meta = load_inputs(inputs_dir, locations_csv, irrigation_csv)
    usable = locations[locations["has_weather"] & locations["has_soil"]]
    if location_indices is not None:
        usable = usable.loc[[i for i in location_indices if i in usable.index]]
    if max_locations:
        usable = usable.iloc[np.random.default_rng(seed).permutation(len(usable))[:max_locations]].sort_index()
    print(f"{len(usable)}/{len(locations)} locations with weather and soil; {replicates} replicate(s) x {jitters} "
          f"jitter(s) x {len(years)} years; weather perturbation {'on' if perturb else 'off'}", flush=True)
    first_day = datetime.date.fromisoformat(meta["first_day"])
    last_day = (datetime.date.fromisoformat(meta.get("last_required_day", "2021-12-31")) - first_day).days
    lat_all, elev_all = np.asarray(meta["latitude"]), np.asarray(meta["elevation"])
    num_days = num_window_days(usable, years)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"scm_{CROP}_daily.parquet")
    writer, schema, n_rows = None, None, 0
    worlds_all = []
    for rep in range(replicates):
        worlds = sample_worlds(usable, usable["irrigated_share"].to_numpy(), seed, rep, perturb, rho_range)
        worlds_all.append(worlds)
        for c0 in range(0, len(usable), chunk_size):
            chunk = usable.iloc[c0:c0 + chunk_size]
            idx = chunk.index.to_numpy()
            wx = np.asarray(weather[idx], dtype=np.float64)
            table, arrays = run_chunk(chunk, worlds.loc[idx], soil, wx, lat_all[idx], elev_all[idx], first_day, years,
                                      jitters, seed, rep, num_days, spinup_fill, replicates, last_day, tsum_floor_base6)
            frame = pd.concat([table, daily_frame(arrays, num_days)], axis=1)
            batch = pa.Table.from_pandas(frame, preserve_index=False)
            if writer is None:
                schema = batch.schema
                writer = pq.ParquetWriter(path, schema)
            writer.write_table(batch.cast(schema))
            n_rows += len(frame)
            print(f"replicate {rep}: locations {c0 + len(chunk)}/{len(usable)}, {n_rows} rows, {time.time() - t0:.0f} s",
                  flush=True)
    writer.close()
    run_args = {"seed": seed, "replicates": replicates, "jitters": jitters, "years": years, "perturb_weather": perturb,
                "spinup_fill": spinup_fill, "rho_region_range": rho_range, "tsum_floor_base6": tsum_floor_base6, "tsum_ceiling": TSUM_CEILING,
                "n_locations": len(usable), "inputs_dir": inputs_dir,
                "locations_csv": locations_csv, "irrigation_csv": irrigation_csv, "runtime_s": time.time() - t0}
    with open(os.path.join(out_dir, f"scm_{CROP}_daily_columns.json"), "w") as f:
        json.dump(columns_json(frame, num_days, run_args), f, indent=2)
    pd.concat(worlds_all).reset_index().to_parquet(os.path.join(out_dir, "worlds.parquet"), index=False)
    print(f"{n_rows} rows x {num_days} days -> {path} in {time.time() - t0:.0f} s")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--inputs-dir", default="/projects/prjs1788/tnp-crop/scm_inputs")
    parser.add_argument("--locations-csv", default="data/raw/locations/locations_maize_eu27_dense700_s42.csv")
    parser.add_argument("--irrigation-csv", default="experiments/irrigation_map/location_irrigation.csv")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--replicates", type=int, default=1)
    parser.add_argument("--jitters", type=int, default=3)
    parser.add_argument("--years", type=int, nargs=2, default=[2005, 2020], help="first and last sowing year")
    parser.add_argument("--perturb-weather", action="store_true", help="table-level dT / precipitation scaling (§2.2)")
    parser.add_argument("--location-indices", type=int, nargs="*")
    parser.add_argument("--max-locations", type=int)
    parser.add_argument("--chunk-size", type=int, default=500)
    parser.add_argument("--spinup-fill", type=float, default=0.5, help="share of AWC filled on 1 October (spin-up start)")
    parser.add_argument("--rho-region-range", type=float, nargs=2, help="override rho_region's U(lo, hi) (default 0.55 0.90)")
    parser.add_argument("--tsum-floor-base6", type=float, default=TSUM_FLOOR_BASE6,
                        help="shortest cultivar, °C·d emergence -> maturity in base 6 (same hybrid at every location)")
    args = parser.parse_args()
    generate(args.inputs_dir, args.locations_csv, args.irrigation_csv, args.out_dir, args.seed, args.replicates,
             args.jitters, range(args.years[0], args.years[1] + 1), args.perturb_weather, args.location_indices,
             args.max_locations, args.chunk_size, args.spinup_fill, args.rho_region_range, args.tsum_floor_base6)


if __name__ == "__main__":
    main()

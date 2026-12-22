"""Controlled synthetic weather and a one-call season run, for behavioural tests and response curves of the
agronomic SCM (not a weather generator: the prior itself only uses real ERA5-Land weather)."""

import datetime

import numpy as np
import pandas as pd

from src.data_pipeline.scm import prior_scm as scm
from src.data_pipeline.scm.inputs import LAYER_BOUNDS, WEATHER_VARIABLES

V = scm.V
FIRST = datetime.date(2005, 1, 1)


def weather(mean=13.0, amplitude=11.0, rain_cm=0.25, rain_every=3, days=900, et0_peak=0.55):
    """One location's deterministic weather from 2005-01-01: sinusoidal temperature (peak ~20 July), rain every
    `rain_every` days, radiation and ET0 following the season."""
    doy = pd.date_range(FIRST, periods=days, freq="D").dayofyear.to_numpy()
    w = np.zeros((1, days, len(WEATHER_VARIABLES)))
    temp = mean + amplitude * np.sin(2 * np.pi * (doy - 110) / 365)
    w[0, :, V["TEMP"]], w[0, :, V["TMIN"]], w[0, :, V["TMAX"]] = temp, temp - 6, temp + 6
    w[0, :, V["RAIN"]] = np.where(np.arange(days) % rain_every == 0, rain_cm, 0.0)
    w[0, :, V["IRRAD"]] = 1e6 * (14 + 10 * np.sin(2 * np.pi * (doy - 80) / 365))
    et0 = np.clip(0.05 + et0_peak * np.sin(2 * np.pi * (doy - 100) / 365), 0.02, None)
    w[0, :, V["ET0"]], w[0, :, V["ES0"]], w[0, :, V["E0"]] = et0, 0.8 * et0, 1.1 * et0
    w[0, :, V["VAP"]], w[0, :, V["WIND"]] = 12.0, 2.0
    return w


def soil(n, awc=0.15, wp=0.12):
    n_l = len(LAYER_BOUNDS) - 1
    cols = {"location_index": np.arange(n)}
    for i in range(n_l):
        cols[f"theta_sat_l{i}"], cols[f"theta_wp_l{i}"], cols[f"theta_fc_l{i}"] = 0.45, wp, wp + awc
    return scm.SoilLayers.from_table(pd.DataFrame(cols), np.ones(n))


SOW = (datetime.date(2006, 4, 20) - FIRST).days  # step of sowing when the run starts on 1 January 2005


def run(wx, p, irrigate=False, fill=1.0):
    """Seasons sown 20 April 2006 on location 0 of `wx` (one per entry of the parameter arrays), from 1 January 2005."""
    n = len(next(iter(p.values())))
    lay = soil(n)
    w0 = lay.wp + fill * (lay.fc - lay.wp)
    res = scm.simulate(p, wx, np.zeros(n, int), np.zeros(n, int), np.full(n, SOW), SOW + 300, w0, lay,
                       np.full(n, irrigate), last_day=wx.shape[1] - 1)
    return res

"""Behavioural checks of the agronomic SCM (step 3 of experiments/agro_prior/SPEC.md), on controlled synthetic weather:
drought and heat at flowering lower yield, irrigated >= rain-fed, later cultivars gain in long seasons and lose in short
ones, no negative or absurd values. The feature-range and WOFOST-coverage checks on real weather are in
experiments/agro_prior/coverage.py (cluster job)."""

import numpy as np
import pandas as pd
import pytest

from src.data_pipeline.scm import prior_scm as scm
from src.data_pipeline.scm.synthetic import run, weather

V = scm.V


def flowering_step(res):
    assert (res["flower_t"] > 0).all()
    return int(res["flower_t"][0])


def test_drought_at_flowering_lowers_yield():
    wx = weather(rain_cm=0.35)
    p = scm.median_params(1)
    base = run(wx, p)
    f = flowering_step(base)
    dry = wx.copy()
    dry[0, f - 30:f + 20, V["RAIN"]] = 0.0
    dry_fl = run(dry, p)
    assert dry_fl["yield"][0] < 0.9 * base["yield"][0]
    assert dry_fl["f_dro"][0] < base["f_dro"][0]
    # the same 50 dry days placed late in grain filling cost less than around flowering
    late = wx.copy()
    end = int(base["end_t"][0])
    late[0, end - 50:end, V["RAIN"]] = 0.0
    assert run(late, p)["yield"][0] > dry_fl["yield"][0]


def test_heat_at_flowering_lowers_yield_and_only_there():
    wx = weather()
    p = scm.median_params(1)
    base = run(wx, p)
    f = flowering_step(base)
    hot = wx.copy()
    hot[0, f - 7:f + 7, V["TMAX"]] += 12.0  # TMAX only: phenology, RUE (daily mean) and ET0 unchanged
    assert run(hot, p)["yield"][0] < 0.9 * base["yield"][0]
    later = wx.copy()
    later[0, f + 45:f + 59, V["TMAX"]] += 12.0
    np.testing.assert_allclose(run(later, p)["yield"][0], base["yield"][0])


def test_irrigated_is_never_below_rainfed():
    wx = weather(rain_cm=0.2, rain_every=5, et0_peak=0.65)
    locations = pd.DataFrame({"country": ["X"] * 64}, index=pd.Index(np.arange(64), name="location_index"))
    worlds = scm.sample_worlds(locations, np.ones(64), seed=3, replicate=0)
    p = {k: worlds[k].to_numpy(float) for k in worlds.columns if worlds[k].dtype.kind in "fiub"}
    p.update(tsum1=p["f1"] * 1500, tsum2=(1 - p["f1"]) * 1500)
    dry, wet = run(wx, p, False, fill=0.5), run(wx, p, True, fill=0.5)
    assert (wet["yield"] >= dry["yield"] - 1e-6).all()
    assert (wet["yield"] > dry["yield"] + 100).mean() > 0.5  # and it matters when water is short


@pytest.mark.parametrize("season", ["long", "short"])
def test_later_cultivars_gain_in_long_seasons_and_lose_in_short_ones(season):
    # irrigated, so water plays no part (rain-fed, the later cultivars spend longer in summer drought and can lose
    # even in a long season: REPORT.md); "short" = cool site whose autumn frosts end grain filling
    wx = weather(mean=15.0, rain_cm=0.4) if season == "long" else weather(mean=9.0, amplitude=10.0, rain_cm=0.4)
    tsums = np.array([1100.0, 1400.0, 1700.0, 2000.0])
    res = run(wx, scm.median_params(len(tsums), tsum_tot=tsums, w_cap=1e6, mad=0.2), irrigate=True)
    y = res["yield"]
    if season == "long":
        assert res["reached_maturity"].all()
        assert y[2] > y[0] and y[3] > y[1]
    else:
        assert not res["reached_maturity"][-1] and res["reached_maturity"][0]
        assert y[-1] < y.max()


def test_no_negative_or_absurd_values():
    rng = np.random.default_rng(0)
    locations = pd.DataFrame({"country": ["X"] * 200}, index=pd.Index(np.arange(200), name="location_index"))
    worlds = scm.sample_worlds(locations, np.full(200, 0.5), seed=1, replicate=0)
    p = {k: worlds[k].to_numpy(float) for k in worlds.columns if worlds[k].dtype.kind in "fiub"}
    tsum = rng.uniform(900, 2300, 200)
    p.update(tsum1=p["f1"] * tsum, tsum2=(1 - p["f1"]) * tsum)
    for wx in (weather(), weather(mean=18, rain_cm=0.1, rain_every=7, et0_peak=0.8), weather(mean=8)):
        for irrigate in (False, True):
            res = run(wx, p, irrigate, fill=0.7)
            assert np.isfinite(res["yield"]).all() and (res["yield"] >= 0).all()
            # physical limits, not European practice: the maize world record is ~33 t DM/ha of grain; the SCM's upper
            # tail (irrigated, late, high-RUE worlds) is heavier than real European maize, see REPORT.md
            assert res["yield"].max() < 30_000  # kg DM/ha
            assert (res["hi"] <= 0.55 + 1e-9).all()
            assert res["lai_max"].max() <= 7.0 + 1e-9
            assert (res["biomass"] < 50_000).all()

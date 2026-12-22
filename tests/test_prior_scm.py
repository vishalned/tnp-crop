"""Agronomic SCM prior (src/data_pipeline/scm): ET port, seeding, water balance, output format. Synthetic inputs only.

Behavioural and coverage checks (drought at flowering, irrigation, cultivar x season length, WOFOST coverage) are
in step 3 of experiments/agro_prior/SPEC.md.
"""

import datetime

import numpy as np
import pandas as pd
import pytest

from nanotabicl.crop_tables import CropTableConfig, CropTables
from nanotabicl.cybench_features import cybench_features
from src.data_pipeline.scm import et
from src.data_pipeline.scm import prior_scm as scm
from src.data_pipeline.scm.inputs import LAYER_BOUNDS, WEATHER_VARIABLES, _overlap_weights

FIRST_DAY = datetime.date(2005, 1, 1)
YEARS = [2005, 2006, 2007, 2008]


def synthetic_inputs(n_loc=12, seed=0):
    """Locations (one country), 5-layer soils and weather 2005-2009 with a seasonal cycle and random rain."""
    rng = np.random.default_rng(seed)
    days = pd.date_range(FIRST_DAY, datetime.date(2009, 12, 31), freq="D")
    doy = days.dayofyear.to_numpy()
    n_day = len(days)
    locations = pd.DataFrame({
        "country": ["Testland"] * n_loc, "longitude": rng.uniform(0, 10, n_loc), "latitude": rng.uniform(40, 50, n_loc),
        "sos_doy": 107, "eos_doy": 304, "awc": rng.uniform(0.12, 0.2, n_loc), "bulk_density": 1.3,
        "irrigated_share": np.linspace(0, 1, n_loc)})
    locations.index.name = "location_index"
    wx = np.zeros((n_loc, n_day, len(WEATHER_VARIABLES)))
    v = scm.V
    base = 11 + 10 * np.sin(2 * np.pi * (doy - 110) / 365)[None, :] + rng.normal(0, 1, (n_loc, 1))
    noise = rng.normal(0, 2, (n_loc, n_day))
    wx[:, :, v["TEMP"]] = base + noise
    wx[:, :, v["TMIN"]] = base + noise - 5
    wx[:, :, v["TMAX"]] = base + noise + 6
    wx[:, :, v["RAIN"]] = rng.exponential(0.6, (n_loc, n_day)) * (rng.random((n_loc, n_day)) < 0.3)  # cm/day
    wx[:, :, v["IRRAD"]] = 1e6 * (14 + 10 * np.sin(2 * np.pi * (doy - 80) / 365))[None, :]
    wx[:, :, v["VAP"]] = 10.0
    wx[:, :, v["WIND"]] = 2.0
    et0 = np.clip(0.05 + 0.4 * np.sin(2 * np.pi * (doy - 100) / 365), 0.02, None)[None, :]  # cm/day
    wx[:, :, v["ET0"]] = et0
    wx[:, :, v["ES0"]] = 0.8 * et0
    wx[:, :, v["E0"]] = 1.1 * et0
    n_l = len(LAYER_BOUNDS) - 1
    soil = pd.DataFrame({"location_index": locations.index})
    for i in range(n_l):
        soil[f"theta_sat_l{i}"] = 0.45
        soil[f"theta_wp_l{i}"] = rng.uniform(0.08, 0.15, n_loc)
        soil[f"theta_fc_l{i}"] = soil[f"theta_wp_l{i}"] + rng.uniform(0.12, 0.2, n_loc)
    return locations, soil, wx, rng.uniform(40, 50, n_loc), np.full(n_loc, 100.0)


def run(locations, soil, wx, lat, elev, seed=0, replicate=0, jitters=1, years=YEARS):
    worlds = scm.sample_worlds(locations, locations["irrigated_share"].to_numpy(), seed, replicate)
    num_days = scm.num_window_days(locations, years)
    table, arrays = scm.run_chunk(locations, worlds, soil, wx, lat, elev, FIRST_DAY, years, jitters, seed, replicate,
                                  num_days)
    return pd.concat([table, scm.daily_frame(arrays, num_days)], axis=1)


@pytest.fixture(scope="module")
def inputs():
    return synthetic_inputs()


@pytest.fixture(scope="module")
def table(inputs):
    return run(*inputs, jitters=2)


def test_et_port_matches_pcse():
    from pcse import util

    rng = np.random.default_rng(1)
    for _ in range(40):
        day = FIRST_DAY + datetime.timedelta(days=int(rng.integers(0, 365 * 3)))
        lat, elev = rng.uniform(35, 60), rng.uniform(0, 1500)
        tmin = rng.uniform(-5, 20)
        tmax = tmin + rng.uniform(2, 15)
        irrad, vap, wind = rng.uniform(2e6, 3e7), rng.uniform(4, 20), rng.uniform(0.5, 6)
        doy = day.timetuple().tm_yday
        ref = util.penman(day, lat, elev, tmin, tmax, irrad, vap, wind, 0.29, 0.49)
        ours = et.penman(doy, lat, elev, tmin, tmax, irrad, vap, wind)
        np.testing.assert_allclose([float(x) for x in ours], ref, rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(float(et.penman_monteith(doy, lat, elev, tmin, tmax, irrad, vap, wind)),
                                   util.penman_monteith(day, lat, elev, tmin, tmax, irrad, vap, wind), rtol=1e-9, atol=1e-9)


def test_no_perturbation_is_identity(inputs):
    _, _, wx, lat, elev = inputs
    out = scm.perturb_weather(wx, np.zeros(len(lat)), np.ones(len(lat)), lat, elev, FIRST_DAY)
    np.testing.assert_array_equal(out, wx)


def test_perturbation_warms_and_scales_rain(inputs):
    _, _, wx, lat, elev = inputs
    n = len(lat)
    out = scm.perturb_weather(wx, np.full(n, 2.0), np.full(n, 0.5), lat, elev, FIRST_DAY)
    np.testing.assert_allclose(out[:, :, scm.V["TMAX"]], wx[:, :, scm.V["TMAX"]] + 2.0)
    np.testing.assert_allclose(out[:, :, scm.V["RAIN"]], 0.5 * wx[:, :, scm.V["RAIN"]])
    assert out[:, :, scm.V["ET0"]].mean() > wx[:, :, scm.V["ET0"]].mean()


def test_weather_perturbation_off_by_default(inputs):
    locations = inputs[0]
    worlds = scm.sample_worlds(locations, locations["irrigated_share"].to_numpy(), 0, 0)
    assert (worlds["dT"] == 0).all() and (worlds["sP"] == 1).all()
    on = scm.sample_worlds(locations, locations["irrigated_share"].to_numpy(), 0, 0, perturb_weather=True)
    assert on["dT"].nunique() == 1 and on["sP"].nunique() == 1  # one draw per table (region), same for all locations


def test_seeded_and_independent_of_the_location_subset(inputs, table):
    locations, soil, wx, lat, elev = inputs
    again = run(locations, soil, wx, lat, elev, jitters=2)
    pd.testing.assert_frame_equal(table, again)
    keep = [2, 5]
    sub = run(locations.iloc[keep], soil, wx[keep], lat[keep], elev[keep], jitters=2)
    pd.testing.assert_frame_equal(sub.reset_index(drop=True),
                                  table[table["site_index"].isin(locations.index[keep])].reset_index(drop=True))
    other = run(locations, soil, wx, lat, elev, seed=1, jitters=2)
    assert not np.allclose(other["yield_kg_per_ha"], table["yield_kg_per_ha"])


def test_water_balance_closes(inputs):
    locations, soil, wx, lat, elev = inputs
    worlds = scm.sample_worlds(locations, np.ones(len(locations)), 0, 0)
    n = len(locations)
    p = {k: worlds[k].to_numpy(float) for k in worlds.columns if worlds[k].dtype.kind in "fiub"}
    p.update(tsum1=np.full(n, 800.0), tsum2=np.full(n, 800.0))
    layers = scm.SoilLayers.from_table(soil, p["m_awc"])
    w0 = layers.wp + 0.5 * (layers.fc - layers.wp)
    start = np.full(n, (datetime.date(2006, 10, 1) - FIRST_DAY).days)
    for irrigate in (False, True):
        res = scm.simulate(p, wx, np.arange(n), start, np.full(n, 200), 450, w0, layers, np.full(n, irrigate))
        f = res["flux"]
        change = res["w_final"].sum(1) - w0.sum(1)
        inflow = f["rain_in"] + f["irr_in"] - f["notinf"]
        np.testing.assert_allclose(change, inflow - f["evap"] - f["transp"] - f["drain"], atol=1e-6)
        assert (res["w_final"] >= layers.wp * scm.AIR_DRY_FRACTION - 1e-9).all()
        assert (res["w_final"] <= layers.sat + 1e-9).all()


def test_outputs_are_sane(table):
    assert (table["yield_kg_per_ha"] >= 0).all()
    assert table.loc[~table["harvested"], "yield_kg_per_ha"].eq(0).all()
    fpar = table[[c for c in table if c.startswith("fpar_d")]].to_numpy()
    assert np.nanmin(fpar) >= 0 and np.nanmax(fpar) <= 100
    assert (table.loc[~table["irrigated"], "irrigation_mm"] == 0).all()
    assert (table["irrigation_mm"] <= table["scm_w_cap"] + 1e-6).all()
    assert table["harvested"].mean() > 0.5


def test_irrigated_rows_take_soil_moisture_from_the_rainfed_twin(inputs):
    locations, soil, wx, lat, elev = inputs
    loc = locations.copy()
    loc["irrigated_share"] = 1.0  # every world irrigated (u_irr >= 0.5 -> share x u >= 0.5; draw decides)
    wet = run(loc, soil, wx, lat, elev)
    loc["irrigated_share"] = 0.0
    dry = run(loc, soil, wx, lat, elev)
    irr = wet["irrigated"].to_numpy()
    assert irr.any()
    rsm = [c for c in wet if c.startswith(("rsm_d", "ssm_d"))]
    np.testing.assert_array_equal(wet.loc[irr, rsm].to_numpy(), dry.loc[irr, rsm].to_numpy())
    assert (wet.loc[irr, "yield_kg_per_ha"].to_numpy() >= dry.loc[irr, "yield_kg_per_ha"].to_numpy() - 1e-6).mean() > 0.9


def test_cybench_format(table, tmp_path):
    feats, names = cybench_features(table, horizon="eos")
    assert len(names) == 153  # maize, eos, SOS 107 / EOS 304: (12 + 2 + 2) x 9 blocks + 9 statics
    assert np.isfinite(feats).mean() > 0.99
    path = str(tmp_path / "scm.parquet")
    table.to_parquet(path, index=False)
    tables = CropTables(path, CropTableConfig(train_years=(2005, 2007), min_points=3, min_context_years=1,
                                              max_context_years=2))
    assert len(tables.df) == int(table["harvested"].sum())
    assert tables.feature_names == names


def test_overlap_weights():
    w = _overlap_weights(np.array([0, 10, 30.0]), np.array([0, 5, 15, 30.0]))
    np.testing.assert_allclose(w, [[0.5, 0.5, 0.0], [0.0, 0.25, 0.75]])


def test_crops_alive_at_the_end_of_the_weather_are_ended_there(inputs):
    locations, soil, wx, lat, elev = inputs
    worlds = scm.sample_worlds(locations, np.zeros(len(locations)), 0, 0)
    n = len(locations)
    p = {k: worlds[k].to_numpy(float) for k in worlds.columns if worlds[k].dtype.kind in "fiub"}
    p.update(tsum1=np.full(n, 900.0), tsum2=np.full(n, 900.0))
    layers = scm.SoilLayers.from_table(soil, p["m_awc"])
    start = np.full(n, (datetime.date(2008, 10, 1) - FIRST_DAY).days)
    last = start[0] + 300  # weather "ends" ~100 days after a sowing on step 200
    res = scm.simulate(p, wx, np.arange(n), start, np.full(n, 200), 500, layers.fc.copy(), layers, np.zeros(n, bool),
                       last_day=last)
    alive_at_end = res["end_reason"] == 4
    assert alive_at_end.any() and (res["end_t"][alive_at_end] == 300).all()


def test_rho_one_is_a_cultivar_that_matures_by_eos_in_an_average_year(inputs):
    locations, soil, wx, lat, elev = inputs
    n = len(locations)
    temp = wx[:, :, scm.V["TEMP"]]
    tb, topt, tsumem, d_sow = np.full(n, 8.0), np.full(n, 30.0), np.full(n, 100.0), np.zeros(n, int)
    tsum, gdd, emerg, _ = scm.cultivar_tsum(temp, FIRST_DAY, locations["sos_doy"], locations["eos_doy"], YEARS, tb,
                                            topt, np.ones(n), tsumem, d_sow, floor_base6=0.0, ceiling=1e9)
    np.testing.assert_allclose(tsum, gdd)
    assert (emerg > locations["sos_doy"]).all() and (emerg < locations["sos_doy"] + 40).all()
    tt = scm.dev_rate(temp, tb[:, None], topt[:, None])  # thermal time emergence -> EOS, per year, then averaged
    y0s = [(datetime.date(y, 1, 1) - FIRST_DAY).days for y in YEARS]  # from the day after emergence to EOS (doy 304)
    by_year = [[tt[i, y0 + emerg[i]:y0 + 304].sum() for i in range(n)] for y0 in y0s]
    np.testing.assert_allclose(gdd, np.mean(by_year, axis=0), rtol=1e-9)


def test_tsum_floor_is_the_same_base6_hybrid_everywhere(inputs):
    locations, soil, wx, lat, elev = inputs
    n = len(locations)
    temp = wx[:, :, scm.V["TEMP"]]
    tb = np.linspace(6.0, 10.0, n)  # different base temperatures, a tiny rho: every location is on the floor
    tsum, gdd, emerg, tsum6 = scm.cultivar_tsum(temp, FIRST_DAY, locations["sos_doy"], locations["eos_doy"], YEARS, tb,
                                                np.full(n, 30.0), np.full(n, 0.05), np.full(n, 100.0), np.zeros(n, int))
    np.testing.assert_allclose(tsum6, 850.0)
    _, gdd6, _, _ = scm.cultivar_tsum(temp, FIRST_DAY, locations["sos_doy"], locations["eos_doy"], YEARS, np.full(n, 6.0),
                                      np.full(n, 30.0), np.ones(n), np.full(n, 100.0), np.zeros(n, int), 0.0, 1e9)
    np.testing.assert_allclose(tsum / gdd, 850.0 / gdd6)  # the same share of the season as an 850 base-6 hybrid
    assert tsum[-1] < tsum[0]  # in Tb-10 units the same hybrid needs fewer °C·d

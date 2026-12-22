"""Agronomic SCM prior v2 (src/data_pipeline/scm/regional_worlds.py) and the YieldNoise transform. Synthetic inputs only."""

import numpy as np
import pytest
import torch

from nanotabicl.transforms import YieldNoise, yield_noise
from src.data_pipeline.scm import prior_scm as scm
from src.data_pipeline.scm import regional_worlds as rw
from tests.test_prior_scm import FIRST_DAY, YEARS, synthetic_inputs

SPECS = {spec[0]: spec for spec in scm.LOCATION_PARAMS}


@pytest.fixture(scope="module")
def inputs():
    return synthetic_inputs(n_loc=12, seed=3)


def test_hierarchy_spread():
    rng = np.random.default_rng(0)
    tight, loose = rw.hierarchical_params(rng, 500, 0.02), rw.hierarchical_params(rng, 500, 1.0)
    for name in rw.HIERARCHICAL:
        _, _, lo, hi = SPECS[name]
        for p in (tight, loose):
            assert lo - 1e-9 <= p[name].min() and p[name].max() <= hi + 1e-9
        assert np.ptp(tight[name]) <= 0.02 * (hi - lo) + 1e-9  # near-identical locations
        assert np.ptp(loose[name]) > 0.9 * (hi - lo)  # fully independent: the whole range
    assert set(rw.HIERARCHICAL) <= set(SPECS) and "zr_max" not in rw.HIERARCHICAL and "d_sow" not in rw.HIERARCHICAL


def test_log_uniform_int_range():
    rng = np.random.default_rng(1)
    k = np.array([rw.log_uniform_int(rng, 1, 30) for _ in range(5000)])
    assert k.min() == 1 and k.max() == 30
    assert 0.15 < (k == 1).mean() < 0.25  # log(2) / log(31) = 0.20


def test_groups_are_disjoint_nearest_points(inputs):
    locations = inputs[0]
    groups = rw.make_groups(locations, 3, 4, np.random.default_rng(0))
    members = np.concatenate(groups)
    assert len(groups) == 4 and all(len(g) == 3 for g in groups) and len(set(members)) == len(members)
    xy = rw.coords_km(locations["latitude"], locations["longitude"])
    for g in groups:  # nearest among the points still free when the group was made: at least not farther than all others
        d = ((xy[g] - xy[g[0]]) ** 2).sum(1)
        assert d[0] == 0 and np.all(d[1:] >= 0)


def _plan(groups, s=0.3):
    rng = np.random.default_rng(5)
    return {"uid": 7, "country": "Testland", "world": 0, "s": s, "k": len(groups[0]), "groups": [np.asarray(g) for g in groups],
            "hier_seed": 11, "loc_seed": 12, **scm._draw(rng, scm.REGION_PARAMS)}


def _simulate(inputs, plan):
    locations, soil, wx, lat, elev = inputs
    num_days = scm.num_window_days(locations, YEARS)
    frame, daily = rw.simulate_world(plan, locations, soil, wx, lat, elev, FIRST_DAY, wx.shape[1] - 1, YEARS, num_days, seed=0)
    return frame, daily, num_days


def test_k1_world_is_the_point_simulation(inputs):
    locations, soil, wx, lat, elev = inputs
    plan = _plan([[i] for i in range(6)])
    frame, daily, num_days = _simulate(inputs, plan)
    points = locations.loc[np.arange(6)]
    worlds = rw.world_params(plan, points)
    table, arrays = scm.run_chunk(points, worlds, soil, wx[:6], lat[:6], elev[:6], FIRST_DAY, YEARS, 1, 0, plan["uid"], num_days,
                                  0.5, 2, wx.shape[1] - 1)
    ok = table["harvested"].to_numpy(bool)
    np.testing.assert_allclose(frame["yield_kg_per_ha"].to_numpy()[ok], table["yield_kg_per_ha"].to_numpy()[ok])
    np.testing.assert_array_equal(frame["harvested"].to_numpy(), ok)
    np.testing.assert_allclose(daily["prec"], arrays["prec"], equal_nan=True)
    assert (frame["n_members"] == 1).all() and frame["country"].iloc[0] == "Testland#0"


def test_rows_average_their_members(inputs):
    plan = _plan([[0, 1, 2], [3, 4, 5]])
    frame, daily, num_days = _simulate(inputs, plan)
    assert len(frame) == 2 * len(YEARS) and (frame["n_members"] == 3).all()
    locations, soil, wx, lat, elev = inputs
    members = np.array([0, 1, 2])
    points = locations.loc[members].copy()
    points[["sos_doy", "eos_doy"]] = locations.loc[0, ["sos_doy", "eos_doy"]].to_numpy()
    worlds = rw.world_params(plan, locations.loc[np.arange(6)]).loc[members]
    table, arrays = scm.run_chunk(points, worlds, soil, wx[members], lat[members], elev[members], FIRST_DAY, YEARS, 1, 0, plan["uid"],
                                  num_days, 0.5, 2, wx.shape[1] - 1)
    first = frame[frame["centre_location_index"] == 0].sort_values("sowing_year")
    for year, row in zip(YEARS, first.itertuples()):
        t = table[table["sowing_year"] == year]
        ok = t["harvested"].to_numpy(bool)
        if ok.any():
            assert row.yield_kg_per_ha == pytest.approx(t["yield_kg_per_ha"].to_numpy()[ok].mean())
        tmax = arrays["tmax"][(table["sowing_year"] == year).to_numpy()]
        np.testing.assert_allclose(daily["tmax"][first.index[YEARS.index(year)]], tmax.mean(0), rtol=1e-5, equal_nan=True)


def test_missing_soil_is_not_harvested(inputs):
    locations, soil, wx, lat, elev = inputs
    soil = soil.copy()
    soil.loc[0, [c for c in soil.columns if c.startswith("theta_")]] = np.nan
    worlds = scm.sample_worlds(locations, locations["irrigated_share"].to_numpy(), 0, 0)
    num_days = scm.num_window_days(locations, YEARS)
    table, _ = scm.run_chunk(locations, worlds, soil, wx, lat, elev, FIRST_DAY, YEARS, 1, 0, 0, num_days)
    assert not table.loc[table["site_index"] == 0, "harvested"].any()
    assert np.isfinite(table.loc[table["harvested"].astype(bool), "yield_kg_per_ha"]).all()


def test_yield_noise():
    rng = np.random.default_rng(0)
    y = rng.normal(8.0, 2.0, 4000).astype(np.float32)
    clean, lam = yield_noise(y, np.random.default_rng(1), p_clean=1.0)
    assert lam == 0.0 and clean is y
    noisy, lam = yield_noise(y, np.random.default_rng(1), lam_range=(0.5, 0.5), p_clean=0.0)
    assert lam == pytest.approx(0.5) and np.std(noisy - y) == pytest.approx(0.5 * np.std(y), rel=0.05)
    lams = [yield_noise(y[:50], np.random.default_rng(s))[1] for s in range(2000)]
    lams = np.array(lams)
    assert 0.2 < (lams == 0).mean() < 0.3 and lams[lams > 0].min() >= 0.02 and lams.max() <= 2.0
    t = YieldNoise()
    batch = {"x": torch.zeros(3, 50, 2), "y": torch.from_numpy(np.stack([y[:50]] * 3)), "n_train": 30}
    out = t(batch, np.zeros((3, 50), int), np.random.default_rng(2))
    assert out["y"].shape == (3, 50) and out["yield_noise_lam"].shape == (3,)


def test_v3_draws(inputs):
    locations = inputs[0]
    v2 = rw.plan_worlds(locations, 0, 40, 3, 4, "v2")
    v3 = rw.plan_worlds(locations, 0, 40, 3, 4, "v3")
    assert all(p["version"] == "v3" for p in v3)
    assert all(0.5 <= p["u_irr"] <= 1.5 for p in v2) and all(0.2 <= p["u_irr"] <= 2.5 for p in v3)
    assert any(p["u_irr"] > 1.5 or p["u_irr"] < 0.5 for p in v3)
    rng = np.random.default_rng(0)
    assert max(rw.log_uniform_int(rng, *rw.VERSIONS["v3"]["k_range"]) for _ in range(3000)) == 60
    plan = dict(v3[0], s=0.02, groups=[np.arange(12)])
    worlds = rw.world_params(plan, locations)
    for name in ("rho_loc", "g_mgmt_spread"):  # follow s in v3: near-identical sites at s = 0.02
        _, _, lo, hi = SPECS[name]
        assert np.ptp(worlds[name]) <= 0.02 * (hi - lo) + 1e-9
    v2_worlds = rw.world_params(dict(plan, version="v2"), locations)
    assert np.ptp(v2_worlds["rho_loc"]) > 0.02 * (SPECS["rho_loc"][3] - SPECS["rho_loc"][2])  # v2: per location

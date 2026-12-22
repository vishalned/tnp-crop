"""Agronomic SCM prior v2: many regional worlds, each with its own structure (the v1 simulator, `prior_scm.run_chunk`).

v1 drew ~45 parameters independently per location and 3 per region, so every table had the same structure: large
differences between locations, small year effects (experiments/agro_prior/REPORT.md §7). Here each table
(= regional world, `country` column `<country>#<world>`) draws its own structure:

1. Hierarchy strength s ~ logU(0.02, 1.0) per world. The physiology/management parameters (`HIERARCHICAL`) get a regional
   value u_reg (in units of the parameter's range) and each location u_loc = (1 - s) u_reg + s u_ind, u_ind its own uniform
   draw: a location deviates from the region by at most s x the range, s = 1 is fully independent locations. Soil, roots,
   sowing shift, irrigation draw, rho_loc and g_mgmt_spread stay per location; rho_region, u_irr, g_mgmt_region per world.
2. Spatial scale k ~ logU-integer(1, 30) per world: each row is the average of k nearby points of the country (greedy,
   non-overlapping groups of nearest points; all members use the group centre's crop calendar, so the daily windows line
   up). Daily series are averaged over the members before features are built; the yield is the mean over the harvested
   members; a row is harvested when at least half its members are. k = 1 is pixel level.
3. Many worlds: `worlds_per_country` worlds per country, each a random subset of n_sites groups, n_sites ~ logU-integer(
   min_sites, max_sites), capped by the country's points / k (k is lowered when the country can't give min_sites groups).
Yield noise is not added here: it is a training transform (`nanotabicl.transforms.YieldNoise`), so it also applies to WOFOST.
Locations without soil awc are left out. Every draw is seeded by (seed, country, world).

v3 (`--version v3`, scm_agro_v3): rho_loc and g_mgmt_spread follow s too, k ~ logU-integer(1, 60), u_irr ~ U(0.2, 2.5).

    uv run python -m src.data_pipeline.scm.regional_worlds --out-dir /projects/prjs1788/tnp-crop/scm_agro_v2 [--plan-only]
    uv run python -m src.data_pipeline.scm.regional_worlds --version v3 --out-dir /projects/prjs1788/tnp-crop/scm_agro_v3
"""

import argparse
import datetime
import json
import os
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from src.data_pipeline.scm import prior_scm as scm

HIERARCHICAL = ["rue", "hi_pot", "laimax", "lai_mid", "lai_steep", "dvs_sen", "f_green", "sen_q", "perdl", "a_exp", "k_ext", "tb",
                "topt", "t0", "t1", "t2", "t3", "tcrit", "tlim", "alpha_h", "delta_cool", "kappa", "w1", "w2", "dvs_lag", "r_remob",
                "f1", "tsumem", "cfet", "depnr", "mad", "phi", "w_cap", "eta", "dvs_stop", "t_kill"]
SPREAD_RANGE = (0.02, 1.0)  # s, log-uniform
K_RANGE = (1, 30)  # points per row, log-uniform integer (v2)
# v3 (experiments/agro_prior/REPORT.md §8): rho_loc and g_mgmt_spread follow s too, k up to 60, u_irr ~ U(0.2, 2.5)
VERSIONS = {
    "v2": {"hierarchical": HIERARCHICAL, "k_range": K_RANGE, "u_irr": (0.5, 1.5)},
    "v3": {"hierarchical": HIERARCHICAL + ["rho_loc", "g_mgmt_spread"], "k_range": (1, 60), "u_irr": (0.2, 2.5)},
}
WORLD_STREAM = 7  # rng stream id of the world-level draws (v1 uses 0-3)


def log_uniform_int(rng, lo: int, hi: int) -> int:
    """An integer in [lo, hi], log-uniform: floor(exp(U(log lo, log(hi + 1))))."""
    return int(min(hi, np.floor(np.exp(rng.uniform(np.log(lo), np.log(hi + 1))))))


def _value(spec, u):
    name, kind, lo, hi = spec
    if kind == "u":
        return lo + u * (hi - lo)
    if kind == "logu":
        return np.exp(np.log(lo) + u * (np.log(hi) - np.log(lo)))
    raise ValueError(f"{name}: hierarchical draws need a continuous parameter, got {kind}")


def hierarchical_params(rng, n: int, s: float, names=HIERARCHICAL) -> dict:
    """{name: [n] values}: the regional value of every hierarchical parameter (`names`) and each location's deviation, spread s."""
    specs = {spec[0]: spec for spec in scm.LOCATION_PARAMS}
    out = {}
    for name in names:
        u_reg, u_ind = rng.random(), rng.random(n)
        out[name] = _value(specs[name], (1.0 - s) * u_reg + s * u_ind)
    return out


def coords_km(lat, lon):
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    return np.stack([lat * 111.0, lon * 111.0 * np.cos(np.deg2rad(lat))], axis=1)


def make_groups(points: pd.DataFrame, k: int, n_sites: int, rng) -> list:
    """n_sites non-overlapping groups of k nearest points (location indices; the first one is the group centre)."""
    xy = coords_km(points["latitude"], points["longitude"])
    free = np.ones(len(points), bool)
    groups = []
    for c in rng.permutation(len(points)):
        if len(groups) == n_sites:
            break
        if not free[c]:
            continue
        cand = np.flatnonzero(free)
        d = ((xy[cand] - xy[c]) ** 2).sum(1)
        members = cand[np.argsort(d, kind="stable")[:k]]
        if len(members) < k:
            break
        free[members] = False
        groups.append(points.index[members].to_numpy())
    return groups


def plan_worlds(usable: pd.DataFrame, seed: int, worlds_per_country: int, min_sites: int, max_sites: int,
                version: str = "v2") -> list:
    """The world specs: {uid, country, world, version, s, k, groups, rho_region, u_irr, g_mgmt_region} (no simulation)."""
    cfg = VERSIONS[version]
    region_specs = [(n, kind, *cfg["u_irr"]) if n == "u_irr" else (n, kind, lo, hi) for n, kind, lo, hi in scm.REGION_PARAMS]
    plans = []
    countries = sorted(usable["country"].unique())
    for ci, country in enumerate(countries):
        pts = usable[usable["country"] == country]
        if len(pts) < min_sites:
            continue
        for w in range(worlds_per_country):
            rng = np.random.default_rng([seed, scm.region_key(country), w, WORLD_STREAM])
            s = float(np.exp(rng.uniform(np.log(SPREAD_RANGE[0]), np.log(SPREAD_RANGE[1]))))
            k = min(log_uniform_int(rng, *cfg["k_range"]), len(pts) // min_sites)
            n_sites = min(log_uniform_int(rng, min_sites, max_sites), len(pts) // k)
            groups = make_groups(pts, k, n_sites, rng)
            region = scm._draw(rng, region_specs)
            plans.append({"uid": ci * 10_000 + w, "country": country, "world": w, "version": version, "s": s, "k": k, "groups": groups,
                          "hier_seed": int(rng.integers(2 ** 31)), "loc_seed": int(rng.integers(2 ** 31)), **region})
    return plans


def world_params(plan: dict, points: pd.DataFrame) -> pd.DataFrame:
    """The v1 `worlds` frame of one world's points (index = location_index): per-location draws, the hierarchical
    parameters, the world's regional parameters, irrigation, g_mgmt."""
    n = len(points)
    lrng = np.random.default_rng(plan["loc_seed"])
    names = VERSIONS[plan.get("version", "v2")]["hierarchical"]
    local = [spec for spec in scm.LOCATION_PARAMS if spec[0] not in names]
    rows = [scm._draw(lrng, local) for _ in range(n)]
    worlds = pd.DataFrame(rows, index=points.index)
    for name, values in hierarchical_params(np.random.default_rng(plan["hier_seed"]), n, plan["s"], names).items():
        worlds[name] = values
    worlds = worlds[[spec[0] for spec in scm.LOCATION_PARAMS]]
    for name, *_ in scm.REGION_PARAMS:
        worlds[name] = plan[name]
    worlds["dT"], worlds["sP"] = 0.0, 1.0
    share = np.nan_to_num(points["irrigated_share"].to_numpy(float), nan=0.0)
    worlds["irrigated_share"] = share
    worlds["irrigated"] = worlds["irr_draw"].to_numpy() < np.clip(share * worlds["u_irr"].to_numpy(), 0.0, 1.0)
    worlds["g_mgmt"] = np.clip(worlds["g_mgmt_region"] * worlds["g_mgmt_spread"], 0.55, 1.0)
    worlds["replicate"] = plan["uid"]
    worlds.index.name = "location_index"
    return worlds


def aggregate(plan: dict, table: pd.DataFrame, arrays: dict, points: pd.DataFrame, worlds: pd.DataFrame) -> tuple:
    """Per (group, sowing year): mean daily series of all members, mean yield of the harvested members, statics averaged."""
    group_of = {int(loc): g for g, members in enumerate(plan["groups"]) for loc in members}
    g = table["site_index"].map(group_of).to_numpy()
    key = g * 10_000 + table["sowing_year"].to_numpy()
    keys, inv = np.unique(key, return_inverse=True)
    n = np.bincount(inv).astype(float)
    ok = table["harvested"].to_numpy(bool) & np.isfinite(table["yield_kg_per_ha"].to_numpy(float))
    n_ok = np.bincount(inv, weights=ok.astype(float))
    y_sum = np.bincount(inv, weights=np.where(ok, table["yield_kg_per_ha"].to_numpy(float), 0.0))
    y2_sum = np.bincount(inv, weights=np.where(ok, table["yield_kg_per_ha"].to_numpy(float) ** 2, 0.0))
    y_mean = np.where(n_ok > 0, y_sum / np.maximum(n_ok, 1), np.nan)
    y_sd = np.sqrt(np.maximum(y2_sum / np.maximum(n_ok, 1) - np.nan_to_num(y_mean) ** 2, 0.0))
    mean = lambda col: np.bincount(inv, weights=table[col].to_numpy(float)) / n  # noqa: E731
    daily = {}
    for name, a in arrays.items():
        out = np.zeros((len(keys), a.shape[1]))
        np.add.at(out, inv, a.astype(np.float64))
        daily[name] = (out / n[:, None]).astype(np.float32)
    first = pd.Series(np.arange(len(table))).groupby(inv).first().to_numpy()
    centre = np.array([plan["groups"][gi][0] for gi in keys // 10_000])
    irr = worlds.loc[table["site_index"].to_numpy(), "irrigated"].to_numpy(float)
    gid = keys // 10_000
    site = plan["uid"] * 1_000 + gid
    lat, lon = mean("latitude"), mean("longitude")
    out = pd.DataFrame({
        "sample_id": [f"w{plan['uid']}_g{a}_{y}" for a, y in zip(gid, keys % 10_000)],
        "location_index": site,
        "location_id": [f"{a:.4f}_{b:.4f}" for a, b in zip(lon, lat)],
        "country": f"{plan['country']}#{plan['world']}",
        "crop": scm.CROP,
        "year": [datetime.date.fromisoformat(d).year for d in table["window_end"].to_numpy()[first]],
        "sowing_year": keys % 10_000,
        "jitter_index": 0,
        "latitude": lat, "longitude": lon,
        "awc": mean("awc"), "bulk_density": mean("bulk_density"),
        "sos_doy": table["sos_doy"].to_numpy()[first], "eos_doy": table["eos_doy"].to_numpy()[first],
        "window_start": table["window_start"].to_numpy()[first], "window_end": table["window_end"].to_numpy()[first],
        "reached_maturity": np.bincount(inv, weights=table["reached_maturity"].to_numpy(float)) / n >= 0.5,
        "harvested": (n_ok / n >= 0.5) & np.isfinite(y_mean),
        "yield_kg_per_ha": y_mean, "yield_t_per_ha": y_mean / 1000.0,
        "site_index": site, "base_country": plan["country"], "replicate": plan["world"],
        "centre_location_index": centre, "n_members": n.astype(int), "harvested_share": n_ok / n,
        "member_yield_sd_kg": y_sd, "irrigated_share": np.bincount(inv, weights=irr) / n,
        "scm_s": plan["s"], "scm_k": plan["k"], "scm_world_uid": plan["uid"],
        "scm_rho_region": plan["rho_region"], "scm_u_irr": plan["u_irr"], "scm_g_mgmt_region": plan["g_mgmt_region"],
    })
    return out, daily


def simulate_world(plan: dict, usable: pd.DataFrame, soil: pd.DataFrame, weather, lat_all, elev_all, first_day, last_day,
                   years, num_days: int, seed: int, tsum_floor_base6: float = scm.TSUM_FLOOR_BASE6) -> tuple:
    """Simulate every member point of one world (v1 simulator, 1 jitter) and aggregate its groups."""
    members = np.concatenate(plan["groups"])
    points = usable.loc[members].copy()
    for grp in plan["groups"]:  # the group centre's crop calendar for every member
        points.loc[grp, ["sos_doy", "eos_doy"]] = usable.loc[grp[0], ["sos_doy", "eos_doy"]].to_numpy()
    worlds = world_params(plan, points)
    wx = np.asarray(weather[members], dtype=np.float64)
    table, arrays = scm.run_chunk(points, worlds, soil, wx, lat_all[members], elev_all[members], first_day, years, 1, seed,
                                  plan["uid"], num_days, 0.5, 2, last_day, tsum_floor_base6)
    return aggregate(plan, table, arrays, points, worlds)


_G = {}


def _init(inputs_dir, locations_csv, irrigation_csv):
    locations, weather, soil, meta = scm.load_inputs(inputs_dir, locations_csv, irrigation_csv)
    _G.update(usable=usable_locations(locations), weather=weather, soil=soil, meta=meta)


def _work(args):
    plan, years, num_days, seed = args
    m = _G["meta"]
    first_day = datetime.date.fromisoformat(m["first_day"])
    last_day = (datetime.date.fromisoformat(m.get("last_required_day", "2021-12-31")) - first_day).days
    frame, daily = simulate_world(plan, _G["usable"], _G["soil"], _G["weather"], np.asarray(m["latitude"]), np.asarray(m["elevation"]),
                                  first_day, last_day, years, num_days, seed)
    return pd.concat([frame, scm.daily_frame(daily, num_days)], axis=1), int(sum(len(g) for g in plan["groups"]))


def usable_locations(locations: pd.DataFrame) -> pd.DataFrame:
    return locations[locations["has_weather"] & locations["has_soil"] & np.isfinite(locations["awc"])]


def generate(inputs_dir, locations_csv, irrigation_csv, out_dir, seed=0, worlds_per_country=80, min_sites=10, max_sites=60,
             years=range(2005, 2021), workers=8, plan_only=False, max_worlds=None, version="v2"):
    import pyarrow as pa
    import pyarrow.parquet as pq

    t0 = time.time()
    years = list(years)
    locations, _, _, _ = scm.load_inputs(inputs_dir, locations_csv, irrigation_csv)
    usable = usable_locations(locations)
    plans = plan_worlds(usable, seed, worlds_per_country, min_sites, max_sites, version)
    if max_worlds:
        plans = [plans[i] for i in np.random.default_rng(seed).permutation(len(plans))[:max_worlds]]
    sites = np.array([len(p["groups"]) for p in plans])
    pts = np.array([sum(len(g) for g in p["groups"]) for p in plans])
    print(f"{len(usable)}/{len(locations)} usable locations (weather, soil, awc); {len(plans)} worlds in "
          f"{len({p['country'] for p in plans})} countries; sites per world median {np.median(sites):.0f} "
          f"(min {sites.min()}, max {sites.max()}); expected rows {sites.sum() * len(years):,}; simulated point-seasons "
          f"{pts.sum() * len(years):,}; k median {np.median([p['k'] for p in plans]):.0f}", flush=True)
    if plan_only:
        return None
    num_days = scm.num_window_days(usable, years)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"scm_{scm.CROP}_daily.parquet")
    writer, schema, n_rows, n_pts = None, None, 0, 0
    jobs = [(p, years, num_days, seed) for p in plans]
    with Pool(workers, initializer=_init, initargs=(inputs_dir, locations_csv, irrigation_csv)) as pool:
        for i, (frame, npts) in enumerate(pool.imap(_work, jobs, chunksize=1)):
            batch = pa.Table.from_pandas(frame, preserve_index=False)
            if writer is None:
                schema = batch.schema
                writer = pq.ParquetWriter(path, schema)
            writer.write_table(batch.cast(schema))
            n_rows += len(frame)
            n_pts += npts * len(years)
            if (i + 1) % 50 == 0 or i + 1 == len(jobs):
                print(f"worlds {i + 1}/{len(jobs)}: {n_rows:,} rows, {n_pts:,} point-seasons, {time.time() - t0:.0f} s", flush=True)
    writer.close()
    world_table = pd.DataFrame([{k: v for k, v in p.items() if k != "groups"} | {"n_sites": len(p["groups"])} for p in plans])
    world_table.to_parquet(os.path.join(out_dir, "worlds.parquet"), index=False)
    run_args = {"version": f"{version} regional worlds", "seed": seed, "worlds_per_country": worlds_per_country, "min_sites": min_sites,
                "max_sites": max_sites, "spread_range": SPREAD_RANGE, **VERSIONS[version],
                "years": years, "n_worlds": len(plans), "n_rows": n_rows, "point_seasons": n_pts, "workers": workers,
                "inputs_dir": inputs_dir, "locations_csv": locations_csv, "irrigation_csv": irrigation_csv,
                "runtime_s": time.time() - t0}
    cols = scm.columns_json(frame, num_days, run_args)
    cols["row"] = ("one regional-world site (the mean of n_members nearby simulated points) x sowing year; year = harvest year; "
                   "day 0 = window_start, NaN after window_end")
    with open(os.path.join(out_dir, f"scm_{scm.CROP}_daily_columns.json"), "w") as f:
        json.dump(cols, f, indent=2, default=str)
    print(f"{n_rows:,} rows x {num_days} days ({n_pts:,} simulated point-seasons) -> {path} in {time.time() - t0:.0f} s "
          f"({os.path.getsize(path) / 1e9:.2f} GB)")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--inputs-dir", default="/projects/prjs1788/tnp-crop/scm_inputs")
    parser.add_argument("--locations-csv", default="data/raw/locations/locations_maize_eu27_dense700_s42.csv")
    parser.add_argument("--irrigation-csv", default="experiments/irrigation_map/location_irrigation.csv")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--worlds-per-country", type=int, default=80)
    parser.add_argument("--min-sites", type=int, default=10, help="= data.min_points of the training tables")
    parser.add_argument("--max-sites", type=int, default=60)
    parser.add_argument("--years", type=int, nargs=2, default=[2005, 2020], help="first and last sowing year")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-worlds", type=int, help="a random subset of the worlds (smoke runs)")
    parser.add_argument("--plan-only", action="store_true", help="print the plan (worlds, rows, point-seasons) and stop")
    parser.add_argument("--version", choices=sorted(VERSIONS), default="v2", help="draw ranges (VERSIONS); v2 = scm_agro_v2")
    a = parser.parse_args()
    generate(a.inputs_dir, a.locations_csv, a.irrigation_csv, a.out_dir, a.seed, a.worlds_per_country, a.min_sites,
             a.max_sites, range(a.years[0], a.years[1] + 1), a.workers, a.plan_only, a.max_worlds, a.version)


if __name__ == "__main__":
    main()

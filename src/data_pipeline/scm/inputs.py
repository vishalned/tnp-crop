"""Inputs of the agronomic SCM, packed once so a run never reads 12k CSVs (SPEC.md §2.1, §5.1).

- `pack_weather`: the cached ERA5-Land files (one CSV per location, PCSE units) -> one float32 array
  `weather.npy` [location, day, variable] + `weather_meta.json` (variables, first day, per-location
  latitude/elevation/availability). Row = `location_index` = row of the locations CSV.
- `soil_layers`: the raw SoilGrids table (`download_raw_soilgrids.py`) -> per location the 5 SCM layers'
  theta_sat (pF -1), theta_fc (pF 2.0), theta_wp (pF 4.2), from the same Woesten pedotransfer functions the
  WOFOST soil files use (`calculate_van_genuchten`), thickness-weighted from SoilGrids' 6 depths, plus the
  static features `awc` (cm3/cm3, top layer) and `bulk_density` exactly as `compute_topsoil_static_features`.

    uv run python -m src.data_pipeline.scm.inputs --locations-csv data/raw/locations/locations_maize_eu27_dense700_s42.csv \
        --raw-soil /projects/prjs1788/tnp-crop/data/raw/soilgrids_raw/soilgrids_raw_maize_eu27_dense700_s42.parquet \
        --out-dir /projects/prjs1788/tnp-crop/scm_inputs
"""

import argparse
import datetime
import json
import os

import numpy as np
import pandas as pd

from src.data_pipeline.paths import RAW_DIR
from src.data_pipeline.soil.utils_soil.default_soil_variables import default_pf_field_capacity, default_pf_wilting_point
from src.data_pipeline.soil.utils_soil.generate_soil_files import calculate_soil_moisture_content, calculate_van_genuchten
from src.data_pipeline.weather.utils_weather.gee_weather import GEE_WEATHER_SOURCE, _weather_cache_path, era5_land_cell

WEATHER_VARIABLES = ["TMIN", "TMAX", "TEMP", "RAIN", "IRRAD", "VAP", "WIND", "E0", "ES0", "ET0"]  # PCSE units (RAIN, E0.. cm/d)
FIRST_DAY = datetime.date(2005, 1, 1)
LAST_DAY = datetime.date(2021, 12, 31)
LAST_REQUIRED_DAY = datetime.date(2020, 12, 31)  # most caches end here; seasons still running are ended on it
# SCM layers (cm); ssm = layer 0, rsm = layers 0-3 (SPEC.md §5.1)
LAYER_BOUNDS = np.array([0.0, 10.0, 30.0, 60.0, 100.0, 200.0])
SOILGRIDS_BOUNDS = np.array([0.0, 5.0, 15.0, 30.0, 60.0, 100.0, 200.0])  # default_zs()


def pixel_files(weather_dir: str) -> dict:
    """{ERA5-Land pixel: cache file}: per pixel the first file in sorted order, the one
    `gee_weather._cell_cache_file` hands to a location without its own file."""
    suffix = f"_{GEE_WEATHER_SOURCE}.csv"
    out = {}
    for name in sorted(os.listdir(weather_dir)):
        if name.startswith("weather_") and name.endswith(suffix):
            lon, lat = name[len("weather_"):-len(suffix)].split("_")
            out.setdefault(era5_land_cell(float(lon), float(lat)), os.path.join(weather_dir, name))
    out.pop(None, None)
    return out


def pack_weather(locations: pd.DataFrame, weather_dir: str, out_dir: str) -> dict:
    """Write `weather.npy` and `weather_meta.json`. A location without its own cache file takes the file of its
    ERA5-Land pixel (as the WOFOST runs did) unchanged: same ERA5-Land values, but E0/ES0/ET0, LAT and ELEV of
    that file's point (the WOFOST runs recomputed them with the location's own elevation, which is not cached).
    `has_weather`: complete from 2005-01-01 to `LAST_REQUIRED_DAY`."""
    days = pd.date_range(FIRST_DAY, LAST_DAY, freq="D")
    n_loc, n_day = len(locations), len(days)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "weather.npy")
    array = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=(n_loc, n_day, len(WEATHER_VARIABLES)))
    array[:] = np.nan
    lat, elev, has = np.full(n_loc, np.nan), np.full(n_loc, np.nan), np.zeros(n_loc, bool)
    source = [""] * n_loc
    by_pixel = pixel_files(weather_dir)
    n_required = (LAST_REQUIRED_DAY - FIRST_DAY).days + 1
    for i, row in enumerate(locations.itertuples(index=False)):
        f = _weather_cache_path(row.longitude, row.latitude, weather_dir)
        if os.path.exists(f):
            source[i] = "own"
        else:
            f = by_pixel.get(era5_land_cell(row.longitude, row.latitude))
            if f is None:
                continue
            source[i] = os.path.basename(f)
        df = pd.read_csv(f)
        df["DAY"] = pd.to_datetime(df["DAY"])
        df = df.drop_duplicates("DAY").set_index("DAY").reindex(days)
        if "TEMP" not in df or df["TEMP"].isna().all():
            df["TEMP"] = (df["TMIN"] + df["TMAX"]) / 2.0
        array[i] = df[WEATHER_VARIABLES].to_numpy(np.float32)
        lat[i], elev[i] = float(df["LAT"].dropna().iloc[0]), float(df["ELEV"].dropna().iloc[0])
        has[i] = bool(np.isfinite(array[i, :n_required]).all())
        if i % 1000 == 0:
            print(f"weather {i}/{n_loc}", flush=True)
    array.flush()
    meta = {"variables": WEATHER_VARIABLES, "first_day": FIRST_DAY.isoformat(), "n_days": n_day,
            "last_required_day": LAST_REQUIRED_DAY.isoformat(), "weather_source": source,
            "units": "PCSE (degC, cm/day, J/m2/day, hPa, m/s)", "latitude": lat.tolist(), "elevation": elev.tolist(),
            "has_weather": has.tolist()}
    with open(os.path.join(out_dir, "weather_meta.json"), "w") as f:
        json.dump(meta, f)
    print(f"weather: {has.sum()}/{n_loc} locations complete to {LAST_REQUIRED_DAY} "
          f"({sum(s not in ('', 'own') for s in source)} from another file of the same pixel) -> {path}")
    return meta


def _overlap_weights(lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    """[SCM layer, SoilGrids layer] share of the SCM layer's thickness that lies in the SoilGrids layer."""
    lo = np.maximum(lower[:-1, None], upper[None, :-1])
    hi = np.minimum(lower[1:, None], upper[None, 1:])
    return np.clip(hi - lo, 0, None) / np.diff(lower)[:, None]


def soil_layers(raw: pd.DataFrame) -> pd.DataFrame:
    """One row per location: theta_{sat,fc,wp}_l{0..4} of the SCM layers, awc (cm3/cm3, top SoilGrids layer, the
    WOFOST pipeline's static feature) and bulk_density."""
    raw = raw.sort_values(["location_index", "zmin"]).reset_index(drop=True)
    vg = calculate_van_genuchten(raw)
    theta = {name: calculate_soil_moisture_content(pf, vg.alpha.to_numpy(), vg.n.to_numpy(), vg.theta_r.to_numpy(),
                                                   vg.theta_s.to_numpy())
             for name, pf in (("sat", -1.0), ("fc", default_pf_field_capacity()), ("wp", default_pf_wilting_point()))}
    n_depth = len(SOILGRIDS_BOUNDS) - 1
    counts = raw.groupby("location_index").size()
    if (counts != n_depth).any():
        raise ValueError(f"locations without {n_depth} SoilGrids depths: {counts[counts != n_depth].index.tolist()[:10]}")
    weights = _overlap_weights(LAYER_BOUNDS, SOILGRIDS_BOUNDS)  # [5, 6]
    out = pd.DataFrame({"location_index": raw["location_index"].to_numpy()[::n_depth]})
    for name, values in theta.items():
        per_loc = np.asarray(values, float).reshape(-1, n_depth)
        layered = per_loc @ weights.T
        for layer in range(layered.shape[1]):
            out[f"theta_{name}_l{layer}"] = layered[:, layer]
    out["awc"] = np.asarray(theta["fc"]).reshape(-1, n_depth)[:, 0] - np.asarray(theta["wp"]).reshape(-1, n_depth)[:, 0]
    out["bulk_density"] = raw["bdod"].to_numpy()[::n_depth]
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--locations-csv", required=True)
    parser.add_argument("--raw-soil", required=True)
    parser.add_argument("--weather-dir", default=os.path.join(RAW_DIR, "weather"))
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--skip-weather", action="store_true")
    args = parser.parse_args()
    locations = pd.read_csv(args.locations_csv, float_precision="round_trip")
    os.makedirs(args.out_dir, exist_ok=True)
    soil = soil_layers(pd.read_parquet(args.raw_soil))
    soil.to_parquet(os.path.join(args.out_dir, "soil_layers.parquet"), index=False)
    print(f"soil: {len(soil)} locations")
    if not args.skip_weather:
        pack_weather(locations, args.weather_dir, args.out_dir)


if __name__ == "__main__":
    main()

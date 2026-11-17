"""Calibrated WOFOST baseline: the same per-region variance-matching bias correction as the benchmark's `lpjml_bc` (cybench/models/lpjml_model.py), applied to our
simulated WOFOST region-year yields. Nothing is simulated: it only reads files `run.py` already wrote.

    uv run python -m experiments.wofost_baseline.calibrate [--name eu_grid_dense]

For every country and forecast year T of the benchmark's walk-forward (the years of the uncalibrated baseline's test_preds), the history is every earlier region-year with a
simulated and an observed yield: the training years of `<name>_region_years.csv` (2005 up to the year before the first test year) and the earlier test years of the
uncalibrated baseline (`preds` = simulated, `targets` = observed). Per region: mean and std (population, ddof=0) of the observed and the simulated yields over its history;

    y_hat = mean_obs + (std_obs / std_sim) * (sim - mean_sim)

Fallback to the country-wide mean/std over all history rows if the region has fewer than 5 history years or std_sim < 0.1 (as lpjml_bc: min_location_years 5, min_std_mod 0.1);
mean_obs if std_sim is 0 or NaN; a row with no history at all gets no prediction. Writes the benchmark layout to
`<BASELINE_ROOT>/maize_<CC>_wofost_eos_calibrated_<name>/walk_forward/<year>/0/test_preds.csv`, scored like the models by cybench/runs/tabicl_wofost/summarize_exp.py.
"""

import argparse
import glob
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BASELINE_ROOT = "/projects/prjs1788/tnp-crop/cybench_output/wofost_baseline"
MIN_YEARS, MIN_STD_MOD = 5, 0.1


def moments(d: pd.DataFrame):
    return d["obs"].mean(), d["obs"].std(ddof=0), d["sim"].mean(), d["sim"].std(ddof=0)


def correct(sim: float, cal) -> float:
    mean_obs, std_obs, mean_sim, std_sim = cal
    if std_sim == 0 or np.isnan(std_sim):
        return float(mean_obs)
    return float((sim - mean_sim) / std_sim * std_obs + mean_obs)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="eu_grid_dense")
    a = p.parse_args()
    train = pd.read_csv(f"{HERE}/{a.name}_region_years.csv").rename(columns={"simulated": "sim", "reported": "obs"})
    rows, fallback = [], []
    for raw in sorted(glob.glob(f"{BASELINE_ROOT}/maize_*_wofost_eos_raw_{a.name}")):
        cc = os.path.basename(raw).split("_")[1]
        tests = {int(os.path.basename(os.path.dirname(os.path.dirname(f)))): pd.read_csv(f)
                 for f in glob.glob(f"{raw}/walk_forward/*/0/test_preds.csv")}
        base = train[train.country == cc][["adm_id", "year", "sim", "obs"]]
        for year in sorted(tests):
            earlier = [tests[y].rename(columns={"preds": "sim", "targets": "obs"})[["adm_id", "year", "sim", "obs"]] for y in tests if y < year]
            hist = pd.concat([base[base.year < year]] + earlier, ignore_index=True).drop_duplicates(["adm_id", "year"], keep="last").dropna()
            glob_cal = moments(hist)
            local = {adm: (moments(g), len(g)) for adm, g in hist.groupby("adm_id")}
            q = tests[year].copy()
            preds, used_global = [], 0
            for adm, sim in zip(q["adm_id"], q["preds"]):
                cal, n = local.get(adm, (None, 0))
                if cal is None or n < MIN_YEARS or cal[2] != cal[2] or cal[3] < MIN_STD_MOD:
                    cal, used_global = glob_cal, used_global + 1
                preds.append(correct(sim, cal))
            q["preds"] = preds
            q = q.dropna(subset=["preds"])    # no history at all (e.g. the first test year of a country without training years): no prediction, as for a missing LPJmL value
            out = f"{BASELINE_ROOT}/maize_{cc}_wofost_eos_calibrated_{a.name}/walk_forward/{year}/0"
            os.makedirs(out, exist_ok=True)
            q[["adm_id", "year", "targets", "preds"]].to_csv(f"{out}/test_preds.csv", index=False)
            fallback.append({"country": cc, "year": year, "rows": len(q), "country_wide_fallback": used_global, "history_rows": len(hist)})
    f = pd.DataFrame(fallback)
    f.to_csv(f"{HERE}/{a.name}_calibrated_fallback.csv", index=False)
    print(f"wrote {len(f)} country-years; rows predicted with the country-wide fallback: {f.country_wide_fallback.sum()} of {f.rows.sum()} ({100 * f.country_wide_fallback.sum() / f.rows.sum():.0f} %)")


if __name__ == "__main__":
    main()

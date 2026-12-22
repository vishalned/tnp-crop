"""Variance structure of the pretraining tables vs CY-Bench (no training): agronomic SCM (one table per country x replicate), WOFOST
(one table per country) and CY-Bench EU maize (one table per country; units = admin regions).

1. Year-to-year vs between-location variance: within = mean over locations of the variance over years of a location's yield;
   between = variance over locations of the locations' mean yields; ratio = within / between.
2. One shared weather response: a ridge regression per table of yield anomalies (yield minus the location's mean) on the weather
   features (also minus the location's mean, i.e. a within-location / fixed-effects fit), pooled across locations; R² on held-out
   years (5 folds grouped by year; ridge penalty chosen on the training folds).

Both are also given "detrended": a per-location linear trend in place of the location mean (CY-Bench yields have trends, the
simulations do not). Weather features = the CY-Bench meteo features (tmin, tmax, tavg, prec, rad, et0, cwb, gdd and their cumulative
versions, per time block); fpar and soil moisture are left out (model outputs in the simulations). Locations with < 8 years are left
out; harvest years 2005-2020; matured / harvested seasons with a yield only; WOFOST: jitter 0 only (the SCM table has one season per location-year).

CY-Bench features are built with the benchmark's own DataFactory (the same config as run_tabicl_wofost.sh), so this runs in the
CY-Bench environment with tnp-crop and CY-Bench on PYTHONPATH (scripts/slurm/run_agro_variance.sh):

    python -m experiments.agro_prior.variance_structure --scm /projects/prjs1788/tnp-crop/scm_agro_v1/scm_maize_daily.parquet \
        --out experiments/agro_prior/report
"""

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402

from nanotabicl.cybench_features import SOURCES, cybench_features, variable_of  # noqa: E402

ROOT = "/projects/prjs1788/tnp-crop"
BENCH = "/gpfs/home2/vnedungadi/AgML-CY-Bench-Modeling"
WOFOST = {"wofost_irrmap_tsum": f"{ROOT}/wofost_eu_grid_dense_irrmap_tsum/processed/wofost_maize_daily.parquet",
          "wofost_rainfed": f"{ROOT}/wofost_eu_grid_dense_omfix/processed/wofost_maize_daily.parquet"}
CYBENCH_YIELD = "/projects/prjs1788/CropBench/data/cybench/cybench-data/maize/{cc}/yield_maize_{cc}.csv"  # only to skip countries without data
CODES = {"Austria": "AT", "Belgium": "BE", "Bulgaria": "BG", "Croatia": "HR", "Czechia": "CZ", "Denmark": "DK",
         "France": "FR", "Germany": "DE", "Greece": "EL", "Hungary": "HU", "Italy": "IT", "Lithuania": "LT",
         "Netherlands": "NL", "Poland": "PL", "Portugal": "PT", "Romania": "RO", "Slovakia": "SK", "Slovenia": "SI",
         "Spain": "ES"}
WEATHER = {f"{v}_{s}" for v, stats in SOURCES["meteo"][2].items() for s in stats}  # tmin_min, prec_sum, prec_max, cum_gdd_max, ...
DAILY = ("tmin", "tmax", "tavg", "prec", "rad", "et0", "cwb", "fpar", "ssm", "rsm")  # all read (the feature builder needs them); only weather kept
YEARS = (2005, 2020)
MISSING = {}  # matured / harvested seasons without a yield, per table (left out)
MIN_YEARS = 8
COLORS = {"scm": "#257de0", "wofost_irrmap_tsum": "#f47230", "cybench": "#3d3d3d"}  # dataviz default slots 1-2 + ink
LABELS = {"scm": "agronomic SCM (one point per replicate)", "wofost_irrmap_tsum": "WOFOST (exp_8 table)", "cybench": "CY-Bench"}


def md(df):
    cols = [df.index.name or ""] + [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for i, row in df.iterrows():
        lines.append("| " + " | ".join([str(i)] + ["" if pd.isna(v) else f"{v:.3g}" if isinstance(v, float) else str(v)
                                               for v in row]) + " |")
    return "\n".join(lines)


def weather_features(path, keys):
    """CY-Bench weather features of the matured rows of a simulated table, batch-wise. keys: metadata columns to keep."""
    names = pq.read_schema(path).names
    meta = [c for c in ["crop", "year", "window_start", "sos_doy", "eos_doy", "latitude", "longitude", "awc", "bulk_density",
                        "jitter_index", "reached_maturity", "harvested", "yield_t_per_ha", *keys] if c in names]
    daily = [c for c in names if c.split("_d")[0] in DAILY and c.split("_d")[-1].isdigit()]
    out = []
    for batch in pq.ParquetFile(path).iter_batches(batch_size=20000, columns=list(dict.fromkeys(meta)) + daily):
        df = batch.to_pandas()
        ok = df["harvested"] if "harvested" in df else df["reached_maturity"]
        ok = ok.astype(bool) & df["year"].between(*YEARS) & (df["jitter_index"] == 0)
        missing = int((ok & df["yield_t_per_ha"].isna()).sum())
        MISSING[path] = MISSING.get(path, 0) + missing
        ok = ok & df["yield_t_per_ha"].notna()
        df = df[ok.to_numpy()]
        if df.empty:
            continue
        x, fnames = cybench_features(df, drop_sparse=False)
        sel = [i for i, n in enumerate(fnames) if variable_of(n) in WEATHER]
        f = pd.DataFrame(x[:, sel], columns=[fnames[i] for i in sel])
        m = df[[c for c in keys if c in df] + ["year", "yield_t_per_ha"]].reset_index(drop=True)
        out.append(pd.concat([m, f], axis=1))
    return pd.concat(out, ignore_index=True)


def cybench_table(code):
    """The benchmark's own feature table and target (DataFactory, like run_tabicl_wofost.sh) of one country."""
    from hydra import compose, initialize_config_dir

    from cybench.datasets.data_factory import DataFactory

    overrides = ["dataset/crop=maize", f"dataset.country={code}", "dataset.framework=pandas", "dataset/temporal=feature_design",
                 "dataset.temporal.season.end_of_sequence=eos", "dataset.exclude_features=[vpd,ndvi,drainage_class]",
                 "model=tabicl_wofost"]
    with initialize_config_dir(config_dir=f"{BENCH}/cybench/conf", version_base=None):
        cfg = compose("config", overrides=overrides)
    xy = DataFactory(cfg.dataset).build().xy
    x, y = xy() if callable(xy) else xy  # y: reported yield after the benchmark's quality filter
    feats = [c for c in x.columns if variable_of(c) in WEATHER]
    d = x[feats].join(y.rename(columns={y.columns[0]: "yield"})).reset_index()
    d = d.rename(columns={x.index.names[0]: "unit", x.index.names[1]: "year"})
    return d[d["year"].between(*YEARS)].rename(columns={"yield": "yield_t_per_ha"})


def detrend(d, by):
    """Per-unit residual of y on a linear year trend (column 'res')."""
    def one(u):
        b = np.polyfit(u["year"], u["yield_t_per_ha"], 1)
        return u["yield_t_per_ha"] - np.polyval(b, u["year"])
    return d.groupby(by, group_keys=False)[["year", "yield_t_per_ha"]].apply(one)


ALPHAS = np.logspace(-2, 6, 17)


def ridge_path(X, y, Xt):
    """Predictions on Xt of a ridge fit (X standardised on its own rows, intercept) for every alpha in ALPHAS: [len(Xt), alphas]."""
    mu, sd = X.mean(0), X.std(0)
    sd[sd == 0] = 1.0
    Z, Zt, ym = (X - mu) / sd, (Xt - mu) / sd, y.mean()
    U, sv, Vt = np.linalg.svd(Z, full_matrices=False)
    uty = U.T @ (y - ym)
    coefs = Vt.T @ ((sv / (sv ** 2 + ALPHAS[:, None]))[..., None] * uty[None, :, None])[..., 0].T  # [features, alphas]
    return ym + Zt @ coefs


def ridge_cv_r2(X, y, years):
    """R² on held-out years (5 folds grouped by year); the penalty is chosen on the training folds by an inner CV that is
    also grouped by year (all locations of a year share its weather, so row-wise leave-one-out would leak the year)."""
    pred = np.zeros_like(y)
    k = min(5, len(np.unique(years)))
    for tr, te in GroupKFold(n_splits=k).split(X, y, years):
        sse = np.zeros(len(ALPHAS))
        for itr, ite in GroupKFold(n_splits=min(5, len(np.unique(years[tr])))).split(X[tr], y[tr], years[tr]):
            p = ridge_path(X[tr][itr], y[tr][itr], X[tr][ite])
            sse += ((y[tr][ite][:, None] - p) ** 2).sum(0)
        pred[te] = ridge_path(X[tr], y[tr], X[te])[:, int(np.argmin(sse))]
    return 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def stats(d):
    """d: unit, year, yield_t_per_ha, weather feature columns. One table."""
    n = d.groupby("unit")["year"].transform("count")
    d = d[n >= MIN_YEARS].copy()
    if d["unit"].nunique() < 3:
        return None
    y = d["yield_t_per_ha"]
    loc_mean = d.groupby("unit")["yield_t_per_ha"].transform("mean")
    d["anom"] = y - loc_mean
    d["anom_dt"] = detrend(d, "unit")
    g = d.groupby("unit")
    within = g["yield_t_per_ha"].var(ddof=1).mean()
    within_dt = (g["anom_dt"].apply(lambda r: (r ** 2).sum()) / (g.size() - 2)).mean()
    between = g["yield_t_per_ha"].mean().var(ddof=1)
    feats = [c for c in d.columns if c not in ("unit", "year", "yield_t_per_ha", "anom", "anom_dt", "country", "rep")]
    X = d[feats]
    X = X.loc[:, X.isna().mean() <= 0.05]
    X = X - X.groupby(d["unit"]).transform("mean")  # within-location weather anomalies
    X = X.fillna(0.0).to_numpy(dtype=np.float64)
    years = d["year"].to_numpy()
    r2 = {t: ridge_cv_r2(X, d[t].to_numpy(dtype=np.float64), years) for t in ("anom", "anom_dt")}
    return {"locations": d["unit"].nunique(), "rows": len(d), "features": X.shape[1], "mean_yield": y.mean(),
            "within_var": within, "between_var": between, "ratio": within / between,
            "within_var_detrended": within_dt, "ratio_detrended": within_dt / between,
            "ridge_r2": r2["anom"], "ridge_r2_detrended": r2["anom_dt"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scm", required=True)
    parser.add_argument("--out", default="experiments/agro_prior/report")
    a = parser.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows = []

    scm = weather_features(a.scm, ["site_index", "base_country", "replicate"])
    scm = scm.rename(columns={"site_index": "unit", "base_country": "country", "replicate": "rep"})
    for (country, rep), d in scm.groupby(["country", "rep"]):
        s = stats(d)
        if s:
            rows.append({"source": "scm", "country": country, "replicate": rep, **s})
            print(rows[-1], flush=True)
    del scm
    for tag, path in WOFOST.items():
        w = weather_features(path, ["location_index", "country"]).rename(columns={"location_index": "unit"})
        for country, d in w.groupby("country"):
            s = stats(d)
            if s:
                rows.append({"source": tag, "country": country, **s})
                print(rows[-1], flush=True)
        del w
    for country, code in CODES.items():
        if not os.path.exists(CYBENCH_YIELD.format(cc=code)):
            continue
        try:
            s = stats(cybench_table(code))
        except Exception as err:  # a country the benchmark cannot build: report and go on
            print(f"CY-Bench {code}: {err!r}", flush=True)
            continue
        if s:
            rows.append({"source": "cybench", "country": country, **s})
            print(rows[-1], flush=True)

    print("matured/harvested seasons without a yield (left out):", MISSING, flush=True)
    res = pd.DataFrame(rows)
    res.round(4).to_csv(f"{a.out}/variance_structure.csv", index=False)
    per = res.groupby(["country", "source"])[["ratio", "ratio_detrended", "ridge_r2", "ridge_r2_detrended"]].mean().unstack("source")
    med = res.groupby(["source", "country"])[["ratio", "ratio_detrended", "ridge_r2", "ridge_r2_detrended", "within_var",
                                              "between_var"]].mean().groupby("source").median()
    with open(f"{a.out}/variance_structure.md", "w") as f:
        f.write("Median over countries (SCM: mean over its replicates first):\n\n" + md(med.round(3)) + "\n\n")
        for metric in ("ratio", "ratio_detrended", "ridge_r2", "ridge_r2_detrended"):
            f.write(f"{metric} per country:\n\n" + md(per[metric].round(3)) + "\n\n")
    print(open(f"{a.out}/variance_structure.md").read())

    countries = sorted(res.loc[res.source == "cybench", "country"].unique() if (res.source == "cybench").any()
                       else res.country.unique())
    fig, axes = plt.subplots(1, 2, figsize=(12, 0.32 * len(countries) + 1.6), sharey=True)
    for ax, metric, title, log in [(axes[0], "ratio", "within-location (year-to-year) / between-location variance", True),
                                   (axes[1], "ridge_r2", "R² of one shared ridge on weather (held-out years)", False)]:
        for i, c in enumerate(countries):
            ax.axhline(i, color="#eeeeee", lw=0.8, zorder=0)
        for k, (src, color) in enumerate(COLORS.items()):
            p = res[(res.source == src) & res.country.isin(countries)]
            yy = np.array([countries.index(c) for c in p.country]) + (k - 1) * 0.18
            ax.scatter(p[metric], yy, s=28 if src == "scm" else 40, color=color, edgecolor="white", linewidth=1,
                       label=LABELS[src], zorder=2)
        if log:
            ax.set_xscale("log")
        ax.set_title(title, fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_yticks(range(len(countries)), countries, fontsize=8)
    axes[0].invert_yaxis()
    axes[1].legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(f"{a.out}/variance_structure.png", dpi=150)
    print("wrote variance_structure.png")


if __name__ == "__main__":
    main()

"""Step 3 of experiments/agro_prior/SPEC.md: coverage of WOFOST by the SCM, yield variability vs CY-Bench, response
curves. Writes CSVs, markdown fragments and figures into --out (REPORT.md is written from them).

    uv run python -m experiments.agro_prior.step3 coverage    --scm <20-replicate SCM table> --out experiments/agro_prior/report
    uv run python -m experiments.agro_prior.step3 variability --scm /projects/prjs1788/tnp-crop/scm_agro_v1/scm_maize_daily.parquet --out ...
    uv run python -m experiments.agro_prior.step3 curves --out ...

coverage: on the SCM's locations, every matured WOFOST season (rain-fed omfix table and the final irrigation-map + TSUM
table) is placed among the SCM draws of the same location and sowing year (20 replicates = 20 worlds): yield rank, share
below / above all draws. Features: the non-weather CY-Bench features (fpar, ssm, rsm; weather features are identical by
construction) per location against the SCM's 1-99 % range over its draws at that location (all years and worlds).

variability: per country, CY-Bench reported yields (2005-2020 harvest years) vs the SCM table and the WOFOST tables:
mean, pooled CV over unit-years, interannual SD / CV of the national mean, median per-unit interannual CV after a linear
trend (CY-Bench units are admin regions, simulated units are single points, so point CVs are expected to be higher).
"""

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from experiments.agro_prior.smoke_check import md  # noqa: E402
from nanotabicl.cybench_features import cybench_features, variable_of  # noqa: E402

ROOT = "/projects/prjs1788/tnp-crop"
WOFOST = {"wofost_rainfed": f"{ROOT}/wofost_eu_grid_dense_omfix/processed/wofost_maize_daily.parquet",
          "wofost_irrmap_tsum": f"{ROOT}/wofost_eu_grid_dense_irrmap_tsum/processed/wofost_maize_daily.parquet"}
CYBENCH = "/projects/prjs1788/CropBench/data/cybench/cybench-data/maize/{cc}/yield_maize_{cc}.csv"
CODES = {"Austria": "AT", "Belgium": "BE", "Bulgaria": "BG", "Croatia": "HR", "Czechia": "CZ", "Denmark": "DK",
         "France": "FR", "Germany": "DE", "Greece": "EL", "Hungary": "HU", "Italy": "IT", "Lithuania": "LT",
         "Netherlands": "NL", "Poland": "PL", "Portugal": "PT", "Romania": "RO", "Slovakia": "SK", "Slovenia": "SI",
         "Spain": "ES"}
CROP_VARS = ("fpar_mean", "cum_fpar_max", "ssm_mean", "rsm_mean")
DAILY_VARS = ("tmin", "tmax", "tavg", "prec", "rad", "et0", "cwb", "fpar", "ssm", "rsm")
BLUE, ORANGE = "#257de0", "#f47230"  # validated default categorical slots 1-2 (dataviz palette)
META = ["location_index", "country", "crop", "year", "sowing_year", "jitter_index", "latitude", "longitude", "awc",
        "bulk_density", "sos_doy", "eos_doy", "window_start", "window_end", "reached_maturity", "yield_t_per_ha"]


def table_columns(path, extra=()):
    names = pq.read_schema(path).names
    daily = [c for c in names if c.split("_d")[0] in DAILY_VARS and c.split("_d")[-1].isdigit()]
    return [c for c in META + list(extra) if c in names] + daily


def crop_features(path, keep, extra=()):
    """Non-weather CY-Bench features of the rows of `path` whose location_index (or site_index) is in `keep`,
    batch-wise; returns (meta DataFrame, features DataFrame)."""
    cols = table_columns(path, extra)
    metas, feats = [], []
    for batch in pq.ParquetFile(path).iter_batches(batch_size=20000, columns=cols):
        df = batch.to_pandas()
        site = df["site_index"] if "site_index" in df else df["location_index"]
        harvested = df["harvested"] if "harvested" in df else df["reached_maturity"]
        df = df[site.isin(keep).to_numpy() & harvested.astype(bool).to_numpy()]
        if df.empty:
            continue
        x, names = cybench_features(df, drop_sparse=False)
        sel = [i for i, n in enumerate(names) if variable_of(n) in CROP_VARS]
        feats.append(pd.DataFrame(x[:, sel], columns=[names[i] for i in sel]))
        m = df[[c for c in df if "_d" not in c]].reset_index(drop=True)
        m["site"] = (m["site_index"] if "site_index" in m else m["location_index"]).to_numpy()
        metas.append(m)
    return pd.concat(metas, ignore_index=True), pd.concat(feats, ignore_index=True)


def coverage(scm_path, out):
    scm_meta = pd.read_parquet(scm_path, columns=["site_index", "base_country", "harvested"])
    sites = np.unique(scm_meta["site_index"])
    print(f"SCM coverage table: {len(scm_meta)} rows, {len(sites)} sites", flush=True)
    s_meta, s_feat = crop_features(scm_path, sites, extra=("site_index", "base_country", "harvested", "replicate"))
    s_meta["country"] = s_meta["base_country"]
    names = list(s_feat.columns)
    s = pd.concat([s_meta[["site", "sowing_year", "yield_t_per_ha"]], s_feat], axis=1)
    q_lo, q_hi = s.groupby("site")[names].quantile(0.01), s.groupby("site")[names].quantile(0.99)
    draws = s.groupby(["site", "sowing_year"])["yield_t_per_ha"].apply(np.sort)
    country = s_meta.groupby("site")["country"].first()
    summaries, feat_rows = [], []
    for tag, path in WOFOST.items():
        w_meta, w_feat = crop_features(path, sites)
        print(f"{tag}: {len(w_meta)} matured seasons on the SCM sites", flush=True)
        key = list(zip(w_meta["site"], w_meta["sowing_year"]))
        ranks, below, above = [], [], []
        for k, y in zip(key, w_meta["yield_t_per_ha"].to_numpy()):
            d = draws.get(k)
            if d is None or len(d) == 0:
                ranks.append(np.nan); below.append(np.nan); above.append(np.nan)
                continue
            ranks.append(np.searchsorted(d, y) / len(d)); below.append(y < d[0]); above.append(y > d[-1])
        r = pd.DataFrame({"country": w_meta["country"], "rank": ranks, "below": below, "above": above,
                          "yield": w_meta["yield_t_per_ha"]}).dropna()
        g = r.groupby("country")
        summ = pd.DataFrame({"n": g.size(), "wofost_yield": g["yield"].mean(),
                             "below_all_%": 100 * g["below"].mean(), "above_all_%": 100 * g["above"].mean(),
                             "inside_5_95_%": 100 * g["rank"].apply(lambda x: ((x >= 0.05) & (x <= 0.95)).mean()),
                             "median_rank": g["rank"].median()})
        summ.loc["all"] = [len(r), r["yield"].mean(), 100 * r["below"].mean(), 100 * r["above"].mean(),
                           100 * ((r["rank"] >= 0.05) & (r["rank"] <= 0.95)).mean(), r["rank"].median()]
        summ.insert(0, "table", tag)
        summaries.append(summ.round(2))
        lo, hi = q_lo.loc[w_meta["site"]].to_numpy(), q_hi.loc[w_meta["site"]].to_numpy()
        v = w_feat[names].to_numpy()
        valid = ~np.isnan(v) & ~np.isnan(lo)
        out_lo, out_hi = valid & (v < lo), valid & (v > hi)
        for var in CROP_VARS:
            cols = [i for i, n in enumerate(names) if variable_of(n) == var]
            for c in sorted(set(w_meta["country"])):
                m = (w_meta["country"] == c).to_numpy()
                n_valid = valid[m][:, cols].sum()
                feat_rows.append({"table": tag, "country": c, "variable": var,
                                  "below_1%_%": 100 * out_lo[m][:, cols].sum() / max(n_valid, 1),
                                  "above_99%_%": 100 * out_hi[m][:, cols].sum() / max(n_valid, 1)})
        worst = pd.DataFrame({"feature": names, "below_%": 100 * out_lo.sum(0) / np.maximum(valid.sum(0), 1),
                              "above_%": 100 * out_hi.sum(0) / np.maximum(valid.sum(0), 1)})
        worst["outside_%"] = worst["below_%"] + worst["above_%"]
        worst.sort_values("outside_%", ascending=False).round(1).to_csv(f"{out}/coverage_features_{tag}.csv", index=False)
    summ = pd.concat(summaries)
    summ.to_csv(f"{out}/coverage_yield.csv")
    feat = pd.DataFrame(feat_rows).round(1)
    feat.to_csv(f"{out}/coverage_features.csv", index=False)
    piv = feat.assign(out=feat["below_1%_%"] + feat["above_99%_%"]).pivot_table(index="country", columns=["table", "variable"], values="out")
    with open(f"{out}/coverage.md", "w") as f:
        f.write("## Yield: WOFOST season among the 20 SCM draws of the same location and sowing year\n\n")
        f.write(md(summ) + "\n\n## Crop features: % of WOFOST values outside the SCM's 1-99 % range at the same location\n\n")
        piv.columns = [f"{a}:{b}" for a, b in piv.columns]
        f.write(md(piv.round(1)) + "\n")
    print(open(f"{out}/coverage.md").read())


def cybench_yields(code):
    if not os.path.exists(CYBENCH.format(cc=code)):  # no CY-Bench maize data (SI)
        return pd.DataFrame(columns=["unit", "year", "yield"])
    df = pd.read_csv(CYBENCH.format(cc=code))
    df = df[(df["harvest_year"] >= 2005) & (df["harvest_year"] <= 2020)].dropna(subset=["yield"])
    return pd.DataFrame({"unit": df["adm_id"], "year": df["harvest_year"], "yield": df["yield"]})


def variability_stats(d):
    """d: unit, year, yield (one value per unit-year), optionally 'rep' (independent worlds, averaged)."""
    out = []
    for _, x in (d.groupby("rep") if "rep" in d else [(0, d)]):
        nat = x.groupby("year")["yield"].mean()
        cvs = []
        for _, u in x.groupby("unit"):
            if len(u) >= 8 and u["yield"].mean() > 0:
                res = u["yield"] - np.polyval(np.polyfit(u["year"], u["yield"], 1), u["year"])
                cvs.append(res.std(ddof=1) / u["yield"].mean())
        out.append({"mean": x["yield"].mean(), "cv_pooled": x["yield"].std() / x["yield"].mean(),
                    "sd_national": nat.std(ddof=1), "cv_national": nat.std(ddof=1) / nat.mean(),
                    "cv_unit_detrended_med": np.median(cvs) if cvs else np.nan, "units": x["unit"].nunique()})
    return pd.DataFrame(out).mean()


def variability(scm_path, out):
    scm = pd.read_parquet(scm_path, columns=["site_index", "base_country", "replicate", "year", "harvested", "yield_t_per_ha"])
    scm = scm[scm["harvested"].astype(bool)]
    scm = scm.rename(columns={"site_index": "unit", "yield_t_per_ha": "yield", "replicate": "rep", "base_country": "country"})
    sims = {"scm": scm}
    for tag, path in WOFOST.items():
        w = pd.read_parquet(path, columns=["location_index", "country", "year", "reached_maturity", "yield_t_per_ha"])
        w = w[w["reached_maturity"].astype(bool)]
        sims[tag] = (w.groupby(["country", "location_index", "year"])["yield_t_per_ha"].mean().reset_index()
                     .rename(columns={"location_index": "unit", "yield_t_per_ha": "yield"}))
    rows = []
    for country, code in CODES.items():
        cb = cybench_yields(code)
        if cb.empty:
            continue
        rows.append({"country": country, "source": "cybench", **variability_stats(cb)})
        for tag, d in sims.items():
            x = d[d["country"] == country]
            x = x.groupby(["rep", "unit", "year"] if "rep" in x else ["unit", "year"])["yield"].mean().reset_index()
            if len(x):
                rows.append({"country": country, "source": tag, **variability_stats(x)})
    res = pd.DataFrame(rows)
    res.round(3).to_csv(f"{out}/variability.csv", index=False)
    wide = res.pivot(index="country", columns="source", values=["cv_national", "cv_unit_detrended_med", "mean"]).round(2)
    wide.columns = [f"{a}:{b}" for a, b in wide.columns]
    with open(f"{out}/variability.md", "w") as f:
        f.write("CY-Bench yields are reported (fresh, standard moisture), simulated yields are dry matter t/ha; CVs are unitless.\n\n")
        f.write(md(wide) + "\n")
    print(open(f"{out}/variability.md").read())
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    for ax, metric, title in [(axes[0], "cv_national", "interannual CV of the national mean"),
                              (axes[1], "cv_unit_detrended_med", "median per-unit interannual CV (detrended)")]:
        p = res.pivot(index="country", columns="source", values=metric)
        lim = np.nanmax(p.to_numpy()) * 1.08
        ax.plot([0, lim], [0, lim], color="#bbbbbb", lw=1, zorder=0)
        for src, color, label in [("scm", BLUE, "agronomic SCM"), ("wofost_rainfed", ORANGE, "WOFOST rain-fed")]:
            ax.scatter(p["cybench"], p[src], s=40, color=color, edgecolor="white", linewidth=1.5, label=label, zorder=2)
        for c, row in p.iterrows():
            ax.annotate(CODES[c], (row["cybench"], row["scm"]), fontsize=7, color="#444444", xytext=(3, 2), textcoords="offset points")
        ax.set(xlim=(0, lim), ylim=(0, lim), xlabel="CY-Bench (reported)", ylabel="simulated", title=title)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{out}/variability.png", dpi=150)


def curves(out):
    from src.data_pipeline.scm import prior_scm as scm
    from src.data_pipeline.scm.synthetic import run, weather
    V = scm.V
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.5))
    t = lambda r: r["yield"] / 1000  # noqa: E731

    # (a) a 40-day dry spell, by its centre relative to flowering
    wx = weather(rain_cm=0.35)
    p = scm.median_params(1)
    base = run(wx, p)
    f = int(base["flower_t"][0])
    shifts = np.arange(-80, 81, 10)
    ys = []
    for s in shifts:
        w = wx.copy(); w[0, f + s - 20:f + s + 20, V["RAIN"]] = 0.0; ys.append(t(run(w, p))[0])
    ax = axes[0, 0]
    ax.plot(shifts, ys, color=BLUE, lw=2, marker="o", ms=5)
    ax.axhline(t(base)[0], color="#999999", lw=1, ls="--")
    ax.set(xlabel="centre of a 40-day dry spell, days from flowering", ylabel="yield (t DM/ha)", title="(a) drought timing")

    # (b) TMAX +dT for 14 days around flowering, with and without water stress
    ax = axes[0, 1]
    for rain, color, label in [(0.35, BLUE, "wet"), (0.12, ORANGE, "dry")]:
        wx = weather(rain_cm=rain); f = int(run(wx, p)["flower_t"][0]); ys = []
        dts = np.arange(0, 15, 1.5)
        for dt in dts:
            w = wx.copy(); w[0, f - 7:f + 7, V["TMAX"]] += dt; ys.append(t(run(w, p))[0])
        ax.plot(dts, ys, color=color, lw=2, marker="o", ms=5, label=label)
    ax.set(xlabel="TMAX increase for 14 days around flowering (°C)", ylabel="yield (t DM/ha)", title="(b) heat at flowering")
    ax.legend(frameon=False, fontsize=8)

    # (c) cultivar length in a long and a short season, rain-fed and irrigated
    ax = axes[1, 0]
    tsums = np.arange(900, 2301, 100.0)
    for (mean, amp), ls, season in [((15.0, 11.0), "-", "long season"), ((9.0, 10.0), ":", "short season")]:
        wx = weather(mean=mean, amplitude=amp, rain_cm=0.3)
        for irr, color in [(False, ORANGE), (True, BLUE)]:
            q = scm.median_params(len(tsums), tsum_tot=tsums, w_cap=1e6)
            ax.plot(tsums, t(run(wx, q, irrigate=irr)), color=color, ls=ls, lw=2,
                    label=f"{season}, {'irrigated' if irr else 'rain-fed'}")
    ax.set(xlabel="cultivar TSUM_tot (°C·d, own Tb)", ylabel="yield (t DM/ha)", title="(c) cultivar length")
    ax.legend(frameon=False, fontsize=7)

    # (d) rain scale, rain-fed vs irrigated
    ax = axes[1, 1]
    scales = np.linspace(0.2, 2.0, 10)
    for irr, color, label in [(False, ORANGE, "rain-fed"), (True, BLUE, "irrigated (W_cap 475 mm)")]:
        ax.plot(scales, [t(run(weather(rain_cm=0.25 * s), p, irrigate=irr, fill=0.5))[0] for s in scales],
                color=color, lw=2, marker="o", ms=5, label=label)
    ax.set(xlabel="rain (x 0.83 mm/day)", ylabel="yield (t DM/ha)", title="(d) water supply")
    ax.legend(frameon=False, fontsize=8)
    for ax in axes.ravel():
        ax.spines[["top", "right"]].set_visible(False); ax.set_ylim(bottom=0)
    fig.suptitle("Agronomic SCM response curves (median world, synthetic weather, sown 20 April)", fontsize=10)
    fig.tight_layout()
    fig.savefig(f"{out}/response_curves.png", dpi=150)
    print("wrote response_curves.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["coverage", "variability", "curves"])
    parser.add_argument("--scm")
    parser.add_argument("--out", default="experiments/agro_prior/report")
    a = parser.parse_args()
    os.makedirs(a.out, exist_ok=True)
    {"coverage": lambda: coverage(a.scm, a.out), "variability": lambda: variability(a.scm, a.out),
     "curves": lambda: curves(a.out)}[a.step]()


if __name__ == "__main__":
    main()

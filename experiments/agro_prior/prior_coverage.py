"""Coverage of real tables by the v2 agronomic SCM prior (regional worlds; no training).

Every v2 world is one training table (its sites x years, after spatial aggregation), scored with
`variance_structure.stats` (within/between variance ratio, pooled-ridge R² on held-out years) as generated and after the
training-time yield noise (`nanotabicl.transforms.yield_noise`, the same draw as the YieldNoise transform, seeded per world).

Reference points, placed in the prior's distribution (percentile = share of prior tables <= the value):
- CY-Bench EU maize per country (admin regions): raw and detrended per region (compared with the prior's detrended values);
- CY-Bench subsampled to 10 regions (5 draws per country with more than 10 regions);
- WOFOST exp_8 table per country at its own size, and subsampled to the country's number of CY-Bench regions (5 draws).
CY-Bench statistics are coverage checks only: real tables should fall inside the prior's range, not at its centre.

    python -m experiments.agro_prior.prior_coverage --scm /projects/prjs1788/tnp-crop/scm_agro_v2/scm_maize_daily.parquet \
        --out experiments/agro_prior/report      # CY-Bench env (scripts/slurm/run_agro_variance.sh with SCRIPT=prior_coverage)
"""

import argparse
import os
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from experiments.agro_prior import variance_structure as vs  # noqa: E402
from nanotabicl.transforms import yield_noise  # noqa: E402

SUBSAMPLE_UNITS = 10
DRAWS = 5
METRICS = {"ratio": "within / between variance", "ridge_r2": "pooled-ridge R² (held-out years)"}
REFS = [  # (source tag, label, colour, marker)
    ("cybench", "CY-Bench, admin regions", "#3d3d3d", "o"),
    ("cybench_detrended", "CY-Bench, detrended per region", "#3d3d3d", "s"),
    ("cybench_sub10", f"CY-Bench, {SUBSAMPLE_UNITS} regions", "#8a8a8a", "o"),
    ("wofost", "WOFOST exp_8, own size", "#f47230", "o"),
    ("wofost_sub", "WOFOST exp_8, CY-Bench size", "#f9a66f", "o"),
]
PRIOR, PRIOR_CLEAN = "#257de0", "#9cc3ee"


def table_frame(d, feats):
    return d[["unit", "year", "yield_t_per_ha"] + feats]


def prior_tables(path, seed=0):
    keys = ["location_index", "country", "base_country", "scm_k", "scm_s", "scm_world_uid"]
    df = vs.weather_features(path, keys).rename(columns={"location_index": "unit"})
    feats = [c for c in df.columns if vs.variable_of(c) in vs.WEATHER]
    rows = []
    for name, d in df.groupby("country"):
        uid = int(d["scm_world_uid"].iloc[0])
        base = {"world": name, "country": d["base_country"].iloc[0], "k": int(d["scm_k"].iloc[0]), "s": float(d["scm_s"].iloc[0])}
        clean = vs.stats(table_frame(d, feats))
        if clean is None:
            continue
        noisy_y, lam = yield_noise(d["yield_t_per_ha"].to_numpy(np.float64), np.random.default_rng([seed, uid]))
        noisy = vs.stats(table_frame(d.assign(yield_t_per_ha=noisy_y), feats))
        rows.append({**base, "lam": lam, **{f"{k}_clean": v for k, v in clean.items()}, **noisy})
    return pd.DataFrame(rows)


def subsample(d, n_units, rng):
    units = d["unit"].unique()
    keep = rng.choice(units, size=min(n_units, len(units)), replace=False)
    return d[d["unit"].isin(keep)]


def references(seed=0):
    rows, sizes = [], {}
    rng = np.random.default_rng(seed)
    for country, code in vs.CODES.items():
        if not os.path.exists(vs.CYBENCH_YIELD.format(cc=code)):
            continue
        try:
            d = vs.cybench_table(code)
        except Exception as err:  # noqa: BLE001
            print(f"CY-Bench {code}: {err!r}", flush=True)
            continue
        s = vs.stats(d)
        if s is None:
            continue
        sizes[country] = s["locations"]
        rows.append({"source": "cybench", "country": country, "ratio": s["ratio"], "ridge_r2": s["ridge_r2"], "locations": s["locations"]})
        rows.append({"source": "cybench_detrended", "country": country, "ratio": s["ratio_detrended"],
                     "ridge_r2": s["ridge_r2_detrended"], "locations": s["locations"]})
        if d["unit"].nunique() > SUBSAMPLE_UNITS:
            for i in range(DRAWS):
                t = vs.stats(subsample(d, SUBSAMPLE_UNITS, rng))
                if t:
                    rows.append({"source": "cybench_sub10", "country": country, "draw": i, "ratio": t["ratio"],
                                 "ridge_r2": t["ridge_r2"], "locations": t["locations"]})
        print(rows[-1], flush=True)
    w = vs.weather_features(vs.WOFOST["wofost_irrmap_tsum"], ["location_index", "country"]).rename(columns={"location_index": "unit"})
    for country, d in w.groupby("country"):
        s = vs.stats(d.drop(columns="country"))
        if s is None:
            continue
        rows.append({"source": "wofost", "country": country, "ratio": s["ratio"], "ridge_r2": s["ridge_r2"], "locations": s["locations"]})
        if country in sizes:
            for i in range(DRAWS):
                t = vs.stats(subsample(d.drop(columns="country"), sizes[country], rng))
                if t:
                    rows.append({"source": "wofost_sub", "country": country, "draw": i, "ratio": t["ratio"], "ridge_r2": t["ridge_r2"],
                                 "locations": t["locations"]})
        print(rows[-1], flush=True)
    return pd.DataFrame(rows)


def percentiles(prior, refs):
    out = refs.copy()
    for m in METRICS:
        for i, r in out.iterrows():
            col = f"{m}_detrended" if r["source"] == "cybench_detrended" and m == "ratio" else (
                "ridge_r2_detrended" if r["source"] == "cybench_detrended" else m)
            dist = prior[col].dropna().to_numpy()
            out.at[i, f"{m}_pct"] = 100.0 * (dist <= r[m]).mean()
    return out


def plot(prior, refs, path):
    fig = plt.figure(figsize=(13, 11))
    gs = fig.add_gridspec(4, 2, height_ratios=[2.2, 1.6, 0.55, 2.2], hspace=0.08)
    for j, (m, title) in enumerate(METRICS.items()):
        log = m == "ratio"
        vals = prior[m].dropna()
        lo, hi = (np.log10(vals.min()), np.log10(vals.max())) if log else (vals.min(), vals.max())
        ref_vals = refs[m].dropna()
        lo = min(lo, np.log10(ref_vals.min()) if log else ref_vals.min())
        hi = max(hi, np.log10(ref_vals.max()) if log else ref_vals.max())
        bins = np.logspace(lo, hi, 50) if log else np.linspace(lo, hi, 50)
        ax = fig.add_subplot(gs[0, j])
        ax.hist(vals, bins=bins, color=PRIOR, alpha=0.85, label=f"prior tables, with yield noise (n={len(vals)})")
        ax.hist(prior[f"{m}_clean"].dropna(), bins=bins, histtype="step", color=PRIOR_CLEAN, lw=1.5, label="prior tables, noise-free")
        q5, q95 = np.percentile(vals, [5, 95])
        for q in (q5, q95):
            ax.axvline(q, color="#555555", lw=0.8, ls="--")
        ax.set_title(title, fontsize=10)
        ax.set_xscale("log" if log else "linear")
        ax.tick_params(labelbottom=False)
        ax.spines[["top", "right"]].set_visible(False)
        if j == 0:
            ax.legend(frameon=False, fontsize=8, loc="upper right")
        strip = fig.add_subplot(gs[1, j], sharex=ax)
        for i, (src, label, color, marker) in enumerate(REFS):
            r = refs[refs.source == src]
            y = -i + np.random.default_rng(i).uniform(-0.18, 0.18, len(r))
            strip.scatter(r[m], y, s=18, color=color, marker=marker, edgecolor="white", linewidth=0.6, zorder=2)
        for q in (q5, q95):
            strip.axvline(q, color="#555555", lw=0.8, ls="--")
        strip.set_yticks([-i for i in range(len(REFS))], [r[1] for r in REFS] if j == 0 else [""] * len(REFS), fontsize=8)
        strip.set_ylim(-len(REFS) + 0.5, 0.5)
        strip.spines[["top", "right"]].set_visible(False)
        strip.set_xlabel(f"{title} (dashed: prior 5 % / 95 %)", fontsize=9)
    ax = fig.add_subplot(gs[3, 0])
    sc = ax.scatter(prior["s"], prior["ratio"], c=np.log(prior["k"]), cmap="viridis", s=6, alpha=0.7)
    ax.set_xscale("log"), ax.set_yscale("log")
    ax.set_xlabel("hierarchy spread s"), ax.set_ylabel("within / between (with noise)")
    cb = fig.colorbar(sc, ax=ax, pad=0.01)
    cb.set_ticks(np.log([1, 3, 10, 30]), labels=["1", "3", "10", "30"])
    cb.set_label("k points per row", fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    ax = fig.add_subplot(gs[3, 1])
    noisy = prior["lam"] > 0
    ax.scatter(prior.loc[noisy, "lam"], prior.loc[noisy, "ridge_r2"], s=6, alpha=0.6, color=PRIOR, label="noisy tables")
    ax.scatter(np.full((~noisy).sum(), 0.012), prior.loc[~noisy, "ridge_r2"], s=6, alpha=0.6, color=PRIOR_CLEAN, label="noise-free (25 %)")
    ax.set_xscale("log"), ax.set_xlabel("yield noise lam (sigma / sd(y))"), ax.set_ylabel("pooled-ridge R²")
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.subplots_adjust(left=0.17, right=0.97, top=0.96, bottom=0.06)
    fig.savefig(path, dpi=150)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scm")
    parser.add_argument("--out", default="experiments/agro_prior/report")
    parser.add_argument("--replot", action="store_true", help="only redraw the figure from the CSVs in --out")
    a = parser.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.replot:
        plot(pd.read_csv(f"{a.out}/prior_coverage_tables.csv"), pd.read_csv(f"{a.out}/prior_coverage_refs.csv"), f"{a.out}/prior_coverage.png")
        return
    t0 = time.time()
    prior = prior_tables(a.scm)
    prior.round(4).to_csv(f"{a.out}/prior_coverage_tables.csv", index=False)
    print(f"{len(prior)} prior tables scored in {time.time() - t0:.0f} s", flush=True)
    refs = percentiles(prior, references())
    refs.round(4).to_csv(f"{a.out}/prior_coverage_refs.csv", index=False)
    q = prior[["ratio", "ratio_clean", "ridge_r2", "ridge_r2_clean", "ratio_detrended", "ridge_r2_detrended"]].quantile(
        [0.05, 0.25, 0.5, 0.75, 0.95]).T
    q.columns = [f"q{int(100 * c)}" for c in q.columns]
    summ = refs.groupby("source").agg(n=("country", "size"), ratio_median=("ratio", "median"), ratio_pct_median=("ratio_pct", "median"),
                                      ratio_outside=("ratio_pct", lambda p: int(((p < 5) | (p > 95)).sum())),
                                      r2_median=("ridge_r2", "median"), r2_pct_median=("ridge_r2_pct", "median"),
                                      r2_outside=("ridge_r2_pct", lambda p: int(((p < 5) | (p > 95)).sum())))
    outside = refs[(refs.ratio_pct < 5) | (refs.ratio_pct > 95) | (refs.ridge_r2_pct < 5) | (refs.ridge_r2_pct > 95)]
    outside = outside[outside.source.isin(["cybench", "cybench_detrended", "wofost"])]
    with open(f"{a.out}/prior_coverage.md", "w") as f:
        f.write(f"{len(prior)} prior tables (regional worlds, {a.scm}). Quantiles over the tables:\n\n" + vs.md(q.round(3)) + "\n\n")
        f.write("Reference points (percentile in the prior's distribution with yield noise; outside = below 5 % or above 95 %):\n\n"
                + vs.md(summ.round(3)) + "\n\n")
        f.write("Single countries outside 5-95 % (CY-Bench raw / detrended, WOFOST own size):\n\n"
                + vs.md(outside.set_index("country")[["source", "ratio", "ratio_pct", "ridge_r2", "ridge_r2_pct", "locations"]].round(3))
                + "\n")
    print(open(f"{a.out}/prior_coverage.md").read())
    plot(prior, refs, f"{a.out}/prior_coverage.png")
    print(f"wrote prior_coverage.png; total {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()

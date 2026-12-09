"""Statistical tests behind rq1a ("Ours gives the largest NRMSE reduction ..."): paired bootstrap and Wilcoxon signed-rank tests.

    uv run python -m experiments.paper_figures_v2.stats_rq1a [--b 10000] [--seed 0]     (SLURM: scripts/slurm/run_stats_rq1a.sh)

Statistic = the bar of rq1a: R_m = 100 * (1 - M_m / M_ref), M_m = mean over the 18 countries (and over the seeds) of the country's pooled NRMSE
(RMSE / mean |observed|, over all walk-forward test rows, as the benchmark), M_ref = the same mean for the average-yield baseline (CY-Bench dashboard; no
region-year predictions exist for it, so it is a fixed scale here: its own sampling noise is not part of the intervals).
A difference R_ours - R_X = 100 * (M_X - M_ours) / M_ref, in "points of NRMSE reduction" (> 0: ours is better).

Tests (everything reads the saved walk-forward predictions `test_preds.csv`; nothing is retrained, the predictions keep their forecast order):

1. Paired bootstrap, year blocks. Per country the test years are resampled with replacement (all regions of a year stay together; the same years for every model),
   the country's pooled NRMSE is recomputed per seed, averaged over seeds and countries; B replicates. 95 % interval = 2.5-97.5 percentiles.
2. Paired bootstrap over countries: the 18 per-country differences (point estimates) are resampled with replacement.
3. Wilcoxon signed-rank test (two-sided, exact) on the 18 per-country NRMSE differences (X minus ours, seed-averaged), plus the number of countries where ours is better.
   Holm correction: over the 2 planned comparisons (default TabICL, LightGBM) and, as a second column, over all comparisons made.

Models with predictions: ours (final, 3 pretraining seeds), default TabICL, LightGBM, random forest, LSTM, transformer (3 refits each), calibrated WOFOST.
Comparisons with a model use the rows both have (for each country). Output: figures/stats_rq1a*.{png,pdf,csv,md,tex}.
"""

import argparse
import glob
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from experiments.paper_figures_v2 import make_figures as M

CO = "/projects/prjs1788/tnp-crop/cybench_output"
OUT = os.path.join(M.HERE, "figures")
RUNS = {                 # key -> list of run folders (one per seed) for a country code
    "final": lambda c: [f"{CO}/exp_8_irrigation_map_tsum/maize_{c}_tabicl_wofost_eos_wofost_seed{s}" for s in range(3)],
    "tabicl_default": lambda c: [f"{CO}/exp_1_eu_grid_dense_omfix/maize_{c}_tabicl_eos_tabicl_default_single"],
    "lightgbm": lambda c: [f"{CO}/exp_10_supervised_baselines/maize_{c}_lightgbm_eos_tuned"],
    "random_forest": lambda c: [f"{CO}/exp_10_supervised_baselines/maize_{c}_random_forest_eos_tuned"],
    "lstm": lambda c: [f"{CO}/exp_10_supervised_baselines/maize_{c}_lstm_lf_eos_tuned"],
    "transformer": lambda c: [f"{CO}/exp_10_supervised_baselines/maize_{c}_transformer_lf_eos_tuned"],
    "wofost_calibrated": lambda c: [f"{CO}/wofost_baseline/maize_{c}_wofost_eos_calibrated_omfix"],
}
PRIMARY = ["tabicl_default", "lightgbm"]
EXPLORATORY = ["random_forest", "lstm", "transformer", "wofost_calibrated"]


def load_run(folder: str) -> list:
    """one DataFrame (index adm_id, year; columns targets, preds) per repetition dir under walk_forward/<year>/<rep>/."""
    reps = {}
    for f in glob.glob(f"{folder}/walk_forward/*/*/test_preds.csv"):
        rep = os.path.basename(os.path.dirname(f))
        reps.setdefault(rep, []).append(pd.read_csv(f, usecols=["adm_id", "year", "targets", "preds"]))
    return [pd.concat(v).set_index(["adm_id", "year"]).sort_index() for _, v in sorted(reps.items())]


def load_model(key: str, cc: str) -> list:
    out = []
    for folder in RUNS[key](cc):
        out += load_run(folder)
    if not out:
        raise FileNotFoundError(f"no predictions for {key} {cc}")
    return out


def year_sums(preds: list, idx: pd.MultiIndex, years: np.ndarray) -> np.ndarray:
    """squared-error sum per (seed, year) over the rows `idx`: [seeds, years]."""
    out = []
    for df in preds:
        d = df.loc[idx]
        e2 = ((d["preds"].astype(float) - d["targets"].astype(float)) ** 2).groupby(level="year").sum()
        out.append(e2.reindex(years).fillna(0.0).to_numpy(float))
    return np.array(out)


def nrmse_b(W: np.ndarray, sse: np.ndarray, n: np.ndarray, a: np.ndarray) -> np.ndarray:
    """pooled NRMSE per replicate and seed: W [B, years] resampling counts, sse [seeds, years]; n, a per year (rows, sum |observed|). -> [B, seeds]"""
    rows = W @ n
    return np.sqrt((W @ sse.T) / rows[:, None]) / ((W @ a) / rows)[:, None]


def country_arrays(a_key: str, x_key: str, cc: str, W_years: np.ndarray):
    """per-year sums for a model pair on their common rows: (sse_A, sse_X, n, absy)."""
    pa, px = load_model(a_key, cc), load_model(x_key, cc)
    idx = pa[0].index
    for d in pa + px:
        idx = idx.intersection(d.index)
    years = W_years
    tgt = pa[0].loc[idx, "targets"]
    n = tgt.groupby(level="year").size().reindex(years).fillna(0).to_numpy(float)
    a = tgt.abs().groupby(level="year").sum().reindex(years).fillna(0).to_numpy(float)
    return year_sums(pa, idx, years), year_sums(px, idx, years), n, a, len(idx)


def holm(p: np.ndarray) -> np.ndarray:
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj


def ci(x: np.ndarray) -> tuple:
    """2.5-97.5 percentiles; a replicate in which a country's resampled years hold no rows of a model (e.g. calibrated WOFOST has no DE 2021) is NaN and left out."""
    return tuple(np.nanpercentile(x, [2.5, 97.5]))


def main(B: int, seed: int):
    cfg, runs = M.load()
    countries = cfg["countries_eu"]
    ref = runs[(runs.experiment == "cybench_dashboard") & (runs.setting == "average_yield:dashboard")].set_index("country").nrmse.reindex(countries)
    m_ref = float(ref.mean())
    print(f"M_ref (average yield, dashboard, mean over {len(countries)} countries) = {m_ref:.4f}", flush=True)

    rng = np.random.default_rng(seed)
    years = {c: np.array(sorted(load_model("final", c)[0].index.get_level_values("year").unique())) for c in countries}
    W = {c: rng.multinomial(len(years[c]), np.ones(len(years[c])) / len(years[c]), size=B).astype(float) for c in countries}   # the same resamples for every model

    # ---------- bars: every model on its own rows (reproduces rq1a), with year-block bootstrap intervals
    bar_rows, nrmse_point = [], {}
    models_all = ["final"] + PRIMARY + EXPLORATORY
    for key in models_all:
        per_b = np.zeros(B)
        per_pt = []
        seed_pt = None
        for c in countries:
            preds = load_model(key, c)
            idx = preds[0].index
            tgt = preds[0]["targets"]
            n = tgt.groupby(level="year").size().reindex(years[c]).fillna(0).to_numpy(float)
            a = tgt.abs().groupby(level="year").sum().reindex(years[c]).fillna(0).to_numpy(float)
            sse = year_sums(preds, idx, years[c])
            per_b += nrmse_b(W[c], sse, n, a).mean(axis=1) / len(countries)
            pt = nrmse_b(np.ones((1, len(years[c]))), sse, n, a)[0]           # per seed
            seed_pt = pt if seed_pt is None else seed_pt + pt
            per_pt.append(pt.mean())
            nrmse_point[(key, c)] = pt.mean()
        seed_pt = seed_pt / len(countries)                                    # per-seed mean NRMSE over countries
        red_b = 100 * (1 - per_b / m_ref)
        red_pt = 100 * (1 - seed_pt / m_ref)
        lo, hi = ci(red_b)
        bar_rows.append({"model": key, "label": cfg["models"][key]["label"].replace("\n", " ").replace("- ", ""), "reduction_pct": red_pt.mean(),
                         "std_over_seeds": red_pt.std(ddof=1) if len(red_pt) > 1 else np.nan, "ci_low": lo, "ci_high": hi, "n_seeds": len(red_pt)})
        print(f"  {key:18s} reduction {red_pt.mean():6.2f} %  95% CI [{lo:6.2f}, {hi:6.2f}]  (seeds: {len(red_pt)})", flush=True)
    bars = pd.DataFrame(bar_rows)
    bars.to_csv(f"{OUT}/stats_rq1a_models.csv", index=False)
    published = pd.read_csv(f"{OUT}/rq1a.csv").set_index("model").nrmse_reduction_pct
    chk = bars.set_index("model").reduction_pct.sub(published, fill_value=np.nan).dropna()
    print("check against rq1a.csv (difference in points):", chk.round(3).to_dict(), flush=True)

    # ---------- paired comparisons: ours vs X
    comp = []
    per_country = []
    for x in PRIMARY + EXPLORATORY:
        d_b = np.zeros(B)
        rel_b_ours = np.zeros(B)
        rel_b_x = np.zeros(B)
        d_c, n_rows = {}, {}
        for c in countries:
            sa, sx, n, a, nr = country_arrays("final", x, c, years[c])
            na_b = nrmse_b(W[c], sa, n, a).mean(axis=1)
            nx_b = nrmse_b(W[c], sx, n, a).mean(axis=1)
            d_b += (nx_b - na_b) / len(countries)
            rel_b_ours += na_b / len(countries)
            rel_b_x += nx_b / len(countries)
            ones = np.ones((1, len(years[c])))
            d_c[c] = float(nrmse_b(ones, sx, n, a).mean() - nrmse_b(ones, sa, n, a).mean())
            n_rows[c] = nr
            per_country.append({"vs": x, "country": c, "nrmse_ours": float(nrmse_b(ones, sa, n, a).mean()), "nrmse_other": float(nrmse_b(ones, sx, n, a).mean()),
                                "diff_other_minus_ours": d_c[c], "rows": nr})
        d = np.array([d_c[c] for c in countries])
        pts = 100 * d.mean() / m_ref
        pts_b = 100 * d_b / m_ref
        lo, hi = ci(pts_b)
        boot_c = 100 * d[rng.integers(0, len(d), size=(B, len(d)))].mean(axis=1) / m_ref        # resample the countries
        clo, chi = ci(boot_c)
        m_a = np.mean([r["nrmse_ours"] for r in per_country if r["vs"] == x])
        m_x = np.mean([r["nrmse_other"] for r in per_country if r["vs"] == x])
        rel_pt = 100 * (1 - m_a / m_x)
        rlo, rhi = ci(100 * (1 - rel_b_ours / rel_b_x))
        try:
            p = float(wilcoxon(d, alternative="two-sided", method="auto").pvalue)
        except ValueError:
            p = float("nan")
        comp.append({"vs": x, "label": cfg["models"][x]["label"].replace("\n", " ").replace("- ", ""), "diff_points": pts, "ci_year_low": lo, "ci_year_high": hi,
                     "ci_country_low": clo, "ci_country_high": chi, "rel_reduction_pct": rel_pt, "rel_ci_low": rlo, "rel_ci_high": rhi,
                     "countries_better": int((d > 0).sum()), "countries_worse": int((d < 0).sum()), "n_countries": len(d), "wilcoxon_p": p,
                     "min_rows_common": min(n_rows.values()), "primary": x in PRIMARY})
        print(f"  ours vs {x:18s} diff {pts:+6.2f} pts  year-CI [{lo:+6.2f}, {hi:+6.2f}]  country-CI [{clo:+6.2f}, {chi:+6.2f}]  better {int((d > 0).sum())}/{len(d)}  p={p:.4f}", flush=True)
    comp = pd.DataFrame(comp)
    comp["p_holm_planned"] = np.nan
    comp.loc[comp.primary, "p_holm_planned"] = holm(comp.loc[comp.primary, "wilcoxon_p"].to_numpy())
    comp["p_holm_all"] = holm(comp["wilcoxon_p"].to_numpy())
    comp.to_csv(f"{OUT}/stats_rq1a_table.csv", index=False)
    write_tables(comp, bars, B, m_ref)
    plot_forest(cfg, comp)
    plot_countries(cfg, pd.DataFrame(per_country))
    print("done", flush=True)


# ------------------------------------------------------------------------------------------------------------------ tables
def fp(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def write_tables(comp: pd.DataFrame, bars: pd.DataFrame, B: int, m_ref: float):
    md = ["| Ours vs | Difference in NRMSE reduction, points (95 % CI, year blocks) | 95 % CI, countries resampled | NRMSE reduction vs the model, % (95 % CI) | Countries ours better | Wilcoxon p | Holm p |",
          "|---|---|---|---|---|---|---|"]
    tex = [r"\begin{tabular}{lcccccc}", r"\toprule",
           r"Ours vs & $\Delta$ reduction (pts) & 95\% CI (years) & 95\% CI (countries) & NRMSE reduction vs model (\%) & Better in & $p$ (Holm) \\", r"\midrule"]
    for _, r in comp.iterrows():
        holm_p = r.p_holm_planned if r.primary else r.p_holm_all
        mark = "" if r.primary else " (exploratory)"
        md.append(f"| {r.label}{mark} | {r.diff_points:+.1f} [{r.ci_year_low:+.1f}, {r.ci_year_high:+.1f}] | [{r.ci_country_low:+.1f}, {r.ci_country_high:+.1f}] | "
                  f"{r.rel_reduction_pct:+.1f} [{r.rel_ci_low:+.1f}, {r.rel_ci_high:+.1f}] | {r.countries_better}/{r.n_countries} | {fp(r.wilcoxon_p)} | {fp(holm_p)} |")
        tex.append(f"{r.label}{'' if r.primary else '$^{*}$'} & ${r.diff_points:+.1f}$ & $[{r.ci_year_low:+.1f}, {r.ci_year_high:+.1f}]$ & $[{r.ci_country_low:+.1f}, {r.ci_country_high:+.1f}]$ & "
                   f"${r.rel_reduction_pct:+.1f}$ & {r.countries_better}/{r.n_countries} & {fp(holm_p)} \\\\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    note = (f"\nPositive differences: ours has the larger NRMSE reduction. Reduction = 100 (1 - mean NRMSE / mean NRMSE of average yield), mean over the 18 countries "
            f"(reference {m_ref:.4f}, fixed). Intervals: {B:,} paired bootstrap replicates; year blocks = the test years of each country resampled with their regions; "
            f"countries resampled = the 18 per-country differences resampled. Wilcoxon: two-sided signed-rank test on the 18 per-country NRMSE differences. Holm over the two planned "
            f"comparisons (default TabICL, LightGBM); for the exploratory rows (marked) over all six comparisons.\n")
    open(f"{OUT}/stats_rq1a.md", "w").write("\n".join(md) + "\n" + note)
    open(f"{OUT}/stats_rq1a.tex", "w").write("\n".join(tex) + "\n")
    mb = ["| Model | NRMSE reduction vs average yield, % | 95 % CI (year blocks) | std over seeds |", "|---|---|---|---|"]
    for _, r in bars.iterrows():
        sd = "" if pd.isna(r.std_over_seeds) else f"{r.std_over_seeds:.2f}"
        mb.append(f"| {r.label} | {r.reduction_pct:.1f} | [{r.ci_low:.1f}, {r.ci_high:.1f}] | {sd} |")
    open(f"{OUT}/stats_rq1a_models.md", "w").write("\n".join(mb) + "\n")


# ------------------------------------------------------------------------------------------------------------------ figures
def plot_forest(cfg, comp: pd.DataFrame):
    M.style(cfg)
    fig, ax = plt.subplots(figsize=(5.2, 2.5))
    ours = cfg["models"]["final"]["color"]
    rows, y, heads = [], 0.0, []
    for title, sub in [("Planned", comp[comp.primary]), ("Exploratory", comp[~comp.primary])]:
        heads.append((title, y))
        y += 0.9
        for _, r in sub.iterrows():
            rows.append((y, r))
            y += 1
        y += 0.3
    ax.axvline(0, color=M.INK, lw=0.6, zorder=1)
    for yy, r in rows:
        alpha = 1.0 if r.primary else 0.55
        ax.plot([r.ci_country_low, r.ci_country_high], [-yy, -yy], color=M.MUTED, lw=0.8, zorder=2)                  # thin: countries resampled
        ax.plot([r.ci_year_low, r.ci_year_high], [-yy, -yy], color=ours, lw=2.4, alpha=alpha, solid_capstyle="butt", zorder=3)   # thick: year blocks
        ax.scatter([r.diff_points], [-yy], s=22, color=ours, edgecolor="white", linewidth=0.5, alpha=alpha, zorder=4)
        holm_p = r.p_holm_planned if r.primary else r.p_holm_all
        ax.text(1.02, -yy, f"{r.countries_better}/{r.n_countries}   p = {fp(holm_p)}", transform=ax.get_yaxis_transform(), va="center", fontsize=6.4, color=M.INK)
    ax.set_yticks([-yy for yy, _ in rows], [r.label for _, r in rows], fontsize=6.8)
    for title, hy in heads:
        ax.text(-0.03, -hy, title, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=6.4, color=M.MUTED, style="italic")
    ax.set_ylim(-y + 0.6, 0.6)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Ours minus model: difference in NRMSE reduction vs average yield (points; > 0 = ours better)", fontsize=6.8)
    ax.text(1.02, 1.0, "countries ours better, Holm p", transform=ax.transAxes, ha="left", va="bottom", fontsize=6, color=M.MUTED)
    M.finish(cfg, fig, "stats_rq1a", [{"figure": "stats_rq1a", "vs": r.vs, "diff_points": r.diff_points, "ci_year_low": r.ci_year_low, "ci_year_high": r.ci_year_high} for _, r in comp.iterrows()])


def plot_countries(cfg, pc: pd.DataFrame):
    M.style(cfg)
    fig, ax = plt.subplots(figsize=(3.4, 4.2))
    first = pc[pc.vs == "tabicl_default"].set_index("country").diff_other_minus_ours
    order = first.sort_values().index.tolist()
    ax.axvline(0, color=M.MUTED, lw=0.6, zorder=1)
    for x_key, off in [("tabicl_default", -0.14), ("lightgbm", 0.14)]:
        d = pc[pc.vs == x_key].set_index("country").diff_other_minus_ours.reindex(order) * 100
        ax.scatter(d.values, np.arange(len(order)) + off, s=14, color=cfg["models"][x_key]["color"], edgecolor="white", linewidth=0.4, zorder=3,
                   label=cfg["models"][x_key]["label"].replace("\n", " "))
    ax.set_yticks(range(len(order)), order, fontsize=6.6)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.7, len(order) - 0.3)
    ax.set_xlabel("NRMSE of the model minus NRMSE of ours (points of NRMSE; > 0 = ours better)", fontsize=6.6)
    ax.legend(frameon=False, fontsize=6.4, loc="lower right", title="vs", title_fontsize=6.4, handletextpad=0.2)
    M.finish(cfg, fig, "stats_rq1a_countries", [{"figure": "stats_rq1a_countries", **r} for r in pc.to_dict("records")])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--b", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    main(a.b, a.seed)

"""Paper figures from results/runs.csv, configured in config.yaml next to this file.

    uv run python -m experiments.paper_figures.make_figures            # all figures
    uv run python -m experiments.paper_figures.make_figures rq1_2 rq3  # some

Figure kinds (config `figures:`): bars (mean over countries, relative to a reference run, two panels), ladder (cumulative staircase of the pretraining
components), scatter (one dot per country: a country property against the final model's gain over the reference). All use one convention: every plotted
value is oriented so that higher = better, relative to the reference (NRMSE as a reduction in %, the correlation metrics as a difference).
"""

import copy
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
INK, MUTED = "#222222", "#6b6b6b"


# ---------------------------------------------------------------------------------------------------------------- data
def load():
    cfg = yaml.safe_load(open(f"{HERE}/config.yaml"))
    return cfg, pd.read_csv(f"{ROOT}/results/runs.csv")


def table(runs, experiment, setting, column):
    """countries x seeds of one run (a run without seeds, like the default TabICL, has one column)."""
    d = runs[(runs.experiment == experiment) & (runs.setting == setting)]
    if d.empty:
        return None
    return d.assign(seed=d.seed.fillna(-1)).pivot_table(index="country", columns="seed", values=column)


def relative(m, ref, spec):
    """per seed: the relative value of country-mean m (Series over seeds) to the reference's mean (scalar)."""
    return 100 * (1 - m / ref) if spec["mode"] == "reduction" else m - ref


def resolve_countries(cfg, fig):
    return cfg["countries_eu"] if fig.get("countries", "eu") == "eu" else fig["countries"]


def collect(cfg, runs, fig, methods, reference, metric):
    """-> {method: dict(rel=Series over seeds, per_country=Series over countries)}, reference name, countries used. Missing runs are skipped."""
    spec = cfg["metrics"][metric]
    over = fig.get("experiments", {})
    tabs = {}
    for name in [reference] + methods:
        m = cfg["models"][name]
        t = table(runs, over.get(name, m["experiment"]), m["setting"], spec["column"])
        if t is None:
            print(f"  [{metric}] no results for {name}: skipped")
            continue
        tabs[name] = t
    countries = [c for c in resolve_countries(cfg, fig) if all(c in t.index for t in tabs.values())]
    dropped = [c for c in resolve_countries(cfg, fig) if c not in countries]
    if dropped:
        print(f"  countries without results for every run, left out: {dropped}")
    if reference not in tabs:
        raise SystemExit(f"no results for the reference {reference}")
    ref_c = tabs[reference].loc[countries].mean(axis=1)           # per country (mean over its seeds, if any)
    ref = tabs[reference].loc[countries].mean().mean()
    out = {}
    for name, t in tabs.items():
        if name == reference:
            continue
        t = t.loc[countries]
        rel = relative(t.mean(), ref, spec)                       # per seed, over the country mean
        pcs = t.sub(ref_c, axis=0) if spec["mode"] == "delta" else 100 * (1 - t.div(ref_c, axis=0))     # countries x seeds
        out[name] = {"rel": rel, "per_country": pcs.mean(axis=1), "per_country_std": pcs.std(axis=1, ddof=1) if pcs.shape[1] > 1 else pcs.mean(axis=1) * np.nan}
    return out, countries


# --------------------------------------------------------------------------------------------------------------- style
def style(cfg):
    s = cfg["style"]
    plt.rcParams.update({"font.size": s["font_size"], "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
                         "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
                         "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK, "ytick.color": INK, "pdf.fonttype": 42,
                         "font.family": "DejaVu Sans"})


def finish(cfg, fig, name, rows):
    d = f"{ROOT}/{cfg['output_dir']}"
    os.makedirs(d, exist_ok=True)
    fig.tight_layout(w_pad=1.6)
    for ext in cfg["formats"]:
        fig.savefig(f"{d}/{name}.{ext}", dpi=cfg["style"]["dpi"], bbox_inches="tight")
    plt.close(fig)
    pd.DataFrame(rows).to_csv(f"{d}/{name}.csv", index=False)
    print(f"  wrote {name}")


def label_bar(ax, x, val, err, text, up_room):
    below = val < 0
    y = val - (0 if np.isnan(err) else err) if below else val + (0 if np.isnan(err) else err)
    ax.text(x, y + (-up_room if below else up_room), text, ha="center", va="top" if below else "bottom", fontsize=6.3, color=INK)


def panel_frame(ax, spec, ref_label):
    ax.axhline(0, color=INK, lw=0.6, zorder=1)
    ax.set_ylabel(f"{spec['label']}\nvs {ref_label}", fontsize=7)
    ax.tick_params(axis="x", length=0)


# ---------------------------------------------------------------------------------------------------------------- bars
def fig_bars_per_country(cfg, runs, name, fig_cfg):
    """one bar per country (sorted by the last method's value) and the mean over the countries; panels stacked."""
    style(cfg)
    ref = cfg["models"][fig_cfg["reference"]]["label"].replace("\n", " ")
    metrics = fig_cfg["metrics"]
    first = {m: collect(cfg, runs, fig_cfg, fig_cfg["methods"], fig_cfg["reference"], m) for m in metrics}
    n = len(first[metrics[0]][1])
    w, h = cfg["style"]["panel_size"]
    fig, axes = plt.subplots(len(metrics), 1, figsize=(max(w, 0.3 * (n + 1) + 1.1), h * 0.85 * len(metrics)), sharex=False)
    axes = np.atleast_1d(axes)
    rows = []
    for ax, metric in zip(axes, metrics):
        spec = cfg["metrics"][metric]
        data, countries = first[metric]
        methods = [m for m in fig_cfg["methods"] if m in data]
        order = data[methods[-1]]["per_country"].sort_values(ascending=False).index.tolist()
        k = len(methods)
        bw = 0.72 / k
        panel_frame(ax, spec, ref)
        ymax = 0
        for j, m in enumerate(methods):
            col = cfg["models"][m]["color"]
            off = (j - (k - 1) / 2) * bw
            v, e = data[m]["per_country"].reindex(order), data[m]["per_country_std"].reindex(order)
            ax.bar(np.arange(n) + off, v, width=bw * 0.92, color=col, zorder=2)
            ax.errorbar(np.arange(n) + off, v, yerr=e, fmt="none", color=INK, lw=0.5, capsize=1, capthick=0.5, zorder=3)
            mv, me = data[m]["rel"].mean(), (data[m]["rel"].std(ddof=1) if len(data[m]["rel"]) > 1 else np.nan)
            ax.bar(n + 0.8 + off, mv, width=bw * 0.92, color=col, zorder=2)
            if not np.isnan(me):
                ax.errorbar(n + 0.8 + off, mv, yerr=me, color=INK, lw=0.7, capsize=1.5, capthick=0.7, zorder=3)
            err_ = 0 if np.isnan(me) else me
            lo_, hi_ = ax.get_ylim()
            if k <= 3:       # numbers on the mean bars only when there is room
                ax.text(n + 0.8 + off, (mv + err_ if mv >= 0 else mv - err_) + (0.02 if mv >= 0 else -0.02) * (hi_ - lo_), spec["fmt"].format(mv),
                        ha="center", va="bottom" if mv >= 0 else "top", fontsize=6.3)
            for c in order:
                rows.append({"figure": name, "metric": metric, "method": m, "country": c, "value": data[m]["per_country"][c], "std_over_seeds": data[m]["per_country_std"][c]})
            rows.append({"figure": name, "metric": metric, "method": m, "country": "mean", "value": mv, "std_over_seeds": me})
        ax.axvline(n + 0.1, color=MUTED, lw=0.5, ls=":")
        ax.set_xticks(list(range(n)) + [n + 0.8], order + ["mean"], fontsize=6.3)
        ax.set_xlim(-0.6, n + 1.5)
        ax.tick_params(axis="x", length=0)
        if k > 1:
            for j, m in enumerate(methods):
                ax.bar(np.nan, np.nan, color=cfg["models"][m]["color"], label=cfg["models"][m]["label"].replace("\n", " "))
            if ax is axes[-1]:
                ax.legend(frameon=False, fontsize=6.3, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=min(k, 3))
    axes[0].text(1.0, 1.0, f"n = {n} countries", transform=axes[0].transAxes, ha="right", va="bottom", fontsize=6, color=MUTED)
    finish(cfg, fig, name, rows)


def fig_bars(cfg, runs, name, fig_cfg):
    if fig_cfg.get("layout") == "per_country":
        return fig_bars_per_country(cfg, runs, name, fig_cfg)
    style(cfg)
    ref = cfg["models"][fig_cfg["reference"]]["label"].replace("\n", " ")
    metrics = fig_cfg["metrics"]
    w, h = cfg["style"]["panel_size"]
    w = max(w, 0.95 * len(fig_cfg["methods"]) + 0.9)      # wide enough for the bar labels of the panel
    fig, axes = plt.subplots(1, len(metrics), figsize=(w * len(metrics), h))
    axes = np.atleast_1d(axes)
    rows = []
    for ax, metric in zip(axes, metrics):
        spec = cfg["metrics"][metric]
        data, countries = collect(cfg, runs, fig_cfg, fig_cfg["methods"], fig_cfg["reference"], metric)
        methods = [m for m in fig_cfg["methods"] if m in data]
        vals = [data[m]["rel"].mean() for m in methods]
        errs = [data[m]["rel"].std(ddof=1) if len(data[m]["rel"]) > 1 else np.nan for m in methods]
        room = 0.03 * max(abs(v) + (0 if np.isnan(e) else e) for v, e in zip(vals, errs))
        panel_frame(ax, spec, ref)
        for i, m in enumerate(methods):
            ax.bar(i, vals[i], width=0.55, color=cfg["models"][m]["color"], zorder=2)
            if not np.isnan(errs[i]):
                ax.errorbar(i, vals[i], yerr=errs[i], color=INK, lw=0.7, capsize=2, capthick=0.7, zorder=3)
            if fig_cfg.get("dots"):
                pc = data[m]["per_country"].dropna()
                ax.scatter(np.full(len(pc), i) + np.linspace(-0.17, 0.17, len(pc)), pc, s=7, facecolor="white", edgecolor=INK, lw=0.5, zorder=4)
            label_bar(ax, i, vals[i], errs[i], spec["fmt"].format(vals[i]), room)
            rows.append({"figure": name, "metric": metric, "method": m, "value": vals[i], "std_over_seeds": errs[i], "n_countries": len(countries),
                         "n_seeds": len(data[m]["rel"])})
        ax.set_xticks(range(len(methods)), [cfg["models"][m]["label"] for m in methods], fontsize=7)
        ax.set_xlim(-0.6, len(methods) - 0.4)
        ax.text(0.99, 1.0, f"n = {len(countries)} countries", transform=ax.transAxes, ha="right", va="bottom", fontsize=6, color=MUTED)
        lo, hi = ax.get_ylim()
        pad = 0.12 * (hi - lo)
        ax.set_ylim(lo - (pad if min(vals) < 0 else 0), hi + pad)
    finish(cfg, fig, name, rows)


# -------------------------------------------------------------------------------------------------------------- ladder
def fig_ladder(cfg, runs, name, fig_cfg):
    style(cfg)
    lad = cfg["ladder"]
    refm = cfg["models"][lad["reference"]]
    ref_label = refm["label"].replace("\n", " ")
    metrics = fig_cfg["metrics"]
    w, h = cfg["style"]["panel_size"]
    fig, axes = plt.subplots(1, len(metrics), figsize=(w * len(metrics) * 1.55, h))
    axes = np.atleast_1d(axes)
    rows = []
    for ax, metric in zip(axes, metrics):
        spec = cfg["metrics"][metric]
        tabs = {"ref": table(runs, refm["experiment"], refm["setting"], spec["column"])}
        for i, s in enumerate(lad["steps"]):
            tabs[i] = table(runs, s["experiment"], s["setting"], spec["column"])
        countries = [c for c in resolve_countries(cfg, fig_cfg) if all(t is not None and c in t.index for t in tabs.values())]
        ref = tabs["ref"].loc[countries].mean().mean()
        cum = [relative(tabs[i].loc[countries].mean(), ref, spec) for i in range(len(lad["steps"]))]   # per seed
        means = [c.mean() for c in cum]
        errs = [c.std(ddof=1) if len(c) > 1 else np.nan for c in cum]
        panel_frame(ax, spec, ref_label)
        ax.hlines(0, -0.4, 0.4, color=refm["color"], lw=2.2, zorder=3)
        ax.text(0, 0, "", ha="center")
        prev = 0.0
        span = max(means) - min(0, min(means))
        for i, s in enumerate(lad["steps"], start=1):
            ax.bar(i, means[i - 1] - prev, bottom=prev, width=0.55, color=s["color"], zorder=2)
            ax.plot([i - 1 + (0.4 if i == 1 else 0.275), i - 0.275], [prev, prev], color=MUTED, lw=0.5, zorder=1)
            if not np.isnan(errs[i - 1]):
                ax.errorbar(i, means[i - 1], yerr=errs[i - 1], color=INK, lw=0.7, capsize=2, capthick=0.7, zorder=4)
            top = means[i - 1] + (0 if np.isnan(errs[i - 1]) else errs[i - 1])
            ax.text(i, top + 0.025 * span, spec["fmt"].format(means[i - 1] - prev), ha="center", va="bottom", fontsize=6.3)
            rows.append({"figure": name, "metric": metric, "step": s["label"].replace("\n", " "), "cumulative": means[i - 1], "increment": means[i - 1] - prev,
                         "std_over_seeds": errs[i - 1], "n_countries": len(countries), "n_seeds": len(cum[i - 1])})
            prev = means[i - 1]
        ax.text(len(lad["steps"]) + 0.42, means[-1], f"total\n{spec['fmt'].format(means[-1])}", ha="left", va="center", fontsize=6.3, color=INK)
        ax.set_xticks(range(len(lad["steps"]) + 1), [refm["label"]] + [s["label"] for s in lad["steps"]], fontsize=6.3)
        ax.set_xlim(-0.6, len(lad["steps"]) + 1.25)
        ax.set_ylim(min(0, min(means)) - 0.04 * span, max(means) + 0.2 * span)
        ax.text(0.99, 1.0, f"n = {len(countries)} countries", transform=ax.transAxes, ha="right", va="bottom", fontsize=6, color=MUTED)
        if fig_cfg.get("show_scm_control"):
            m = cfg["models"]["scm_control"]
            t = table(runs, m["experiment"], m["setting"], spec["column"])
            if t is not None:
                v = relative(t.loc[countries].mean(), ref, spec).mean()
                ax.axhline(v, color=m["color"], lw=0.8, ls=(0, (3, 2)), zorder=1)
                ax.text(0.2, v, " SCM control", color=m["color"], fontsize=6.3, va="bottom")
    finish(cfg, fig, name, rows)


# ------------------------------------------------------------------------------------------------------------ scatter
def country_x(cfg, runs, fig_cfg, which, countries):
    if which == "irrigation":
        a = pd.read_csv(f"{ROOT}/experiments/irrigation_map/location_irrigation.csv")
        a["code"] = a.country.map(cfg["country_codes"])
        col = fig_cfg.get("irrigation_share", "irrigated")
        return (100 * a.groupby("code")[col].mean()).reindex(countries)
    s = cfg["figures"]["simulator_skill"]
    t = table(runs, s["experiment"], s["setting"], s["column"])
    return t.mean(axis=1).reindex(countries)


def fig_scatter(cfg, runs, name, fig_cfg):
    style(cfg)
    metric = fig_cfg["gain_metric"]
    spec = cfg["metrics"][metric]
    refname = "tabicl_default"
    data, countries = collect(cfg, runs, fig_cfg, ["final"], refname, metric)
    gain = data["final"]["per_country"].reindex(countries)
    w, h = cfg["style"]["panel_size"]
    fig, axes = plt.subplots(1, len(fig_cfg["x"]), figsize=(w * len(fig_cfg["x"]), h), sharey=True)
    axes = np.atleast_1d(axes)
    rows = []
    for ax, xs in zip(axes, fig_cfg["x"]):
        x = country_x(cfg, runs, fig_cfg, xs["name"], countries)
        ok = x.notna() & gain.notna()
        ax.axhline(0, color=INK, lw=0.6, zorder=1)
        ax.scatter(x[ok], gain[ok], s=16, color=cfg["models"]["final"]["color"], edgecolor="white", lw=0.5, zorder=3)
        for c in x[ok].index:
            ax.annotate(c, (x[c], gain[c]), xytext=(2.5, 2.5), textcoords="offset points", fontsize=5.8, color=MUTED)
        rho, p = spearmanr(x[ok], gain[ok])
        ax.set_title(f"Spearman ρ = {rho:.2f} (n = {int(ok.sum())})", fontsize=6.8, loc="left", color=INK)
        ax.set_xlabel(xs["label"], fontsize=7)
        for c in x[ok].index:
            rows.append({"figure": name, "x": xs["name"], "country": c, "x_value": x[c], "gain": gain[c], "spearman_rho": rho})
    axes[0].set_ylabel(f"{spec['label']}: our model\nvs {cfg['models'][refname]['label'].replace(chr(10), ' ')}", fontsize=7)
    finish(cfg, fig, name, rows)


KINDS = {"bars": fig_bars, "ladder": fig_ladder, "scatter": fig_scatter}


def main(only=()):
    cfg, runs = load()
    for name, fc in cfg["figures"].items():
        if "kind" not in fc or (only and name not in only):
            continue
        print(name)
        c = copy.deepcopy(cfg)
        for k, label in fc.get("labels", {}).items():      # per-figure label overrides
            c["models"][k]["label"] = label
        if "panel_size" in fc:
            c["style"]["panel_size"] = fc["panel_size"]
        KINDS[fc["kind"]](c, runs, name, copy.deepcopy(fc))


if __name__ == "__main__":
    main(sys.argv[1:])

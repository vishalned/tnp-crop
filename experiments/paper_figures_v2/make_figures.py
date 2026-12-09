"""Paper figures, version 2 (config.yaml next to this file; png only).

    uv run python -m experiments.paper_figures_v2.make_figures [name ...]

rq1a one-panel NRMSE of all models (grouped) relative to the average yield; rq1b spatial, temporal and anomaly r side by side; rq2 the ingredient ladder as a
table (md, tex, csv); rq3 grouped permutation importance of the final model; rq4 generalisation (as in experiments/paper_figures). Helpers (data access, relative
values, style, saving) come from experiments.paper_figures.make_figures.
"""

import copy
import glob
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from experiments.paper_figures import make_figures as base
from experiments.paper_figures.make_figures import INK, MUTED, collect, finish, relative, resolve_countries, style, table

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = base.ROOT


def load():
    return yaml.safe_load(open(f"{HERE}/config.yaml")), pd.read_csv(f"{ROOT}/results/runs.csv")


def seed_stats(per_seed: pd.Series):
    return per_seed.mean(), (per_seed.std(ddof=1) if len(per_seed) > 1 else np.nan)


def positions(groups, available, gap=0.75, start=0.0):
    """x (or y) position of each model, a gap between groups; -> {model: pos}, [(group label, first, last)]."""
    pos, spans, p = {}, [], start
    for g in groups:
        ms = [m for m in g["models"] if m in available]
        if not ms:
            continue
        first = p
        for m in ms:
            pos[m] = p
            p += 1
        spans.append((g["label"], first, p - 1))
        p += gap
    return pos, spans


# ------------------------------------------------------------------------------------------------------------------------ rq1a
def fig_rq1a(cfg, runs, name, fc):
    style(cfg)
    spec = cfg["metrics"]["nrmse"]
    models = [m for g in cfg["groups"] for m in g["models"]]
    data, countries = collect(cfg, runs, fc, models, fc["reference"], "nrmse")
    pos, spans = positions(cfg["groups"], data)
    w, h = 5.4, 2.55
    fig, ax = plt.subplots(figsize=(w, h))
    ref = cfg["models"][fc["reference"]]["label"].replace("\n", " ")
    ax.axhline(0, color=INK, lw=0.6, zorder=1)
    rows = []
    vals = {m: seed_stats(data[m]["rel"]) for m in data}
    top = max(v + (0 if np.isnan(e) else e) for v, e in vals.values())
    bot = min(0, min(v - (0 if np.isnan(e) else e) for v, e in vals.values()))
    for m, x in pos.items():
        v, e = vals[m]
        ax.bar(x, v, width=0.62, color=cfg["models"][m]["color"], zorder=2)
        if not np.isnan(e):
            ax.errorbar(x, v, yerr=e, color=INK, lw=0.7, capsize=2, capthick=0.7, zorder=3)
        ee = 0 if np.isnan(e) else e
        ax.text(x, (v + ee + 0.015 * (top - bot)) if v >= 0 else (v - ee - 0.015 * (top - bot)), spec["fmt"].format(v), ha="center",
                va="bottom" if v >= 0 else "top", fontsize=6.5)
        rows.append({"figure": name, "model": m, "nrmse_reduction_pct": v, "std_over_seeds": e, "n_countries": len(countries), "n_seeds": len(data[m]["rel"])})
    ax.set_ylabel(f"NRMSE reduction (%)\nvs {ref}", fontsize=7.5)
    ax.set_xticks([pos[m] for m in pos], [cfg["models"][m]["label"] for m in pos], fontsize=7)
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.6, max(pos.values()) + 0.6)
    ax.set_ylim(bot - 0.08 * (top - bot) if bot < 0 else 0, top + 0.12 * (top - bot))
    for label, a, b in spans:       # group labels under the axis
        ax.plot([a - 0.34, b + 0.34], [-0.255, -0.255], transform=ax.get_xaxis_transform(), color=MUTED, lw=0.7, clip_on=False)
        ax.text((a + b) / 2, -0.285, label, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=6.8, color=MUTED)
    ax.text(1.0, 1.0, f"n = {len(countries)} countries", transform=ax.transAxes, ha="right", va="bottom", fontsize=6, color=MUTED)
    finish(cfg, fig, name, rows)


# ------------------------------------------------------------------------------------------------------------------------ rq1b
def fig_rq1b(cfg, runs, name, fc):
    style(cfg)
    ref = fc.get("include_reference")
    groups = ([{"label": "Statistical", "models": [ref]}] if ref else []) + cfg["groups"]
    models = [m for g in groups for m in g["models"]]
    metrics = fc["metrics"]
    pos, spans = positions(groups, models, gap=0.95, start=0.95)
    fig, axes = plt.subplots(1, len(metrics), figsize=(6.7, 2.7), sharey=True)
    rows = []
    for ax, metric in zip(axes, metrics):
        spec = cfg["metrics"][metric]
        tabs = {m: table(runs, cfg["models"][m]["experiment"], cfg["models"][m]["setting"], spec["column"]) for m in models}
        countries = [c for c in resolve_countries(cfg, fc) if all(t is not None and c in t.index for t in tabs.values())]
        stats = {m: seed_stats(tabs[m].loc[countries].mean()) for m in models}
        lo = min(0, min(v - (0 if np.isnan(e) else e) for v, e in stats.values()))
        hi = max(v + (0 if np.isnan(e) else e) for v, e in stats.values())
        ax.axvline(0, color=INK, lw=0.6, zorder=1)
        for m in models:
            v, e = stats[m]
            y = -pos[m]
            ax.barh(y, v, height=0.66, color=cfg["models"][m]["color"], zorder=2)
            if not np.isnan(e):
                ax.errorbar(v, y, xerr=e, color=INK, lw=0.6, capsize=1.5, capthick=0.6, zorder=3)
            ee = 0 if np.isnan(e) else e
            ax.text(v + ee + 0.012 * (hi - lo) if v >= 0 else v - ee - 0.012 * (hi - lo), y, f"{v:.2f}", ha="left" if v >= 0 else "right", va="center", fontsize=6.3)
            rows.append({"figure": name, "metric": metric, "model": m, "value": v, "std_over_seeds": e, "n_countries": len(countries)})
        ax.set_xlim(lo - 0.2 * (hi - lo) if lo < 0 else 0, hi + 0.16 * (hi - lo))
        ax.set_ylim(-max(pos.values()) - 0.6, 0.55)
        ax.set_title(f"{fc.get('titles', {}).get(metric, spec['label'])}  (n = {len(countries)})", fontsize=7.2, loc="left")
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks([-pos[m] for m in models], [cfg["models"][m]["label"].replace("\n", " ").replace("- ", "") for m in models], fontsize=6.8)
    for label, a, b in spans:          # group names as small headers above their rows, aligned with the model names
        axes[0].text(-0.03, -(a - 0.8), label, transform=axes[0].get_yaxis_transform(), ha="right", va="center", fontsize=6.4, color=MUTED, style="italic")
    finish(cfg, fig, name, rows)


# ------------------------------------------------------------------------------------------------------------------- ladder table
def fmt_cell(mean, std, nd=3):
    return f"{mean:.{nd}f}" + (f" ({std:.{nd}f})" if not np.isnan(std) else "")


def fig_ladder_table(cfg, runs, name, fc):
    rows_cfg = fc["rows"]
    cols = fc["columns"]
    header = {"nrmse": "NRMSE", "spatial_r": "Spatial r", "temporal_r": "Temporal r", "anomaly_r": "Anomaly r"}
    tabs = {m: {r["label"]: table(runs, r["experiment"], r["setting"], cfg["metrics"][m]["column"]) for r in rows_cfg} for m in cols}
    out = []
    best = {}
    for m in cols:
        countries = [c for c in resolve_countries(cfg, fc) if all(t is not None and c in t.index for t in tabs[m].values())]
        for r in rows_cfg:
            ps = tabs[m][r["label"]].loc[countries].mean()
            r.setdefault("_stats", {})[m] = (*seed_stats(ps), len(countries))
    # countries improved (NRMSE, per-country mean over seeds): vs the default and vs the previous ladder row
    nr = {r["label"]: tabs["nrmse"][r["label"]].mean(axis=1) for r in rows_cfg}
    countries = [c for c in resolve_countries(cfg, fc) if all(c in s.index for s in nr.values())]
    base_l = rows_cfg[0]["label"]
    prev = base_l
    for r in rows_cfg:
        r["_vs_default"] = None if r["label"] == base_l else int((nr[r["label"]].loc[countries] < nr[base_l].loc[countries]).sum())
        if r.get("control"):
            r["_vs_prev"] = None
        elif r["label"] == base_l:
            r["_vs_prev"] = None
        else:
            r["_vs_prev"] = int((nr[r["label"]].loc[countries] < nr[prev].loc[countries]).sum())
        if not r.get("control"):
            prev = r["label"]
    for m in cols:
        vals = {r["label"]: r["_stats"][m][0] for r in rows_cfg}
        best[m] = min(vals, key=vals.get) if m == "nrmse" else max(vals, key=vals.get)
    n = len(countries)
    head = ["Model"] + [header[m] + (" ↓" if m == "nrmse" else " ↑") for m in cols] + [f"Improved vs default (of {n})", f"Improved vs previous step (of {n})"]
    md, csv_rows, tex = [], [], []
    for r in rows_cfg:
        cells = [fmt_cell(r["_stats"][m][0], r["_stats"][m][1], 3 if m != "nrmse" else 4) for m in cols]
        cvd = "–" if r["_vs_default"] is None else str(r["_vs_default"])
        cvp = "–" if r["_vs_prev"] is None else str(r["_vs_prev"])
        md.append([r["label"]] + cells + [cvd, cvp])
        tex.append([r["label"]] + [("\\textbf{" + c + "}" if r["label"] == best[m] else c) for c, m in zip(cells, cols)] + [cvd, cvp])
        csv_rows.append({"model": r["label"], **{m: r["_stats"][m][0] for m in cols}, **{f"{m}_std_over_seeds": r["_stats"][m][1] for m in cols},
                         **{f"{m}_n_countries": r["_stats"][m][2] for m in cols}, "improved_vs_default": r["_vs_default"], "improved_vs_previous": r["_vs_prev"]})
    d = f"{ROOT}/{cfg['output_dir']}"
    os.makedirs(d, exist_ok=True)
    pd.DataFrame(csv_rows).to_csv(f"{d}/{name}.csv", index=False)
    with open(f"{d}/{name}.md", "w") as f:
        f.write("| " + " | ".join(head) + " |\n|" + "---|" * len(head) + "\n")
        for row in md:
            f.write("| " + " | ".join(row) + " |\n")
        f.write("\nMean over countries (SE and SK have no spatial r for some models: spatial r uses the countries all rows have); in brackets the std over seeds. "
                "Improved = countries with a lower NRMSE.\n")
    with open(f"{d}/{name}.tex", "w") as f:
        f.write("\\begin{tabular}{l" + "r" * (len(head) - 1) + "}\n\\toprule\n" + " & ".join(h.replace("↓", "$\\downarrow$").replace("↑", "$\\uparrow$") for h in head) + " \\\\\n\\midrule\n")
        for i, row in enumerate(tex):
            if rows_cfg[i].get("control"):
                f.write("\\midrule\n")
            f.write(" & ".join(c.replace("±", "$\\pm$").replace("%", "\\%") for c in row) + " \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")
    print(f"  wrote {name} (md, tex, csv)")


# ------------------------------------------------------------------------------------------------------------------- importance
def fig_importance(cfg, runs, name, fc):
    style(cfg)
    P = "/projects/prjs1788/tnp-crop/feature_importance/parts"
    per_model = {}
    for m in fc["models"]:
        seeds = []
        for part in m["parts"]:
            frames = [pd.read_csv(f) for c in fc["countries"] for f in glob.glob(f"{P}/{part}_cybench_{c}.csv")]
            if not frames:
                continue
            d = pd.concat(frames)
            d = d[d.group_view == "single"]
            # mean over the permutation seeds, then over the countries: one value per group for this pretraining seed
            seeds.append(d.groupby(["country", "group"]).delta_nrmse.mean().groupby("group").mean())
        if seeds:
            per_model[m["label"]] = pd.concat(seeds, axis=1)
        else:
            print(f"  no importance results for {m['label']}: skipped")
    first = fc["models"][0]["label"]
    order = per_model[first].mean(axis=1).sort_values(ascending=False).index[: fc["top"]].tolist()
    labels = fc["group_labels"]
    k = len(per_model)
    sc = fc.get("scale", 100)            # delta NRMSE in percentage points (pp) of NRMSE
    vertical = fc.get("orientation") == "vertical"
    n = len(order)
    fig, ax = plt.subplots(figsize=(6.8, 2.9) if vertical else (4.3, 0.36 * n + 0.95))
    bw = 0.8 / k
    rows = []
    for j, m in enumerate([m for m in fc["models"] if m["label"] in per_model]):
        t = per_model[m["label"]].loc[order] * sc
        mean, std = t.mean(axis=1), (t.std(axis=1, ddof=1) if t.shape[1] > 1 else t.mean(axis=1) * np.nan)
        lab = m["label"] + (f" (3 seeds, ±1 sd)" if t.shape[1] > 1 else "")
        off = (j - (k - 1) / 2) * bw
        if vertical:
            x = np.arange(n) + off
            ax.bar(x, mean, width=bw * 0.92, color=m["color"], label=lab, zorder=2)
            ax.errorbar(x, mean, yerr=std, fmt="none", color=INK, lw=0.5, capsize=1, capthick=0.5, zorder=3)
        else:
            y = -np.arange(n) - off
            ax.barh(y, mean, height=bw * 0.92, color=m["color"], label=lab, zorder=2)
            ax.errorbar(mean, y, xerr=std, fmt="none", color=INK, lw=0.5, capsize=1, capthick=0.5, zorder=3)
        for g in order:
            rows.append({"figure": name, "model": m["label"], "group": g, ("delta_nrmse_pp" if sc == 100 else "delta_nrmse"): mean[g], "std_over_seeds": std[g]})
    names = [labels.get(g, g) for g in order]
    if vertical:
        ax.axhline(0, color=INK, lw=0.6)
        ax.set_xticks(np.arange(n), names, fontsize=6.8, rotation=35, ha="right", rotation_mode="anchor")
        ax.set_xlim(-0.6, n - 0.4)
        ax.set_ylabel("Δ NRMSE when the group is permuted" + (" (pp)" if sc == 100 else ""), fontsize=7)
        ax.tick_params(axis="x", length=0)
        ax.legend(frameon=False, fontsize=6.6, loc="upper right")
    else:
        ax.axvline(0, color=INK, lw=0.6)
        ax.set_yticks(-np.arange(n), names, fontsize=7)
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel("Δ NRMSE when the group is permuted" + (" (pp)" if sc == 100 else "") + " (higher = more important)", fontsize=7)
        ax.legend(frameon=False, fontsize=6.4, loc="lower right", handlelength=1.2)
    ax.text(1.0, 1.0, f"{len(fc['countries'])} countries", transform=ax.transAxes, ha="right", va="bottom", fontsize=6, color=MUTED)
    finish(cfg, fig, name, rows)


def fig_importance_dots(cfg, runs, name, fc):
    """Dot plot of the grouped permutation importance: features on the y axis under italic type headers, two dots per feature (one per model) joined by a thin
    line; the increase in NRMSE when the group is permuted as a percentage of the model's own NRMSE without permutation (per country, then mean over the
    countries). Error bars: ours = std over the 3 pretraining seeds (each already a mean over 3 permutation draws); a model with one checkpoint = std over
    the 3 permutation draws (mean over countries per draw)."""
    style(cfg)
    P = "/projects/prjs1788/tnp-crop/feature_importance/parts"
    res = {}
    for m in fc["models"]:
        per_ckpt, per_draw = [], []
        for part in m["parts"]:
            frames = [pd.read_csv(f) for c in fc["countries"] for f in glob.glob(f"{P}/{part}_cybench_{c}.csv")]
            d = pd.concat(frames)
            d = d[d.group_view == "single"].copy()
            d["rel"] = 100 * d.delta_nrmse / d.baseline_nrmse            # % of this model's NRMSE in the same country
            per_ckpt.append(d.groupby(["country", "group"]).rel.mean().groupby("group").mean())
            per_draw.append(d.groupby(["perm_seed", "country", "group"]).rel.mean().groupby(["perm_seed", "group"]).mean().unstack(0))
        t = pd.concat(per_ckpt, axis=1)
        mean = t.mean(axis=1)
        std = t.std(axis=1, ddof=1) if t.shape[1] > 1 else per_draw[0].std(axis=1, ddof=1)
        res[m["label"]] = (mean, std)
    labels = fc["group_labels"]
    y, ys, ylabels, headers = 0.0, {}, [], []
    for sec in fc["sections"]:
        headers.append((sec["label"], y))
        y += 0.85
        for g in sec["groups"]:
            ys[g] = y
            ylabels.append((y, labels.get(g, g)))
            y += 1
        y += 0.35
    fig, ax = plt.subplots(figsize=(3.6, 0.2 * y + 0.7))
    ax.axvline(0, color=INK, lw=0.6, zorder=1)
    rows = []
    mods = fc["models"]
    for g, yy in ys.items():
        vals = [res[m["label"]][0][g] for m in mods]
        ax.plot([min(vals), max(vals)], [-yy, -yy], color=MUTED, lw=0.8, zorder=2)
    for j, m in enumerate(mods):
        mean, std = res[m["label"]]
        off = (j - (len(mods) - 1) / 2) * 0.0
        xs = [mean[g] for g in ys]
        yv = [-ys[g] + off for g in ys]
        ax.errorbar(xs, yv, xerr=[std[g] for g in ys], fmt="none", ecolor=m["color"], elinewidth=0.6, capsize=1.2, capthick=0.6, zorder=3)
        ax.scatter(xs, yv, s=22, color=m["color"], edgecolor="white", linewidth=0.5, zorder=4, label=m["label"])
        for g in ys:
            rows.append({"figure": name, "model": m["label"], "group": g, "delta_nrmse_pct_of_baseline": mean[g], "error": std[g]})
    ax.set_yticks([-v for v, _ in ylabels], [l for _, l in ylabels], fontsize=6.8)
    for label, hy in headers:
        ax.text(-0.03, -hy, label, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=6.4, color=MUTED, style="italic")
    ax.set_ylim(-y + 0.6, 0.6)
    ax.tick_params(axis="y", length=0)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:+.0f}%" if v else "0")
    ax.set_xlabel("Increase in NRMSE when the group is permuted\n(% of the model's NRMSE; higher = more important)", fontsize=7)
    ax.legend(frameon=False, fontsize=6.6, loc="lower right", handletextpad=0.2)
    ax.text(1.0, 1.0, f"n = {len(fc['countries'])} countries", transform=ax.transAxes, ha="right", va="bottom", fontsize=6, color=MUTED)
    finish(cfg, fig, name, rows)


# ------------------------------------------------------------------------------------------------------------- side plots: what explains the gain?
def country_properties(cfg, runs, fc, countries):
    """per country: share of irrigated locations (%), raw WOFOST anomaly r, number of regions with test predictions."""
    codes = yaml.safe_load(open(f"{ROOT}/experiments/paper_figures/config.yaml"))["country_codes"]
    a = pd.read_csv(f"{ROOT}/experiments/irrigation_map/location_irrigation.csv")
    a["code"] = a.country.map(codes)
    irr = (100 * a.groupby("code")["irrigated"].mean()).reindex(countries)
    s = fc["simulator_skill"]
    skill = table(runs, s["experiment"], s["setting"], s["column"]).mean(axis=1).reindex(countries)
    m = cfg["models"]["final"]
    reg = {}
    for c in countries:
        ids = set()
        for f in glob.glob(f"/projects/prjs1788/tnp-crop/cybench_output/{m['experiment']}/maize_{c}_tabicl_wofost_eos_wofost_seed0/walk_forward/*/*/test_preds.csv"):
            ids |= set(pd.read_csv(f, usecols=["adm_id"]).adm_id)
        reg[c] = len(ids)
    return {"irrigation": irr, "simulator_skill": skill, "regions": pd.Series(reg)}


def fig_gain_scatter(cfg, runs, name, fc):
    """one dot per country, y = our model's gain over default TabICL, one panel per country property (irrigated share, raw WOFOST anomaly r, regions)."""
    from scipy.stats import spearmanr

    style(cfg)
    metric = fc["gain_metric"]
    data, countries = collect(cfg, runs, fc, ["final"], "tabicl_default", metric)
    gain = data["final"]["per_country"].reindex(countries)
    props = country_properties(cfg, runs, fc, countries)
    fig, axes = plt.subplots(1, len(fc["x"]), figsize=(2.3 * len(fc["x"]) + 0.5, 2.3), sharey=True)
    rows = []
    for ax, xs in zip(axes, fc["x"]):
        x = props[xs["name"]]
        ok = x.notna() & gain.notna()
        ax.axhline(0, color=INK, lw=0.6, zorder=1)
        ax.scatter(x[ok], gain[ok], s=16, color=cfg["models"]["final"]["color"], edgecolor="white", lw=0.5, zorder=3)
        for c in x[ok].index:
            ax.annotate(c, (x[c], gain[c]), xytext=(2.5, 2.5), textcoords="offset points", fontsize=5.8, color=MUTED)
        if xs.get("log"):
            ax.set_xscale("log")
        rho, _ = spearmanr(x[ok], gain[ok])
        ax.set_title(f"Spearman ρ = {rho:.2f} (n = {int(ok.sum())})", fontsize=6.8, loc="left", color=INK)
        ax.set_xlabel(xs["label"], fontsize=7)
        rows += [{"figure": name, "x": xs["name"], "country": c, "x_value": x[c], "gain": gain[c], "spearman_rho": rho} for c in x[ok].index]
    axes[0].set_ylabel(f"{cfg['metrics'][metric]['label']}:\nours vs TabICL (default)", fontsize=7)
    finish(cfg, fig, name, rows)


def fig_gain_combined(cfg, runs, name, fc):
    """all three properties in one panel: x = raw WOFOST anomaly r, y = gain, colour = irrigated share, dot size = number of regions."""
    from scipy.stats import spearmanr

    style(cfg)
    metric = fc["gain_metric"]
    data, countries = collect(cfg, runs, fc, ["final"], "tabicl_default", metric)
    gain = data["final"]["per_country"].reindex(countries)
    p = country_properties(cfg, runs, fc, countries)
    ok = gain.notna() & p["simulator_skill"].notna() & p["irrigation"].notna()
    fig, ax = plt.subplots(figsize=(4.4, 3.0))
    ax.axhline(0, color=INK, lw=0.6, zorder=1)
    sc = ax.scatter(p["simulator_skill"][ok], gain[ok], s=8 + 0.8 * p["regions"][ok], c=p["irrigation"][ok], cmap="viridis_r", vmin=0, vmax=100,
                    edgecolor="white", lw=0.6, zorder=3)
    for c in gain[ok].index:
        ax.annotate(c, (p["simulator_skill"][c], gain[c]), xytext=(4, 3), textcoords="offset points", fontsize=5.8, color=MUTED)
    cb = fig.colorbar(sc, ax=ax, pad=0.02, fraction=0.05)
    cb.set_label("Irrigated locations (%)", fontsize=7)
    cb.ax.tick_params(labelsize=6.5)
    for n in fc.get("size_legend", [10, 30, 90]):
        ax.scatter([], [], s=8 + 0.8 * n, color="#bbbbbb", edgecolor="white", label=f"{n} regions")
    ax.legend(frameon=False, fontsize=6.3, loc="lower right", labelspacing=0.9, borderpad=0.2)
    rho, _ = spearmanr(p["simulator_skill"][ok], gain[ok])
    ax.set_title(f"Spearman ρ (raw WOFOST anomaly r, gain) = {rho:.2f} (n = {int(ok.sum())})", fontsize=6.8, loc="left", color=INK)
    ax.set_xlabel("Raw WOFOST anomaly r", fontsize=7)
    ax.set_ylabel(f"{cfg['metrics'][metric]['label']}:\nours vs TabICL (default)", fontsize=7)
    finish(cfg, fig, name, [{"figure": name, "country": c, "gain": gain[c], "raw_wofost_anomaly_r": p["simulator_skill"][c], "irrigated_pct": p["irrigation"][c],
                             "regions": p["regions"][c]} for c in gain[ok].index])


# ------------------------------------------------------------------------------------------------------------------------ maps
MAP_SIZE = (3.4, 3.9)      # both maps: same size and extent, so they can sit side by side as (a) and (b)


def laea(lon, lat):
    """lon/lat (deg) -> EPSG:3035 (ETRS89-LAEA Europe: centre 52N 10E, false origin 4321000/3210000 m, GRS80), metres; Snyder's ellipsoidal formulas."""
    a_, f = 6378137.0, 1 / 298.257222101
    e = np.sqrt(2 * f - f * f)
    lon, lat = np.radians(np.asarray(lon, float)), np.radians(np.asarray(lat, float))
    lon0, lat0 = np.radians(10.0), np.radians(52.0)

    def q(p):
        return (1 - e * e) * (np.sin(p) / (1 - e * e * np.sin(p) ** 2) - np.log((1 - e * np.sin(p)) / (1 + e * np.sin(p))) / (2 * e))

    qp, q0, q1 = q(np.pi / 2), q(lat0), q(lat)
    Rq = a_ * np.sqrt(qp / 2)
    beta, beta0 = np.arcsin(q1 / qp), np.arcsin(q0 / qp)
    m0 = np.cos(lat0) / np.sqrt(1 - e * e * np.sin(lat0) ** 2)
    D = a_ * m0 / (Rq * np.cos(beta0))
    B = Rq * np.sqrt(2 / (1 + np.sin(beta0) * np.sin(beta) + np.cos(beta0) * np.cos(beta) * np.cos(lon - lon0)))
    x = B * D * np.cos(beta) * np.sin(lon - lon0)
    y = (B / D) * (np.cos(beta0) * np.sin(beta) - np.sin(beta0) * np.cos(beta) * np.cos(lon - lon0))
    return x + 4321000.0, y + 3210000.0


def _europe():
    """country polygons (Natural Earth 50m, reduced to Europe + neighbours, data/europe_countries.geojson), projected to EPSG:3035: [(iso2 as in CY-Bench, [rings])]."""
    import json

    g = json.load(open(f"{HERE}/data/europe_countries.geojson"))
    out = []
    for f in g["features"]:
        iso = {"GR": "EL"}.get(f["properties"]["iso2"], f["properties"]["iso2"])
        rings = []
        for poly in f["geometry"]["coordinates"]:
            ll = np.array(poly[0])
            rings.append(np.column_stack(laea(ll[:, 0], ll[:, 1])))     # exterior rings only
        out.append((iso, rings))
    return out


def study_extent(cfg, margin=0.04):
    """EPSG:3035 bounding box of the evaluated countries plus a small margin: (xmin, xmax, ymin, ymax)."""
    eur = dict(_europe())
    pts = np.vstack([r for c in cfg["countries_eu"] for r in eur[c]])
    x0, y0, x1, y1 = pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max()
    dx, dy = (x1 - x0) * margin, (y1 - y0) * margin
    return x0 - dx, x1 + dx, y0 - dy, y1 + dy


def _frame_map(ax, extent):
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_aspect("equal")
    ax.axis("off")


def _ring_area_centroid(r):
    x, y = r[:, 0], r[:, 1]
    x1, y1 = np.roll(x, -1), np.roll(y, -1)
    cr = x * y1 - x1 * y
    A = cr.sum() / 2
    return abs(A), ((x + x1) * cr).sum() / (6 * A), ((y + y1) * cr).sum() / (6 * A)


def _land(ax, extent, face="#f2f2f2"):
    from matplotlib.collections import PolyCollection

    for _, rings in _europe():
        ax.add_collection(PolyCollection(rings, facecolor=face, edgecolor="white", linewidth=0.4, zorder=1))
    _frame_map(ax, extent)


def fig_map_performance(cfg, runs, name, fc):
    """NRMSE reduction of our model over default TabICL per country (diverging, symmetric around 0; not evaluated countries very light grey)."""
    import matplotlib as mpl
    from matplotlib.collections import PolyCollection

    style(cfg)
    data, countries = collect(cfg, runs, fc, ["final"], "tabicl_default", "nrmse")
    gain = data["final"]["per_country"].reindex(countries)
    extent = study_extent(cfg)
    lim = fc.get("limit", 25)
    cmap, norm = plt.get_cmap("RdBu"), mpl.colors.TwoSlopeNorm(vmin=-lim, vcenter=0, vmax=lim)
    fig, ax = plt.subplots(figsize=MAP_SIZE)
    eur = _europe()
    for iso, rings in eur:
        ax.add_collection(PolyCollection(rings, facecolor=cmap(norm(gain[iso])) if iso in gain.index else "#f2f2f2", edgecolor="white", linewidth=0.5, zorder=1))
    for iso, rings in eur:                     # codes, small; left out for the smallest countries
        if iso not in gain.index:
            continue
        A, cx, cy = max((_ring_area_centroid(r) for r in rings), key=lambda t: t[0])
        if A < fc.get("min_label_area_km2", 45000) * 1e6:
            continue
        r_, g_, b_, _ = cmap(norm(gain[iso]))
        ax.text(cx, cy, iso, ha="center", va="center", fontsize=5.5, color="white" if 0.299 * r_ + 0.587 * g_ + 0.114 * b_ < 0.5 else "#555555", zorder=3)
    _frame_map(ax, extent)
    cb = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, orientation="horizontal", fraction=0.035, pad=0.01, aspect=30,
                      ticks=np.arange(-20, 21, 10))
    cb.set_label("NRMSE reduction vs default TabICL (%)", fontsize=6.8)
    cb.ax.tick_params(labelsize=6.3, length=2)
    cb.outline.set_visible(False)
    finish(cfg, fig, name, [{"figure": name, "country": c, "nrmse_reduction_pct": gain[c]} for c in countries])


def fig_map_density(cfg, runs, name, fc):
    """pretraining data density: the simulated locations binned on a fine grid in EPSG:3035, Gaussian smoothed, filled contours (single hue, light = sparse)."""
    import matplotlib as mpl
    from scipy.ndimage import gaussian_filter

    style(cfg)
    man = pd.read_csv(fc["manifest"], usecols=["location_index", "longitude", "latitude", "status"])
    loc = man[man.status == "success"].drop_duplicates("location_index")
    x, y = laea(loc.longitude.values, loc.latitude.values)
    extent = study_extent(cfg)
    n = fc.get("grid", 300)
    h, xe, ye = np.histogram2d(x, y, bins=n, range=[[extent[0], extent[1]], [extent[2], extent[3]]])
    d = gaussian_filter(h.T, sigma=fc.get("sigma", 3))
    xc, yc = (xe[:-1] + xe[1:]) / 2, (ye[:-1] + ye[1:]) / 2
    lo = fc.get("mask", 0.02) * d.max()
    levels = np.linspace(lo, d.max(), fc.get("levels", 8) + 1)
    base = plt.get_cmap("Greens")
    cmap = mpl.colors.ListedColormap(base(np.linspace(0.18, 0.95, fc.get("levels", 8))))
    fig, ax = plt.subplots(figsize=MAP_SIZE)
    _land(ax, extent)
    cs = ax.contourf(xc, yc, np.ma.masked_less(d, lo), levels=levels, cmap=cmap, extend="max", zorder=2)
    ax.contour(xc, yc, d, levels=[lo], colors="#9a9a9a", linewidths=0.4, zorder=3)
    cb = fig.colorbar(cs, ax=ax, orientation="horizontal", fraction=0.035, pad=0.01, aspect=30, ticks=[levels[0], levels[-1]])
    cb.ax.set_xticklabels(["low", "high"])
    cb.set_label("Density of simulated locations", fontsize=6.8)
    cb.ax.tick_params(labelsize=6.3, length=0)
    cb.outline.set_visible(False)
    print(f"  {len(loc):,} locations; grid {n}x{n} over {(extent[1]-extent[0])/1e3:.0f} x {(extent[3]-extent[2])/1e3:.0f} km, sigma {fc.get('sigma', 3)} cells")
    finish(cfg, fig, name, [{"figure": name, "x_3035": a, "y_3035": b} for a, b in zip(x, y)])


KINDS = {"rq1a": fig_rq1a, "rq1b": fig_rq1b, "ladder_table": fig_ladder_table, "importance": fig_importance, "importance_dots": fig_importance_dots, "gain_scatter": fig_gain_scatter, "gain_combined": fig_gain_combined, "map_performance": fig_map_performance, "map_density": fig_map_density, "bars": base.fig_bars}


def main(only=()):
    cfg, runs = load()
    for name, fc in cfg["figures"].items():
        if only and name not in only:
            continue
        print(name)
        c = copy.deepcopy(cfg)
        for k, label in fc.get("labels", {}).items():
            c["models"][k]["label"] = label
        KINDS[fc["kind"]](c, runs, name, copy.deepcopy(fc))


if __name__ == "__main__":
    main(sys.argv[1:])

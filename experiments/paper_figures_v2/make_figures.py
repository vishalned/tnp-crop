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


KINDS = {"rq1a": fig_rq1a, "rq1b": fig_rq1b, "ladder_table": fig_ladder_table, "importance": fig_importance, "bars": base.fig_bars}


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

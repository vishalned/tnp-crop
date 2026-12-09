"""Per-country table (all models, all countries, four metrics) as one LaTeX longtable + csv + md.

uv run python -m experiments.paper_figures_v2.country_table
Models and countries come from config.yaml; values from results/runs.csv, mean over seeds. Best value per country and metric in bold.
Writes experiments/paper_figures_v2/figures/country_table.{tex,csv,md}; changes nothing else.
"""
import numpy as np
import pandas as pd

from experiments.paper_figures_v2.make_figures import HERE, load

METRICS = [("nrmse", "NRMSE", False), ("spatial_r", "Spatial $r$", True), ("temporal_r", "Temporal $r$", True), ("anomaly_r", "Anomaly $r$", True)]
ORDER = ["mean_baseline", "lpjml", "wofost_calibrated", "random_forest", "lightgbm", "lstm", "transformer", "tabicl_default", "final"]


def main():
    cfg, runs = load()
    countries = cfg["countries_eu"]
    flat = lambda s: s.replace("\n", "").replace("- ", "").replace("Trans-former", "Transformer").replace("LightGBM", "LightGBM")
    labels = {"mean_baseline": "Average yield", "lightgbm": "LightGBM", "transformer": "Transformer", "random_forest": "Random forest", "tabicl_default": "TabICL (default)", "final": "Ours"}
    rows = []
    for m in ORDER:
        mc = cfg["models"][m]
        sub = runs[(runs.experiment == mc["experiment"]) & (runs.setting == mc["setting"]) & runs.country.isin(countries)]
        g = sub.groupby("country")[[c for c, _, _ in METRICS] + ["n_region_years"]].mean()
        for c in countries:
            r = g.loc[c] if c in g.index else pd.Series(dtype=float)
            rows.append({"country": c, "model": labels.get(m, flat(cfg["models"][m]["label"])), **{k: r.get(k, np.nan) for k, _, _ in METRICS}, "n_region_years": r.get("n_region_years", np.nan)})
    df = pd.DataFrame(rows)
    df.to_csv(f"{HERE}/figures/country_table.csv", index=False)

    def best(c, k, hi):
        s = df[df.country == c][k]
        return s.max() if hi else s.min()

    def cell(r, k, hi):
        v = r[k]
        if np.isnan(v):
            return "--"
        t = f"{v:.3f}" if k == "nrmse" else f"{v:+.2f}" if False else f"{v:.2f}"
        return f"\\textbf{{{t}}}" if abs(v - best(r.country, k, hi)) < 1e-12 else t

    L = ["\\begin{longtable}{llcccc}", "\\caption{Per-country results on the CY-Bench European maize benchmark (mean over seeds; best per country in bold; "
         "-- = not available). Spatial $r$ is undefined where a country has a single region.}\\label{tab:country}\\\\", "\\toprule",
         "Country & Model & " + " & ".join(h for _, h, _ in METRICS) + " \\\\", "\\midrule", "\\endfirsthead", "\\toprule",
         "Country & Model & " + " & ".join(h for _, h, _ in METRICS) + " \\\\", "\\midrule", "\\endhead", "\\bottomrule", "\\endlastfoot"]
    for ci, c in enumerate(countries):
        for i, (_, r) in enumerate(df[df.country == c].iterrows()):
            L.append((f"\\multirow{{{len(ORDER)}}}{{*}}{{{c}}}" if i == 0 else "") + f" & {r.model} & " + " & ".join(cell(r, k, hi) for k, _, hi in METRICS) + " \\\\")
        L.append("\\midrule" if ci < len(countries) - 1 else "")
    L.append("\\end{longtable}")
    open(f"{HERE}/figures/country_table.tex", "w").write("% needs \\usepackage{longtable,booktabs,multirow}\n" + "\n".join(L) + "\n")
    md = ["| Country | Model | " + " | ".join(h.replace("$", "") for _, h, _ in METRICS) + " |", "|---|---|---|---|---|---|"]
    for _, r in df.iterrows():
        md.append(f"| {r.country} | {r.model} | " + " | ".join("--" if np.isnan(r[k]) else f"{r[k]:.3f}" if k == "nrmse" else f"{r[k]:.2f}" for k, _, _ in METRICS) + " |")
    open(f"{HERE}/figures/country_table.md", "w").write("\n".join(md) + "\n")

    # summary over countries: mean NRMSE, mean rank by NRMSE (1 = best of 9), wins, countries better than the average-yield forecast
    nm = df.pivot(index="country", columns="model", values="nrmse").loc[countries]
    order = list(dict.fromkeys(df.model))
    rk = nm.rank(axis=1, method="min")
    summ = pd.DataFrame({"mean_nrmse": nm.mean(), "mean_rank": rk.mean(), "best_in": (rk == 1).sum(), "top3_in": (rk <= 3).sum(),
                         "better_than_average_yield": nm.lt(nm["Average yield"], axis=0).sum()}).loc[order]
    summ.to_csv(f"{HERE}/figures/country_summary.csv")
    n = len(countries)
    S = ["% needs \\usepackage{booktabs}", "\\begin{tabular}{lcccc}", "\\toprule",
         f"Model & Mean NRMSE & Mean rank & Best in & Better than average yield \\\\", "\\midrule"]
    for m, r in summ.iterrows():
        bold = lambda col, t, lo=True: f"\\textbf{{{t}}}" if (r[col] == (summ[col].min() if lo else summ[col].max())) else t
        S.append(f"{m} & {bold('mean_nrmse', f'{r.mean_nrmse:.3f}')} & {bold('mean_rank', f'{r.mean_rank:.2f}')} & "
                 f"{bold('best_in', f'{int(r.best_in)}/{n}', False)} & "
                 + ("--" if m == "Average yield" else bold("better_than_average_yield", f"{int(r.better_than_average_yield)}/{n}", False)) + " \\\\")
    S += ["\\bottomrule", "\\end{tabular}"]
    open(f"{HERE}/figures/country_summary.tex", "w").write("\n".join(S) + "\n")

    # compact version: NRMSE only, countries as rows, models as columns, best per country in bold, mean row at the bottom
    short = {"Average yield": "Avg.\\ yield", "Random forest": "RF", "LightGBM": "LGBM", "Transformer": "Transf.", "TabICL (default)": "TabICL"}
    cols = order
    C = ["% needs \\usepackage{booktabs}", "\\begin{tabular}{l" + "c" * len(cols) + "}", "\\toprule",
         "Country & " + " & ".join(short.get(m, m) for m in cols) + " \\\\", "\\midrule"]
    for c in countries:
        b = nm.loc[c].min()
        C.append(c + " & " + " & ".join((f"\\textbf{{{nm.loc[c, m]:.3f}}}" if nm.loc[c, m] == b else f"{nm.loc[c, m]:.3f}") for m in cols) + " \\\\")
    mb = nm.mean().min()
    C += ["\\midrule", "Mean & " + " & ".join((f"\\textbf{{{nm[m].mean():.3f}}}" if nm[m].mean() == mb else f"{nm[m].mean():.3f}") for m in cols) + " \\\\",
          "\\bottomrule", "\\end{tabular}"]
    open(f"{HERE}/figures/country_nrmse_compact.tex", "w").write("\n".join(C) + "\n")
    nm.round(4).to_csv(f"{HERE}/figures/country_nrmse_compact.csv")

    # compact version: one table, four blocks (one per metric), countries as rows, models as columns, best per row in bold, mean row per block
    short = {"Average yield": "Avg.\\ yield", "Random forest": "RF", "LightGBM": "LGBM", "Transformer": "Transf.", "TabICL (default)": "TabICL"}
    C = ["% needs \\usepackage{booktabs}", "\\begin{tabular}{l" + "c" * len(order) + "}", "\\toprule",
         "Country & " + " & ".join(short.get(m, m) for m in order) + " \\\\"]
    for k, h, hi in METRICS:
        mt = df.pivot(index="country", columns="model", values=k).loc[countries][order]
        C += ["\\midrule", f"\\multicolumn{{{len(order) + 1}}}{{l}}{{\\textit{{{h}{' (lower is better)' if not hi else ' (higher is better)'}}}}} \\\\"]
        fm = lambda v: "--" if np.isnan(v) else f"{v:.3f}" if k == "nrmse" else f"{v:.2f}"
        for c in countries:
            b = mt.loc[c].max() if hi else mt.loc[c].min()
            C.append(c + " & " + " & ".join((f"\\textbf{{{fm(mt.loc[c, m])}}}" if mt.loc[c, m] == b else fm(mt.loc[c, m])) for m in order) + " \\\\")
        mm = mt.mean()
        b = mm.max() if hi else mm.min()
        C.append("\\addlinespace Mean & " + " & ".join((f"\\textbf{{{fm(mm[m])}}}" if mm[m] == b else fm(mm[m])) for m in order) + " \\\\")
    C += ["\\bottomrule", "\\end{tabular}"]
    open(f"{HERE}/figures/country_compact.tex", "w").write("\n".join(C) + "\n")
    print(summ.round(3))
    print(df.isna().groupby(df.model).sum()[[k for k, _, _ in METRICS]])


if __name__ == "__main__":
    main()

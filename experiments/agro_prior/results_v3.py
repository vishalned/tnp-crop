"""Tables for experiments/agro_prior/RESULTS_v3.md from results/runs.csv (run analysis.collect_results first).

Per run and seed: the mean over the European maize countries of NRMSE, spatial r, temporal r and anomaly r (the benchmark's
per-country metrics); then mean +/- sd over seeds. Per-country NRMSE: mean over seeds. Paired effects: the difference of the two
runs' country-mean NRMSE per seed (seeds are independent runs, so the sd over the 3 seed differences is the seed noise).

    uv run python -m experiments.agro_prior.results_v3 > experiments/agro_prior/exp_23_scm_v3/results_tables.md
"""

import numpy as np
import pandas as pd

RUNS = {  # label -> (experiment, setting)
    "TabICL default": ("exp_8_irrigation_map_tsum", "tabicl:tabicl_default_single"),
    "generic SCM control (exp_2c)": ("exp_2c_scm_control_loguniform", "tabicl_wofost:scm"),
    "WOFOST exp_8 (clean)": ("exp_8_irrigation_map_tsum", "tabicl_wofost:wofost"),
    "agro SCM v1 (exp_21)": ("exp_21_agro_scm", "tabicl_wofost:scm"),
    "SCM v3 clean (exp_23)": ("exp_23_scm_v3_clean", "tabicl_wofost:scm"),
    "SCM v3 + noise (exp_23)": ("exp_23_scm_v3_noise", "tabicl_wofost:scm"),
    "WOFOST + noise (exp_23)": ("exp_23_wofost_noise", "tabicl_wofost:wofost"),
}
METRICS = ["nrmse", "spatial_r", "temporal_r", "anomaly_r"]
NON_EU = {"SN", "US", "ZA"}
HIGHLIGHT = {"ES", "EL", "IT"}
EFFECTS = [  # (label, a, b): a - b
    ("SCM v3 vs WOFOST, clean", "SCM v3 clean (exp_23)", "WOFOST exp_8 (clean)"),
    ("SCM v3 vs WOFOST, noisy", "SCM v3 + noise (exp_23)", "WOFOST + noise (exp_23)"),
    ("noise vs clean, SCM v3", "SCM v3 + noise (exp_23)", "SCM v3 clean (exp_23)"),
    ("noise vs clean, WOFOST", "WOFOST + noise (exp_23)", "WOFOST exp_8 (clean)"),
    ("SCM v3 clean vs SCM v1", "SCM v3 clean (exp_23)", "agro SCM v1 (exp_21)"),
]


def md(df):
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join([df.index.name or ""] + cols) + " |", "|" + "---|" * (len(cols) + 1)]
    lines += ["| " + " | ".join([str(i)] + [str(v) for v in row]) + " |" for i, row in zip(df.index, df.to_numpy())]
    return "\n".join(lines)


def load():
    r = pd.read_csv("results/runs.csv")
    r = r[~r["country"].isin(NON_EU)]
    out = {}
    for label, (exp, setting) in RUNS.items():
        d = r[(r.experiment == exp) & (r.setting == setting)].copy()
        if d.empty:
            print(f"<!-- missing: {label} ({exp}, {setting}) -->")
            continue
        d["seed"] = d["seed"].fillna(0)
        out[label] = d
    countries = sorted(set.intersection(*[set(d.country) for d in out.values()]))
    return {k: d[d.country.isin(countries)] for k, d in out.items()}, countries


def main():
    runs, countries = load()
    print(f"Countries ({len(countries)}): {' '.join(countries)}\n")
    per_seed = {k: d.groupby("seed")[METRICS].mean() for k, d in runs.items()}
    rows = []
    for k, s in per_seed.items():
        rows.append({"run": k, "seeds": len(s), **{m: f"{s[m].mean():.4f} ± {s[m].std(ddof=1) if len(s) > 1 else 0:.4f}" for m in METRICS}})
    print("### Mean over countries (mean ± sd over seeds)\n\n" + md(pd.DataFrame(rows).set_index("run")) + "\n")

    nr = pd.DataFrame({k: d.groupby("country")["nrmse"].mean() for k, d in runs.items()}).T.round(3)
    nr.columns = [f"**{c}**" if c in HIGHLIGHT else c for c in nr.columns]
    nr.index.name = "NRMSE"
    print("### Per-country NRMSE (mean over seeds; ES, EL, IT in bold)\n\n" + md(nr) + "\n")

    rows = []
    for label, a, b in EFFECTS:
        if a not in per_seed or b not in per_seed:
            continue
        da, db = per_seed[a], per_seed[b]
        diff = (da["nrmse"].to_numpy() - db["nrmse"].to_numpy()) if len(da) == len(db) else None
        ca, cb = runs[a].groupby("country")["nrmse"].mean(), runs[b].groupby("country")["nrmse"].mean()
        dc = (ca - cb).reindex(countries)
        sd_a, sd_b = da["nrmse"].std(ddof=1), db["nrmse"].std(ddof=1)
        mean_diff = da["nrmse"].mean() - db["nrmse"].mean()
        noise = np.sqrt(np.nan_to_num(sd_a) ** 2 / len(da) + np.nan_to_num(sd_b) ** 2 / len(db))  # se of the difference of means
        rows.append({"effect (a - b), NRMSE": label, "diff": f"{mean_diff:+.4f}", "se (seeds)": f"{noise:.4f}",
                     "|diff| / se": f"{abs(mean_diff) / noise:.1f}" if noise > 0 else "-",
                     "per-seed diffs": " ".join(f"{x:+.4f}" for x in diff) if diff is not None else "-",
                     "countries a better": f"{int((dc < 0).sum())}/{len(countries)}",
                     "ES / EL / IT": " / ".join(f"{dc.get(c, np.nan):+.3f}" for c in ("ES", "EL", "IT"))})
    if rows:
        print("### Effects (negative = a has lower NRMSE)\n\n" + md(pd.DataFrame(rows).set_index("effect (a - b), NRMSE")) + "\n")


if __name__ == "__main__":
    main()

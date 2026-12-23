"""GENERALIZATION_v3.md: the exp_23 checkpoints on the exp_20 generalisation tasks (maize US SN ZA, EU wheat), from results/runs.csv.

TabICL default and exp_8 clean come from exp_11_new_regions / exp_12_wheat (same checkpoints, deterministic inference); the exp_23
checkpoints from exp_23_new_regions / exp_23_wheat (scripts/slurm/submit_generalization_eval.sh, no retraining).
Per run and seed: mean over the task's countries; then mean +/- sd over seeds. Effects: difference of the seed means and its standard
error (seed noise only); |diff| < 2 se is called within seed noise.

    uv run python -m experiments.agro_prior.generalization_v3 > experiments/agro_prior/exp_23_scm_v3/GENERALIZATION_v3.md
"""

import os

import numpy as np
import pandas as pd

from experiments.agro_prior.results_v3 import md

TASKS = {"maize, new regions (US SN ZA)": ("exp_11_new_regions", "exp_23_new_regions"),
         "wheat, EU": ("exp_12_wheat", "exp_23_wheat")}
RUNS = {  # label -> (reference experiment? , setting)
    "TabICL default": (0, "tabicl:tabicl_default_single"),
    "WOFOST exp_8 (clean)": (0, "tabicl_wofost:wofost"),
    "SCM v3 clean": (1, "tabicl_wofost:scm_v3_clean"),
    "SCM v3 + noise": (1, "tabicl_wofost:scm_v3_noise"),
    "WOFOST + noise": (1, "tabicl_wofost:wofost_noise"),
}
METRICS = ["nrmse", "spatial_r", "temporal_r", "anomaly_r"]
EFFECTS = [("SCM v3 clean", "WOFOST exp_8 (clean)"), ("SCM v3 + noise", "WOFOST + noise"), ("SCM v3 + noise", "SCM v3 clean"),
           ("WOFOST + noise", "WOFOST exp_8 (clean)"), ("SCM v3 clean", "TabICL default"), ("WOFOST exp_8 (clean)", "TabICL default"),
           ("SCM v3 + noise", "TabICL default"), ("WOFOST + noise", "TabICL default")]


def task_runs(r, exps):
    out = {}
    for label, (which, setting) in RUNS.items():
        d = r[(r.experiment == exps[which]) & (r.setting == setting)].copy()
        if d.empty:
            print(f"**Missing run: {label} ({exps[which]}, {setting}); check its job log.**\n")
            continue
        d["seed"] = d["seed"].fillna(0)
        out[label] = d
    countries = sorted(set.intersection(*[set(d.country) for d in out.values()]))
    return {k: d[d.country.isin(countries)] for k, d in out.items()}, countries


def main():
    r = pd.read_csv("results/runs.csv")
    print("# Generalisation of the exp_23 priors (maize US SN ZA, EU wheat)\n")
    print("Inference only (no retraining): the exp_8 and exp_23 checkpoints (`last.pt`, seeds 0-2) and default TabICL on the exp_20 tasks,")
    print("CY-Bench walk-forward, single pass. TabICL default and exp_8 clean are the exp_11 / exp_12 runs; the exp_23 checkpoints were")
    print("run as exp_23_new_regions / exp_23_wheat. Tables: `experiments/agro_prior/generalization_v3.py` on results/runs.csv.")
    print("± = sd over 3 pretraining seeds (TabICL default: deterministic, 1 run). se = standard error of the difference of the seed means")
    print("(seed noise only, not countries or years); |diff| < 2 se is marked *within seed noise*.\n")
    interp = "experiments/agro_prior/exp_23_scm_v3/generalization_interpretation.md"  # hand-written, kept when the tables are rebuilt
    if os.path.exists(interp):
        print(open(interp).read())
    for task, exps in TASKS.items():
        runs, countries = task_runs(r, exps)
        print(f"## {task}\n\nCountries ({len(countries)}): {' '.join(countries)}\n")
        per_seed = {k: d.groupby("seed")[METRICS].mean() for k, d in runs.items()}
        rows = [{"run": k, "seeds": len(s), **{m: f"{s[m].mean():.4f} ± {(s[m].std(ddof=1) if len(s) > 1 else 0):.4f}" for m in METRICS}}
                for k, s in per_seed.items()]
        print("### Mean over countries\n\n" + md(pd.DataFrame(rows).set_index("run")) + "\n")
        nr = pd.DataFrame({k: d.groupby("country")["nrmse"].mean() for k, d in runs.items()}).T.round(3)
        nr.index.name = "NRMSE"
        print("### Per-country NRMSE (mean over seeds)\n\n" + md(nr) + "\n")
        rows = []
        for a, b in EFFECTS:
            if a not in per_seed or b not in per_seed:
                continue
            row = {"a - b": f"{a} - {b}"}
            for m in METRICS:
                sa, sb = per_seed[a][m], per_seed[b][m]
                diff = sa.mean() - sb.mean()
                se = np.sqrt(np.nan_to_num(sa.std(ddof=1)) ** 2 / len(sa) + np.nan_to_num(sb.std(ddof=1)) ** 2 / len(sb))
                tag = "within seed noise" if se > 0 and abs(diff) < 2 * se else ""
                row[m] = f"{diff:+.4f} ({abs(diff) / se:.1f} se) {tag}".strip() if se > 0 else f"{diff:+.4f}"
            ca, cb = runs[a].groupby("country")["nrmse"].mean(), runs[b].groupby("country")["nrmse"].mean()
            row["countries a lower NRMSE"] = f"{int(((ca - cb).reindex(countries) < 0).sum())}/{len(countries)}"
            rows.append(row)
        print("### Effects (a - b; NRMSE: negative = a better; r: positive = a better)\n\n" + md(pd.DataFrame(rows).set_index("a - b")) + "\n")


if __name__ == "__main__":
    main()

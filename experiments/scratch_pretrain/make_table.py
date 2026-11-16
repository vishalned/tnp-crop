"""One table of every exp_14 run (and the references): what was pretrained on, model size, learning rate, steps, and the CY-Bench / WOFOST results.

    uv run python -m experiments.scratch_pretrain.make_table      # -> results_table.csv, results_table.md

Settings come from each run's saved config.json (results/training/), results from results/runs.csv (collect_results), so nothing is typed by hand.
CY-Bench numbers = mean over the 18 European countries (per pretraining seed, then over seeds); `nrmse_vs_*` = reduction in NRMSE (%, positive = better).
"""

import glob
import json
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
EU = ["AT", "BE", "BG", "CZ", "DE", "DK", "EL", "ES", "FR", "HR", "HU", "IT", "LT", "NL", "PL", "RO", "SE", "SK"]
PARAMS = {"mini": 3.08, "small": 6.44, "base": 28.56}
METRICS = ["nrmse", "spatial_r", "temporal_r", "anomaly_r"]


def cybench(runs: pd.DataFrame, experiment: str, setting: str) -> dict:
    d = runs[(runs.experiment == experiment) & (runs.setting == setting) & runs.country.isin(EU)]
    if d.empty:
        return {}
    per_seed = d.groupby("seed", dropna=False)[METRICS].mean()  # mean over countries for each seed
    return {**per_seed.mean().to_dict(), "n_countries": d.country.nunique(), "n_seeds": len(per_seed)}


def val_and_hours(run_dir: str) -> dict:
    log = pd.read_csv(f"{run_dir}/log.csv")
    val = log.dropna(subset=["val_rmse"])
    return {"wofost_val_rmse": val.val_rmse.iloc[-1], "wofost_val_r2": val.val_r2.iloc[-1], "train_hours": round(log.seconds.iloc[-1] / 3600, 1)}


def main():
    runs = pd.read_csv(f"{ROOT}/results/runs.csv")
    rows = [
        {"run": "Average yield", "init": "none", "pretraining_data": "none (statistical baseline)", "model": "-", "params_M": None, "lr": None, "steps": None,
         **cybench(runs, "cybench_dashboard", "average_yield:dashboard")},
        {"run": "TabICL default", "init": "official weights", "pretraining_data": "SCM prior (official, 500k+ steps)", "model": "base", "params_M": PARAMS["base"],
         "lr": None, "steps": None, **cybench(runs, "exp_1_eu_grid_dense_omfix", "tabicl:tabicl_default_single")},
    ]
    ours = {"run": "Continued, ours (exp_8)", "init": "official weights", "pretraining_data": "WOFOST (exp_8 table)", "model": "base", "params_M": PARAMS["base"],
            "lr": 1e-5, "steps": 2000, "seed": "0,1,2", **cybench(runs, "exp_8_irrigation_map_tsum", "tabicl_wofost:wofost")}
    rows.append(ours)
    for path in sorted(glob.glob(f"{ROOT}/results/training/exp_14_scratch/*/config.json")):
        run_dir = os.path.dirname(path)
        c = json.load(open(path))
        tag = os.path.basename(run_dir).rsplit("_seed", 1)[0]  # e.g. small_wofost_lr3e-4_50k
        size = c["model"]["size"]
        rows.append({
            "run": f"Scratch {tag}", "init": "random (from scratch)", "pretraining_data": "SCM prior (same shapes as WOFOST batches)" if c["source"]["prior_fraction"] == 1 else "WOFOST (exp_8 table)",
            "model": size, "params_M": PARAMS[size], "lr": c["recipe"]["lr"], "_order": (size != "mini", c["source"]["prior_fraction"] != 1, -c["recipe"]["lr"], c["recipe"]["steps"]), "steps": c["recipe"]["steps"], "seed": c["seed"],
            **cybench(runs, "exp_14_scratch", f"tabicl_wofost:{tag}"), **val_and_hours(run_dir)})
    df = pd.DataFrame(rows)
    df["_order"] = df["_order"].map(lambda o: o if isinstance(o, tuple) else (-1, 0, 0, 0))  # references first, then mini, small; SCM before WOFOST; lr high to low
    df = df.sort_values("_order", key=lambda col: col.map(lambda o: o)).reset_index(drop=True)
    ref = {name: df.loc[df.run == name, "nrmse"].iloc[0] for name in ["Average yield", "TabICL default"]}
    df["nrmse_vs_average_pct"] = 100 * (1 - df.nrmse / ref["Average yield"])
    df["nrmse_vs_default_tabicl_pct"] = 100 * (1 - df.nrmse / ref["TabICL default"])
    cols = ["run", "init", "pretraining_data", "model", "params_M", "lr", "steps", "seed", "nrmse_vs_average_pct", "nrmse_vs_default_tabicl_pct", "nrmse",
            "spatial_r", "temporal_r", "anomaly_r", "wofost_val_rmse", "wofost_val_r2", "train_hours", "n_countries", "n_seeds"]
    df = df[cols]
    df["lr"] = df["lr"].map(lambda v: "" if pd.isna(v) else f"{v:.0e}".replace("e-0", "e-"))  # 8e-04 -> 8e-4
    df["steps"] = df["steps"].map(lambda v: "" if pd.isna(v) else str(int(v)))
    df.round(3).to_csv(f"{HERE}/results_table.csv", index=False)
    pretty = df.copy()
    for col in ["nrmse_vs_average_pct", "nrmse_vs_default_tabicl_pct"]:
        pretty[col] = pretty[col].map(lambda v: "" if pd.isna(v) else f"{v:+.1f}")
    for col in ["nrmse", "spatial_r", "temporal_r", "anomaly_r", "wofost_val_rmse", "wofost_val_r2"]:
        pretty[col] = pretty[col].map(lambda v: "" if pd.isna(v) else f"{v:.2f}")
    pretty = pretty.fillna("").astype(str).replace({"nan": "", "None": ""})
    lines = ["| " + " | ".join(pretty.columns) + " |", "|" + "---|" * len(pretty.columns)]
    lines += ["| " + " | ".join(r) + " |" for r in pretty.values.tolist()]
    open(f"{HERE}/results_table.md", "w").write("\n".join(lines) + "\n")
    print(df.round(2).to_string())


if __name__ == "__main__":
    main()

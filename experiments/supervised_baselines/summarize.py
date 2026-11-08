"""Per-run metrics of the tuned supervised baselines (run in the benchmark's poetry env, which has cybench):

    source /home/vnedungadi/AgML-CY-Bench-Modeling/cybench/runs/tabicl_wofost/env.sh && cd $BENCH_DIR && \
        poetry run python /gpfs/home2/vnedungadi/tnp-crop/experiments/supervised_baselines/summarize.py <experiment folder>

Like cybench/runs/tabicl_wofost/summarize_exp.py (walk-forward predictions of all forecast years pooled, then the benchmark's metrics) but per repetition seed: the
walk-forward fits every year with REPS seeds (folders <year>/<seed>/test_preds.csv), so each seed gives one row; `seed` is the repetition index (0..REPS-1) and the
setting is "<model>:<tag>". Writes per_run.csv (the format analysis/collect_results.py reads) and summary.csv into the folder.
"""

import re
import sys
from pathlib import Path

import pandas as pd

from cybench.evaluation.aggregated_metrics import compute_report_metrics

METRICS = {"region_year.nrmse": "nrmse", "region_year.r2": "r2", "spatial.r_aggregate": "spatial_r",
           "temporal.r_aggregate": "temporal_r", "anomaly.r_pooled": "anomaly_r"}


def main(root: str) -> None:
    root = Path(root)
    rows = []
    for run_dir in sorted(root.glob("*/walk_forward")):
        name = run_dir.parent.name
        m = re.match(r"(?P<crop>[a-z]+)_(?P<country>[A-Z]{2})_(?P<model>.+?)_eos_(?P<tag>.+)$", name)
        if not m:
            print(f"skipping {name}")
            continue
        years = [y for y in sorted(run_dir.iterdir()) if y.is_dir() and any(y.glob("*/test_preds.csv"))]
        seeds = sorted({int(p.parent.name) for y in years for p in y.glob("*/test_preds.csv")})
        complete = [s for s in seeds if all((y / str(s) / "test_preds.csv").exists() for y in years)]
        if not years or not complete:
            print(f"skipping {name}: no complete repetition")
            continue
        for i, s in enumerate(complete):
            df = pd.concat([pd.read_csv(y / str(s) / "test_preds.csv") for y in years], ignore_index=True)
            flat = pd.json_normalize(compute_report_metrics(df, "targets", "preds"), sep=".").iloc[0]
            rows.append({"country": m["country"], "setting": f"{m['model']}:{m['tag']}", "seed": i, "n_region_years": len(df),
                         **{short: flat.get(key) for key, short in METRICS.items()}})
        print(f"{name}: {len(years)} forecast years, {len(complete)} seeds")
    runs = pd.DataFrame(rows)
    runs.to_csv(root / "per_run.csv", index=False)
    cols = list(METRICS.values())
    g = runs.groupby(["country", "setting"])
    summary = g[cols].mean().join(g[cols].std().add_suffix("_sd")).join(g.size().rename("n_seeds")).join(g["n_region_years"].first()).reset_index()
    summary.to_csv(root / "summary.csv", index=False)
    print(summary.groupby("setting")[cols].mean().to_string(float_format="%.4f"))


if __name__ == "__main__":
    main(sys.argv[1])

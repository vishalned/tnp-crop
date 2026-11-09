"""Published CY-Bench results of the statistical baseline (average_yield) and the process-based model (lpjml_bc), maize, end of season, walk-forward, from the
public dashboard (https://wur-ai.github.io/AgML-CY-Bench-dashboard/): nothing is run. The per-country dashboard pages embed their metric records
({model, view, metric, value, n_samples}); this writes them for the 18 European countries in the layout of the benchmark's per_run.csv
(country, setting, seed, n_region_years, nrmse, r2, spatial_r, temporal_r, anomaly_r), so analysis/collect_results.py reads them like our own runs:

    uv run python -m experiments.cybench_dashboard.fetch      # needs internet (login node)

The metrics are the benchmark's own (same function as our runs): region_year nrmse and r2, spatial r_agg, temporal r_agg, anomaly r_pooled.
"""

import json
import re
import urllib.request
from pathlib import Path

import pandas as pd

BASE = "https://wur-ai.github.io/AgML-CY-Bench-dashboard/"
COUNTRIES = "NL FR DE PL ES IT AT BE BG CZ DK EL HR HU LT RO SE SK".split()
MODELS = {"average_yield": "average_yield:dashboard", "lpjml_bc": "lpjml_bc:dashboard", "trend": "trend:dashboard"}
KEYS = {("region_year", "nrmse"): "nrmse", ("region_year", "r2"): "r2", ("spatial", "r_agg"): "spatial_r",
        ("temporal", "r_agg"): "temporal_r", ("anomaly", "r_pooled"): "anomaly_r"}
OUT = Path("/projects/prjs1788/tnp-crop/cybench_output/cybench_dashboard")


def fetch(url: str) -> str:
    return urllib.request.urlopen(url, timeout=120).read().decode()


def main():
    index = fetch(BASE)
    data = json.loads(re.search(r"const DATA = (\{.*?\});\n", index, re.S).group(1))
    pages = {c["cc"]: c["eos"] for c in data["countries"] if c["cc"] in COUNTRIES}
    rows = []
    for cc in COUNTRIES:
        html = fetch(BASE + pages[cc])
        records = []
        decoder = json.JSONDecoder()
        for m in re.finditer(r'\{"model": "(?:average_yield|lpjml_bc|trend)", "dataset": "maize_%s"' % cc, html):
            records.append(decoder.raw_decode(html, m.start())[0])
        for model, setting in MODELS.items():
            r = [x for x in records if x["model"] == model]
            if not r:
                print(f"{cc}: no {model}")
                continue
            row = {"country": cc, "setting": setting, "seed": None, "n_region_years": r[0]["n_samples"]}
            for x in r:
                if (x["view"], x["metric"]) in KEYS:
                    row[KEYS[(x["view"], x["metric"])]] = x["value"]
            rows.append(row)
        print(cc, "ok")
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)[["country", "setting", "seed", "n_region_years", "nrmse", "r2", "spatial_r", "temporal_r", "anomaly_r"]]
    df.to_csv(OUT / "per_run.csv", index=False)
    print(df.groupby("setting")[["nrmse", "r2", "temporal_r", "anomaly_r"]].agg(["mean", "count"]).round(3).to_string())


if __name__ == "__main__":
    main()

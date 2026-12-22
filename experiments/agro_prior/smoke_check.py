"""Smoke check of an SCM table against the WOFOST table on the same locations (step 2; the full checks are step 3).

1. Format: `cybench_features` gives the same feature names, in the same order, for the SCM and the WOFOST table.
2. Per country: yield, harvested / partial-yield / matured shares, end reasons, season length, LAImax, irrigation,
   mean ssm/rsm over the window; WOFOST alongside.
3. Spin-up sensitivity: two SCM runs that differ only in the soil fill on 1 October (0 vs 1 of AWC): difference in
   ssm/rsm on the first window day (SOS - 60) and in yield.

    uv run python -m experiments.agro_prior.smoke_check --scm <dir>/scm_maize_daily.parquet \
        --fill0 <dir0>/scm_maize_daily.parquet --fill1 <dir1>/scm_maize_daily.parquet \
        --wofost /projects/prjs1788/tnp-crop/wofost_eu_grid_dense_omfix/processed/wofost_maize_daily.parquet --out experiments/agro_prior/smoke
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from nanotabicl.cybench_features import cybench_features


def md(df, index=True):
    """Markdown table without tabulate."""
    df = df.reset_index() if index else df
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    rule = "|" + "---|" * len(df.columns)
    body = ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([head, rule] + body)


def daily(df, name):
    return df[sorted(c for c in df if c.startswith(f"{name}_d"))].to_numpy(float)


def per_country(df, source):
    fpar = daily(df, "fpar") / 100.0
    k = df["scm_k_ext"].to_numpy() if "scm_k_ext" in df else 0.6  # WOFOST fpar uses KDIF = 0.6
    lai = -np.log(np.clip(1 - np.nanmax(fpar, axis=1), 1e-6, 1)) / k
    out = pd.DataFrame({
        "country": df["base_country"] if "base_country" in df else df["country"],
        "yield": df["yield_t_per_ha"], "season_length": df["season_length_days"], "lai_max": lai,
        "ssm": np.nanmean(daily(df, "ssm"), axis=1), "rsm": np.nanmean(daily(df, "rsm"), axis=1),
        "matured": df["reached_maturity"].astype(bool),
        "harvested": df["harvested"].astype(bool) if "harvested" in df else df["reached_maturity"].astype(bool),
        "irrigated": df["irrigated"].astype(bool) if "irrigated" in df else False,
        "irrigation_mm": df["irrigation_mm"] if "irrigation_mm" in df else 0.0,
    })
    used = out[out["harvested"]]
    g = used.groupby("country")
    summary = pd.DataFrame({
        "n": out.groupby("country").size(),
        "harvested_share": out.groupby("country")["harvested"].mean(),
        "partial_share": out.groupby("country").apply(lambda x: (x["harvested"] & ~x["matured"]).mean()),
        "yield_mean": g["yield"].mean(), "yield_q05": g["yield"].quantile(0.05), "yield_q95": g["yield"].quantile(0.95),
        "season_len_med": g["season_length"].median(), "lai_max_med": g["lai_max"].median(),
        "ssm_mean": g["ssm"].mean(), "rsm_mean": g["rsm"].mean(),
        "irrigated_share": out.groupby("country")["irrigated"].mean(), "irrigation_mm": g["irrigation_mm"].mean(),
    })
    summary.columns = [f"{source}_{c}" for c in summary.columns]
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scm", required=True)
    parser.add_argument("--fill0")
    parser.add_argument("--fill1")
    parser.add_argument("--wofost", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    lines = ["# SCM smoke check", ""]

    scm = pd.read_parquet(args.scm)
    sites = sorted(scm["site_index"].unique().tolist())
    wof = pq.read_table(args.wofost, filters=[("location_index", "in", sites)]).to_pandas()
    _, names_scm = cybench_features(scm, horizon="eos")
    _, names_wof = cybench_features(wof, horizon="eos")
    same = names_scm == names_wof
    lines += [f"- SCM rows: {len(scm)} ({len(sites)} locations); WOFOST rows on the same locations: {len(wof)}",
              f"- CY-Bench features: SCM {len(names_scm)}, WOFOST {len(names_wof)}; **identical names and order: {same}**"]
    if not same:
        lines.append(f"  - only SCM: {sorted(set(names_scm) - set(names_wof))}; only WOFOST: {sorted(set(names_wof) - set(names_scm))}")
    meta = json.load(open(args.scm.replace(".parquet", "_columns.json")))["generator"]
    lines.append(f"- runtime: {meta['runtime_s']:.0f} s for {len(scm)} seasons "
                 f"({1000 * meta['runtime_s'] / len(scm):.2f} ms per season, including I/O)")
    lines.append(f"- end reasons: {scm['end_reason'].value_counts().to_dict()}")

    table = per_country(scm, "scm").join(per_country(wof, "wofost"), how="outer")
    table.round(3).to_csv(os.path.join(args.out, "per_country.csv"))
    cols = ["scm_n", "scm_harvested_share", "scm_partial_share", "scm_yield_mean", "wofost_yield_mean", "scm_yield_q05",
            "scm_yield_q95", "wofost_yield_q05", "wofost_yield_q95", "scm_season_len_med", "wofost_season_len_med",
            "scm_lai_max_med", "wofost_lai_max_med", "scm_rsm_mean", "wofost_rsm_mean", "scm_ssm_mean", "wofost_ssm_mean",
            "scm_irrigated_share", "scm_irrigation_mm"]
    lines += ["", "## Per country (harvested seasons; yields t DM/ha)", "", md(table[cols].round(2)), ""]

    if args.fill0 and args.fill1:
        a, b = pd.read_parquet(args.fill0), pd.read_parquet(args.fill1)
        key = ["location_index", "sowing_year", "jitter_index"]
        m = a.merge(b, on=key, suffixes=("_0", "_1"))
        rows = []
        for name in ("ssm", "rsm"):
            d = (m[f"{name}_d000_1"] - m[f"{name}_d000_0"]).abs()
            rows.append((f"{name} at SOS-60 (mm)", d.mean(), d.quantile(0.95), (d / m[f"{name}_d000_1"]).mean()))
        dy = (m["yield_t_per_ha_1"] - m["yield_t_per_ha_0"]).abs()
        rows.append(("yield (t/ha)", dy.mean(), dy.quantile(0.95), (dy / m["yield_t_per_ha_1"].clip(lower=0.1)).mean()))
        sens = pd.DataFrame(rows, columns=["quantity", "mean |fill 1 - fill 0|", "95 %", "mean relative"])
        by_country = m.assign(d=(m["rsm_d000_1"] - m["rsm_d000_0"]).abs()).groupby("base_country_0")["d"].mean()
        lines += ["## Spin-up sensitivity (soil empty vs full on 1 October)", "", md(sens.round(3), index=False), "",
                  "rsm difference at SOS-60 by country (mm):", "", md(by_country.round(1).to_frame("mean |d rsm|")), ""]
    open(os.path.join(args.out, "summary.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

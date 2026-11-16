"""One figure with every exp_14 run and the references (from results_table.csv): NRMSE reduction vs average yield, temporal r and anomaly r.

    uv run python -m experiments.scratch_pretrain.make_summary_figure      # -> figures/summary.png
Colours: grey average yield, green default TabICL, blue = WOFOST pretraining, orange = SCM pretraining (lighter = lr 8e-4, the first attempt).
"""

import os

import matplotlib.pyplot as plt
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))


def label(r) -> str:
    if r["init"] != "random (from scratch)":
        return r["run"].replace(" (exp_8)", "")
    data = "SCM" if r["pretraining_data"].startswith("SCM") else "WOFOST"
    return f"{r['model'].capitalize()} {data}, lr {r['lr']}, {int(r['steps']) // 1000}k steps"


def colour(r) -> str:
    if r["run"] == "Average yield":
        return "#8d8d8d"
    if r["run"] == "TabICL default":
        return "#1baf7a"
    if r["run"].startswith("Continued"):
        return "#2a78d6"
    first_attempt = str(r["lr"]) == "8e-4"
    if r["pretraining_data"].startswith("SCM"):
        return "#f4b08f" if first_attempt else "#eb6834"
    return "#9cc3ee" if first_attempt else "#2a78d6"


def main():
    df = pd.read_csv(f"{HERE}/results_table.csv", keep_default_na=False, na_values=[""], dtype={"lr": str, "steps": str})
    panels = [("nrmse_vs_average_pct", "NRMSE reduction vs\naverage yield (%)", "{:+.1f}"), ("temporal_r", "Temporal r", "{:.2f}"), ("anomaly_r", "Anomaly r", "{:.2f}")]
    plt.rcParams.update({"font.size": 7.5, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(8.6, 4.2), sharey=True)
    ys = []
    y = 0
    for i, r in df.iterrows():  # a gap between the references, mini and small
        if i > 0 and r["model"] != df.loc[i - 1, "model"]:
            y += 0.6
        ys.append(-y)
        y += 1
    for ax, (col, title, fmt) in zip(axes, panels):
        ax.barh(ys, df[col], height=0.7, color=[colour(r) for _, r in df.iterrows()])
        ax.axvline(0, color="black", lw=0.6)
        span = df[col].abs().max()
        for yy, v in zip(ys, df[col]):
            ax.text(v + (0.02 if v >= 0 else -0.02) * span, yy, fmt.format(v), va="center", ha="left" if v >= 0 else "right", fontsize=6.3)
        ax.set_title(title, fontsize=7.5, loc="left")
        ax.tick_params(axis="y", length=0)
        lo, hi = min(0, df[col].min()), max(0, df[col].max())
        ax.set_xlim(lo - 0.18 * (hi - lo) if lo < 0 else 0, hi + 0.2 * (hi - lo))
    axes[0].set_yticks(ys, [label(r) for _, r in df.iterrows()], fontsize=6.8)
    fig.text(0.01, 0.01, "CY-Bench maize, 18 European countries, walk-forward, mean over countries. From-scratch runs: 1 seed, one stage, tables up to 4,096 rows; "
             "mini 3.1M, small 6.4M parameters.", fontsize=6, color="#6b6b6b")
    os.makedirs(f"{HERE}/figures", exist_ok=True)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(f"{HERE}/figures/summary.png", dpi=300, bbox_inches="tight")
    print("wrote figures/summary.png")


if __name__ == "__main__":
    main()

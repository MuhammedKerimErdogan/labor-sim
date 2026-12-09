"""Generate publication-grade Figure 1 (Experiment 1 JSD vs null benchmarks & optimism gap)."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SUMMARY = ROOT / "results" / "survey" / "main" / "report" / "summary_by_model.csv"
NULLS = ROOT / "results" / "survey" / "main" / "null_jsd.csv"
OUT = ROOT.parent / "manuscript_v4" / "figures" / "fig_exp1.pdf"

ORDER = ["llama-base", "llama-instruct", "mistral-base", "mistral-instruct", "qwen-instruct"]
LABELS = ["Llama base", "Llama instruct", "Mistral base", "Mistral instruct", "Qwen instruct"]
COLORS = ["#7aa6c8", "#1f5f99", "#e0a067", "#b84b0c", "#4c8a5b"]


def main() -> None:
    df = pd.read_csv(SUMMARY).set_index("model").loc[ORDER]
    nulls = pd.read_csv(NULLS)
    all_n = nulls[nulls["subgroup_var"] == "all"]
    uni = float(all_n["uniform"].mean())
    marg = float(all_n["marginal_sampled"].mean())

    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.6), sharey=True)
    y = np.arange(len(ORDER))

    # Left: JSD with 95% CIs and null benchmarks
    x1 = df["jsd_all"].to_numpy()
    err1 = np.vstack([x1 - df["jsd_all_lo"].to_numpy(), df["jsd_all_hi"].to_numpy() - x1])
    ax1.barh(y, x1, color=COLORS, height=0.68, zorder=3)
    ax1.errorbar(x1, y, xerr=err1, fmt="none", ecolor="#111111", elinewidth=1.2, capsize=2.5, zorder=4)
    ax1.axvline(uni, color="#222222", linestyle="--", linewidth=1.2, zorder=5)
    ax1.axvline(marg, color="#666666", linestyle=":", linewidth=1.2, zorder=5)
    ax1.text(uni + 0.006, -0.52, f"Uniform ({uni:.3f})", fontsize=8.5, color="#222222", va="bottom")
    ax1.text(marg + 0.006, -0.52, f"Marginal ({marg:.3f})", fontsize=8.5, color="#555555", va="bottom")
    ax1.set_yticks(y)
    ax1.set_yticklabels(LABELS)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 0.43)
    ax1.set_xlabel("Jensen\u2013Shannon distance to Pew (base 2)")
    ax1.grid(axis="x", color="#e3e3e3", linewidth=0.7, zorder=0)
    ax1.set_ylim(len(ORDER) - 0.35, -0.95)

    # Right: Optimism gap (4 feeling items) with 95% CIs
    x2 = df["gap_feelings"].to_numpy()
    err2 = np.vstack([x2 - df["gap_feelings_lo"].to_numpy(), df["gap_feelings_hi"].to_numpy() - x2])
    ax2.barh(y, x2, color=COLORS, height=0.68, zorder=3)
    ax2.errorbar(x2, y, xerr=err2, fmt="none", ecolor="#111111", elinewidth=1.2, capsize=2.5, zorder=4)
    ax2.axvline(0.0, color="#222222", linewidth=0.9, zorder=2)
    ax2.set_xlim(0, 0.43)
    ax2.set_xlabel("Optimism gap on feeling items (agent \u2212 Pew)")
    ax2.grid(axis="x", color="#e3e3e3", linewidth=0.7, zorder=0)

    fig.tight_layout(w_pad=1.6)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, bbox_inches="tight")
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()

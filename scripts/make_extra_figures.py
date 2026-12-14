"""Generate two additional publication-grade figures for Information Processing & Management (VSI: AINet):
1. fig_mechanisms.pdf: 10-seed worker decision mixes (Search / Upskill / Switch) & Planned vs. Filled hires.
2. fig_baselines_oews.pdf: Random Forest feature importance & 82-cell OEWS comparison (MAE & Spearman rho).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
FS = ROOT.parent / "final_summary"
OUT_DIR = ROOT.parent / "manuscript_v5_ipm" / "figures"

MODELS = ["llama-base", "llama-instruct", "mistral-base", "mistral-instruct", "qwen-instruct"]
LABELS = {
    "random-forest": "Random Forest",
    "rule": "Rule baseline",
    "llama-base": "Llama base",
    "llama-instruct": "Llama instruct",
    "mistral-base": "Mistral base",
    "mistral-instruct": "Mistral instruct",
    "qwen-instruct": "Qwen instruct",
}
COLORS = {
    "random-forest": "#2b7a5b",
    "rule": "#777777",
    "llama-base": "#7aa6c8",
    "llama-instruct": "#1f5f99",
    "mistral-base": "#e0a067",
    "mistral-instruct": "#b84b0c",
    "qwen-instruct": "#4c8a5b",
}


def make_fig_mechanisms() -> None:
    mech = pd.read_csv(FS / "exp2_all" / "mechanisms_and_fallbacks.csv").set_index("model")
    proj = json.loads((ROOT / "api" / "static" / "project.json").read_text(encoding="utf-8"))
    rfun = proj["exp2"]["rule"]["funnel"]
    r_tot = max(1.0, rfun["u_search"] + rfun["u_upskill"] + rfun["u_switch_occupation"])

    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.1), gridspec_kw={"width_ratios": [1.08, 1.0]})

    # Panel (a): 100% stacked horizontal bars of unemployed worker action mix (aligned 1-to-1 with Panel b)
    order_a = MODELS
    search_v = [100.0 * mech.loc[m, "unemployed_search"] for m in MODELS]
    upsk_v = [100.0 * mech.loc[m, "unemployed_upskill"] for m in MODELS]
    swit_v = [100.0 * mech.loc[m, "unemployed_switch_occupation"] for m in MODELS]

    y = np.arange(len(order_a))
    ax1.barh(y, search_v, height=0.56, color="#1f5f99", label="Search", zorder=3)
    ax1.barh(y, upsk_v, left=search_v, height=0.56, color="#d97706", label="Upskill (exits pool)", zorder=3)
    left_sw = [a + b for a, b in zip(search_v, upsk_v)]
    ax1.barh(y, swit_v, left=left_sw, height=0.56, color="#7b5ea7", label="Switch occupation", zorder=3)

    for yi, sv, uv, wv in zip(y, search_v, upsk_v, swit_v):
        if sv >= 12:
            ax1.text(sv / 2, yi, f"{sv:.0f}%", ha="center", va="center", color="white", fontsize=8.0, fontweight="bold", zorder=4)
        if uv >= 12:
            ax1.text(sv + uv / 2, yi, f"{uv:.0f}%", ha="center", va="center", color="white", fontsize=8.0, fontweight="bold", zorder=4)
        if wv >= 12:
            ax1.text(sv + uv + wv / 2, yi, f"{wv:.0f}%", ha="center", va="center", color="white", fontsize=8.0, fontweight="bold", zorder=4)

    ax1.set_yticks(y)
    ax1.set_yticklabels([LABELS[m] for m in order_a])
    ax1.invert_yaxis()
    ax1.set_xlim(0, 100)
    ax1.set_xlabel("Share of unemployed worker decisions (%)")
    ax1.set_title("(a) Logged unemployed worker actions", fontsize=10.2, fontweight="bold", loc="left", pad=18)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, 1.08), ncol=3, frameon=False, fontsize=7.8, handlelength=1.1, columnspacing=0.8)
    ax1.grid(axis="x", color="#e5e5e5", linewidth=0.7, zorder=0)

    # Panel (b): Planned vs. Filled hires per 13-quarter run (mean across 10 seeds)
    order_b = MODELS
    yb = np.arange(len(order_b))
    planned = [float(mech.loc[m, "hires_planned"]) for m in order_b]
    filled = [float(mech.loc[m, "hires_filled"]) for m in order_b]

    ax2.barh(yb, planned, height=0.56, color="#d0d4dc", edgecolor="#888888", linewidth=0.7, label="Planned hires", zorder=2)
    ax2.barh(yb, filled, height=0.56, color=[COLORS[m] for m in order_b], alpha=0.92, label="Filled hires", zorder=3)

    for yi, p, f in zip(yb, planned, filled):
        rate = 100.0 * f / max(1.0, p)
        ax2.text(p + 35, yi, f"{f:,.0f} / {p:,.0f} ({rate:.0f}%)", va="center", fontsize=8.0, color="#222222")

    ax2.set_yticks(yb)
    ax2.set_yticklabels([LABELS[m] for m in order_b])
    ax2.invert_yaxis()
    ax2.set_xlim(0, 3150)
    ax2.set_xlabel("Hires per 13-quarter run (10-seed mean, n = 2,000)")
    ax2.set_title("(b) Employer hiring funnel: planned vs. filled", fontsize=10.2, fontweight="bold", loc="left", pad=18)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, 1.08), ncol=2, frameon=False, fontsize=7.8, handlelength=1.2)
    ax2.grid(axis="x", color="#e5e5e5", linewidth=0.7, zorder=0)

    fig.tight_layout()
    out = OUT_DIR / "fig_mechanisms.pdf"
    fig.savefig(out, bbox_inches="tight")
    print(f"Saved {out}")


def make_fig_baselines_oews() -> None:
    proj = json.loads((ROOT / "api" / "static" / "project.json").read_text(encoding="utf-8"))
    imp = proj["baselines"]["random_forest"]["all_features"]["importance"]
    cl = pd.DataFrame(proj["exp2"]["cell_level"])

    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.1), gridspec_kw={"width_ratios": [1.05, 1.05]})

    # Panel (a): Random Forest feature importance (top 8 features)
    name_map = {
        "pctl_eloundou": "Eloundou exposure",
        "pctl_microsoft": "Microsoft exposure",
        "pctl_aioe": "AIOE exposure",
        "log_wage": "Log median wage",
        "automation_share": "Automation share",
        "pctl_anthropic": "Anthropic exposure",
        "n_tasks": "O*NET task count",
        "major_group_51": "SOC 51 (Production)",
    }
    items = [(name_map.get(k, k), v) for k, v in list(imp.items())[:8]]
    labs = [k for k, _ in items]
    vals = [v * 100.0 for _, v in items]
    cols = ["#1f5f99" if "exposure" in k else "#2b7a5b" if k in ("Log median wage", "Automation share", "O*NET task count") else "#888888" for k in labs]
    y1 = np.arange(len(labs))
    ax1.barh(y1, vals, height=0.58, color=cols, alpha=0.88, zorder=3)
    for yi, v in zip(y1, vals):
        ax1.text(v + 0.4, yi, f"{v:.1f}%", va="center", fontsize=8.0, color="#222222")
    ax1.set_yticks(y1)
    ax1.set_yticklabels(labs)
    ax1.invert_yaxis()
    ax1.set_xlim(0, max(vals) * 1.25)
    ax1.set_xlabel("Random Forest feature importance (%)")
    ax1.set_title("(a) Random Forest drivers (OEWS 2022–2025)", fontsize=10.2, fontweight="bold", loc="left", pad=10)
    ax1.grid(axis="x", color="#e5e5e5", linewidth=0.7, zorder=0)

    # Panel (b): Eloundou occupation-cell MAE (bars) + Spearman rho annotation
    order = ["random-forest", "rule", "llama-base", "llama-instruct", "mistral-base", "mistral-instruct", "qwen-instruct"]
    cl_i = cl.set_index("model").loc[order]
    y2 = np.arange(len(order))
    maes = cl_i["mae"].to_numpy()
    rhos = cl_i["spearman"].to_numpy()

    ax2.barh(y2, maes, height=0.58, color=[COLORS[m] for m in order], alpha=0.88, zorder=3)
    for yi, m_v, r_v in zip(y2, maes, rhos):
        ax2.text(m_v + 0.025, yi, f"{m_v:.3f} ($\\rho={r_v:+.2f}$)", va="center", fontsize=8.0, color="#222222")

    ax2.set_yticks(y2)
    ax2.set_yticklabels([LABELS[m] for m in order])
    ax2.invert_yaxis()
    ax2.set_xlim(0, 1.48)
    ax2.set_xlabel("Mean absolute error in cell log emp. change (lower = better)")
    ax2.set_title("(b) Occupation-cell forecast error vs. BLS OEWS", fontsize=10.2, fontweight="bold", loc="left", pad=10)
    ax2.grid(axis="x", color="#e5e5e5", linewidth=0.7, zorder=0)

    fig.tight_layout()
    out = OUT_DIR / "fig_baselines_oews.pdf"
    fig.savefig(out, bbox_inches="tight")
    print(f"Saved {out}")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    make_fig_mechanisms()
    make_fig_baselines_oews()


if __name__ == "__main__":
    main()

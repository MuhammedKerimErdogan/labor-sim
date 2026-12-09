"""Generate publication-grade Figure 2 (DiD) and Figure 3 (Employment rate) from n=2000 Experiment 2 runs.

Usage:
    python scripts/make_exp2_figures.py --runs-csv <exp2_rerun/runs.csv> --quarterly-csv <exp2_rerun/quarterly_emp.csv> \
        --out-dir <manuscript_v4/figures>
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
ORDER = ["llama-base", "llama-instruct", "mistral-base", "mistral-instruct", "qwen-instruct"]
LABELS = ["Llama base", "Llama instruct", "Mistral base", "Mistral instruct", "Qwen instruct"]
COLORS = ["#7aa6c8", "#1f5f99", "#e0a067", "#b84b0c", "#4c8a5b"]


def make_fig_did(runs: pd.DataFrame, cps_row: pd.Series, rule_row: pd.Series, out_path: Path) -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    fig, ax = plt.subplots(figsize=(8.6, 4.2))

    # CPS 95% person-clustered CI band + dashed line
    cps_val = float(cps_row["cps_change"]) * 100
    cps_lo = float(cps_row["ci_lo"]) * 100
    cps_hi = float(cps_row["ci_hi"]) * 100
    ax.axhspan(cps_lo, cps_hi, color="#c8dce8", alpha=0.55, zorder=1,
               label=f"CPS 95% cluster CI [{cps_lo:+.1f}, {cps_hi:+.1f}]")
    ax.axhline(cps_val, color="#111111", linestyle="--", linewidth=1.4, zorder=2,
               label=f"CPS observed ({cps_val:+.1f} pts)")

    # Rule baseline 95% CI band (n=2000, Eloundou, 100 seeds)
    r_mean = float(rule_row["did_mean"]) * 100
    r_half = 1.96 * float(rule_row["did_se"]) * 100
    ax.axhspan(r_mean - r_half, r_mean + r_half, color="#cccccc", alpha=0.55, zorder=1,
               label=f"Rule baseline ({r_mean:+.1f} \u00b1 {r_half:.1f}, n=2,000)")

    ax.axhline(0.0, color="#888888", linestyle=":", linewidth=0.8, zorder=1)

    rng = np.random.default_rng(42)
    for idx, (m, col) in enumerate(zip(ORDER, COLORS)):
        vals = runs[runs["model"] == m]["change"].dropna().to_numpy() * 100
        if not len(vals):
            continue
        jitter = rng.uniform(-0.11, 0.11, size=len(vals))
        ax.scatter(np.full(len(vals), idx) + jitter, vals, color=col, alpha=0.55,
                   s=26, edgecolors="none", zorder=3)
        mean = vals.mean()
        se = vals.std(ddof=1) / np.sqrt(len(vals)) if len(vals) > 1 else 0.0
        ax.hlines(mean, idx - 0.24, idx + 0.24, color=col, linewidth=2.4, zorder=5)
        if se > 0:
            ax.errorbar(idx, mean, yerr=1.96 * se, fmt="none", ecolor="#111111",
                        elinewidth=1.2, capsize=3.5, zorder=6)

    ax.set_xticks(range(len(ORDER)))
    ax.set_xticklabels(LABELS, rotation=12, ha="right")
    ax.set_ylabel("Young-worker DiD change, 2022Q4 \u2192 2025 (percentage points)")
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.7, zorder=0)
    ax.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    print(f"Saved {out_path}")


def make_fig_emp(quarterly: pd.DataFrame, cps_q: pd.Series, rule_q: pd.Series, out_path: Path) -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    fig, ax = plt.subplots(figsize=(8.8, 4.3))
    quarters = sorted(quarterly["quarter"].unique())
    x = np.arange(len(quarters))

    # CPS & Rule baseline
    ax.plot(x, [cps_q.get(q, np.nan) for q in quarters], color="#111111", linestyle="--",
            linewidth=2.0, label="CPS (ages 22\u201364)", zorder=6)
    ax.plot(x, [rule_q.get(q, np.nan) for q in quarters], color="#777777", linestyle="-",
            linewidth=1.8, label="Rule baseline (n=2,000)", zorder=5)

    for m, lab, col in zip(ORDER, LABELS, COLORS):
        g = quarterly[quarterly["model"] == m].groupby("quarter")["employment_rate"]
        mean = np.array([g.mean().get(q, np.nan) for q in quarters])
        sd = np.array([g.std().get(q, 0.0) for q in quarters])
        cnt = np.array([g.count().get(q, 1) for q in quarters])
        half = 1.96 * sd / np.sqrt(np.maximum(cnt, 1))
        ax.plot(x, mean, color=col, linewidth=2.0, label=lab, zorder=4)
        ax.fill_between(x, mean - half, mean + half, color=col, alpha=0.14, zorder=2)

    tick_idx = [i for i in range(0, len(quarters), 2)]
    ax.set_xticks(tick_idx)
    ax.set_xticklabels([quarters[i] for i in tick_idx])
    ax.set_ylim(0.20, 1.02)
    ax.set_yticks(np.arange(0.2, 1.05, 0.1))
    ax.set_ylabel("Employment rate")
    ax.grid(color="#e5e5e5", linewidth=0.7, zorder=0)
    ax.legend(loc="lower left", ncol=2, frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    print(f"Saved {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-csv", type=Path, required=True)
    ap.add_argument("--quarterly-csv", type=Path, required=True)
    ap.add_argument("--exposure", default="eloundou")
    ap.add_argument("--out-dir", type=Path, default=ROOT.parent / "manuscript_v4" / "figures")
    a = ap.parse_args()

    runs = pd.read_csv(a.runs_csv)
    runs = runs[(runs["exposure"] == a.exposure) & (runs["variant"] == "a")]
    quarterly = pd.read_csv(a.quarterly_csv)

    cps_ci = pd.read_csv(ROOT / "results" / "exp2" / "cps_did_cluster_ci.csv").set_index("exposure").loc[a.exposure]
    rule_s = pd.read_csv(ROOT / "results" / "exp2" / "rule_drift_summary.csv")
    rule_row = rule_s[(rule_s["exposure"] == a.exposure) & (rule_s["n_workers"] == 2000) & (rule_s["ai"] == True)].iloc[0]

    # CPS quarterly pooled employment rate
    cps_t = pd.read_csv(ROOT / "data" / "processed" / f"ipums_targets_{a.exposure}.csv")
    cps_t = cps_t[cps_t["quarter"] >= "2022Q4"]
    cps_grp = cps_t.groupby("quarter")[["emp_w", "pop_w"]].sum()
    cps_q = cps_grp["emp_w"] / cps_grp["pop_w"]

    # Rule baseline quarterly employment rate (10 seeds at n=2000 for smooth reference line)
    import sys
    sys.path.insert(0, str(ROOT))
    from labor_sim.config import load_config, resolve
    from labor_sim.sim.compare import employment_level
    from labor_sim.sim.engine import SimConfig, Simulation
    cfg = load_config()
    occ = pd.read_csv(resolve(cfg["paths"]["processed"]) / "occupations.csv", dtype={"soc": str})
    r_curves = [employment_level(Simulation(occ, SimConfig.from_dict(cfg["simulation"] | {"seed": s, "n_workers": 2000, "exposure_source": a.exposure})).run().metrics_frame()) for s in range(1, 21)]
    rule_q = pd.concat(r_curves, axis=1).mean(axis=1)

    a.out_dir.mkdir(parents=True, exist_ok=True)
    make_fig_did(runs, cps_ci, rule_row, a.out_dir / "fig_did.pdf")
    make_fig_emp(quarterly, cps_q, rule_q, a.out_dir / "fig_employment.pdf")


if __name__ == "__main__":
    main()

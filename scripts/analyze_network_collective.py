"""Collective dynamics, early-warning signals, and occupation-cell network analysis for Experiment 2.

Grounded strictly in the 50 verified 10-seed n=2,000 Eloundou LLM runs, 10-seed n=2,000 rule runs,
and BLS OEWS 2022->2025 ground truth across the 82 SOC-major-group x Eloundou-quintile nodes.

Outputs:
- paper_results/collective_network/quintile_cascade.csv
- paper_results/collective_network/network_metrics.csv
- paper_results/collective_network/early_warning_by_quarter.csv
- manuscript_v5_ipm/figures/fig_collective_network.pdf
"""
from __future__ import annotations

import pathlib
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = pathlib.Path(__file__).resolve().parent.parent
FS = ROOT.parent / "final_summary"
OUT_CSV = ROOT / "paper_results" / "collective_network"
OUT_FIG = ROOT.parent / "manuscript_v5_ipm" / "figures" / "fig_collective_network.pdf"

sys.path.insert(0, str(ROOT))
from labor_sim.config import load_config, resolve
from labor_sim.data.groups import occupation_groups
from labor_sim.sim.engine import SimConfig, Simulation

MODELS = ["llama-base", "llama-instruct", "mistral-base", "mistral-instruct", "qwen-instruct"]
LABELS = {
    "oews": "BLS OEWS (observed)",
    "rule": "Rule baseline (n=2,000)",
    "llama-base": "Llama base",
    "llama-instruct": "Llama instruct",
    "mistral-base": "Mistral base",
    "mistral-instruct": "Mistral instruct",
    "qwen-instruct": "Qwen instruct",
}
COLORS = {
    "oews": "#111111",
    "rule": "#777777",
    "llama-base": "#7aa6c8",
    "llama-instruct": "#1f5f99",
    "mistral-base": "#e0a067",
    "mistral-instruct": "#b84b0c",
    "qwen-instruct": "#4c8a5b",
}


def compute_rule_cells(occ: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    rows = []
    for s in range(1, 11):
        sim = Simulation(occ, SimConfig.from_dict(cfg["simulation"] | {"seed": s, "n_workers": 2000, "exposure_source": "eloundou"})).run()
        cdf = sim.cells_frame()
        q0 = cdf[cdf["quarter"] == cdf["quarter"].min()].set_index("cell")["employed"]
        q1 = cdf[cdf["quarter"] == cdf["quarter"].max()].set_index("cell")["employed"]
        for cell in q0.index.union(q1.index):
            rows.append({"model": "rule", "seed": s, "cell": cell, "emp0": float(q0.get(cell, 0.0)), "emp1": float(q1.get(cell, 0.0))})
    return pd.DataFrame(rows)


def network_stats_for_model(df_m: pd.DataFrame, model_name: str) -> dict:
    """Compute cross-cell synchronization, severe contraction rate, and inter-cell correlation network metrics."""
    # Per-cell mean log change across 10 seeds
    agg = df_m.groupby("cell")[["emp0", "emp1"]].mean()
    agg = agg[(agg["emp0"] >= 1.0) & (agg["emp1"] > 0)].copy()
    agg["log_chg"] = np.log(agg["emp1"] / agg["emp0"])
    agg["quintile"] = agg.index.str.extract(r"-q(\d)").astype(int)[0].to_numpy()
    agg["major"] = agg.index.str.split("-").str[0]

    # Per-seed matrix (seeds x active cells) for inter-cell shock correlation network
    active_cells = agg.index.tolist()
    sub = df_m[df_m["cell"].isin(active_cells)].copy()
    sub["log_chg"] = np.log((sub["emp1"] + 0.5) / (sub["emp0"] + 0.5))
    piv = sub.pivot_table(index="seed", columns="cell", values="log_chg")
    piv = piv.loc[:, piv.std() > 1e-8]
    corr = piv.corr().to_numpy()
    n_nodes = corr.shape[0]
    tri = corr[np.triu_indices(n_nodes, k=1)]
    pos_density = float((tri >= 0.50).mean()) if len(tri) else 0.0
    mean_abs_r = float(np.nanmean(np.abs(tri))) if len(tri) else 0.0
    mean_signed_r = float(np.nanmean(tri)) if len(tri) else 0.0

    # Same-quintile vs cross-quintile mean shock correlation (assortativity proxy)
    cols = piv.columns.tolist()
    qs = [int(c.split("-q")[1]) for c in cols]
    same_q, diff_q = [], []
    for i in range(n_nodes):
        for j in range(i + 1, n_nodes):
            val = corr[i, j]
            if np.isnan(val):
                continue
            if qs[i] == qs[j]:
                same_q.append(val)
            else:
                diff_q.append(val)

    # Quintile exposure gradient (Q5 mean - Q1 mean)
    q_means = agg.groupby("quintile")["log_chg"].mean()
    q5_minus_q1 = float(q_means.get(5, np.nan) - q_means.get(1, np.nan))
    # Severe contraction share (>18% loss, i.e., log_chg < -0.20) & decline share (log_chg < 0)
    severe_share = float((agg["log_chg"] < -0.20).mean())
    decline_share = float((agg["log_chg"] < 0.0).mean())
    # Gini / concentration of job losses across cells (Herfindahl / top-10 cell share of net loss)
    net_loss = np.maximum(0.0, agg["emp0"] - agg["emp1"])
    top10_loss_share = float(net_loss.nlargest(10).sum() / net_loss.sum()) if net_loss.sum() > 0 else 0.0

    return {
        "model": model_name,
        "active_cells": int(len(agg)),
        "mean_log_chg": round(float(agg["log_chg"].mean()), 4),
        "sd_log_chg": round(float(agg["log_chg"].std()), 4),
        "decline_cell_share": round(decline_share, 4),
        "severe_loss_cell_share": round(severe_share, 4),
        "q5_minus_q1_log_chg": round(q5_minus_q1, 4),
        "corr_net_pos_density_05": round(pos_density, 4),
        "corr_net_mean_abs_r": round(mean_abs_r, 4),
        "corr_net_mean_signed_r": round(mean_signed_r, 4),
        "same_quintile_r": round(float(np.mean(same_q)), 4) if same_q else np.nan,
        "diff_quintile_r": round(float(np.mean(diff_q)), 4) if diff_q else np.nan,
        "top10_cell_loss_share": round(top10_loss_share, 4),
    }


def make_figure(q_df: pd.DataFrame, ews_df: pd.DataFrame, net_df: pd.DataFrame) -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.2), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Panel (a): Collective cascade across exposure quintiles Q1 -> Q5
    order = ["oews", "rule", "llama-base", "llama-instruct", "mistral-base", "mistral-instruct", "qwen-instruct"]
    qs = [1, 2, 3, 4, 5]
    for m in order:
        sub = q_df[q_df["model"] == m].set_index("quintile")
        ys = [sub.loc[q, "mean_pct_chg"] if q in sub.index else np.nan for q in qs]
        ls = "--" if m == "oews" else "-"
        lw = 2.2 if m in ("oews", "rule") else 1.9
        mk = "s" if m == "oews" else "o"
        ax1.plot(qs, ys, color=COLORS[m], linestyle=ls, linewidth=lw, marker=mk, markersize=4.8, label=LABELS[m], zorder=4 if m != "oews" else 6)

    ax1.axhline(0.0, color="#888888", linestyle=":", linewidth=0.9, zorder=1)
    ax1.set_xticks(qs)
    ax1.set_xticklabels(["Q1\n(lowest)", "Q2", "Q3", "Q4", "Q5\n(highest)"])
    ax1.set_ylabel("Mean cell employment change, 2022Q4 → 2025Q4 (%)")
    ax1.set_xlabel("Eloundou AI exposure quintile (82 occupation cells)")
    ax1.set_title("(a) Collective contraction across exposure tiers", fontsize=10.2, fontweight="bold", loc="left", pad=8)
    ax1.grid(color="#e5e5e5", linewidth=0.7, zorder=0)
    ax1.legend(loc="lower left", ncol=2, frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=7.6)

    # Panel (b): Early-warning predictability of 2025Q4 collapse across all 50 LLM runs
    x = np.arange(len(ews_df))
    ax2.plot(x, ews_df["spearman_with_end"], color="#1f5f99", linewidth=2.2, marker="o", markersize=4.8, label="Rank predictability of 2025Q4 emp. (Spearman $\\rho$)", zorder=4)
    ax2.plot(x, ews_df["r2_with_end"], color="#b84b0c", linewidth=2.0, linestyle="--", marker="s", markersize=4.2, label="Variance explained ($R^2$ across 50 runs)", zorder=4)
    ax2.axhline(0.90, color="#4c8a5b", linestyle=":", linewidth=1.2, zorder=2)
    ax2.text(len(x) - 0.3, 0.915, "$\\rho = 0.90$ early-warning lock-in", ha="right", va="bottom", fontsize=8.0, color="#2e633b")

    # Annotate 2023Q2 (just 2 quarters after shock)
    q2_idx = int(ews_df.index[ews_df["quarter"] == "2023Q2"][0])
    q2_rho = float(ews_df.loc[q2_idx, "spearman_with_end"])
    ax2.annotate(f"2023Q2:\n$\\rho={q2_rho:.2f}$", xy=(q2_idx, q2_rho), xytext=(q2_idx + 1.1, q2_rho - 0.22),
                 arrowprops=dict(arrowstyle="->", color="#333333", lw=1.0), fontsize=8.2, color="#111111")

    tick_idx = [i for i in range(0, len(ews_df), 2)]
    ax2.set_xticks(tick_idx)
    ax2.set_xticklabels([ews_df.loc[i, "quarter"] for i in tick_idx], rotation=18, ha="right", fontsize=8.5)
    ax2.set_ylim(0.35, 1.04)
    ax2.set_ylabel("Predictability of final 2025Q4 collapse")
    ax2.set_xlabel("Early-warning observation quarter")
    ax2.set_title("(b) Early-warning lock-in of collective collapse", fontsize=10.2, fontweight="bold", loc="left", pad=8)
    ax2.grid(color="#e5e5e5", linewidth=0.7, zorder=0)
    ax2.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=7.6)

    fig.tight_layout()
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG, bbox_inches="tight")
    print(f"Saved {OUT_FIG}")


def main() -> None:
    OUT_CSV.mkdir(parents=True, exist_ok=True)
    cfg = load_config()
    occ = pd.read_csv(resolve(cfg["paths"]["processed"]) / "occupations.csv", dtype={"soc": str})

    # 1. Observed BLS OEWS across 82 Eloundou cells
    grp = occupation_groups(occ, "eloundou")
    occ_g = occ.merge(grp[["soc", "quintile"]], on="soc", how="inner")
    occ_g["cell"] = occ_g["major_group"].astype(str) + "-q" + occ_g["quintile"].astype(str)
    oews_c = occ_g.dropna(subset=["emp_2022", "emp_2025"]).groupby("cell")[["emp_2022", "emp_2025"]].sum()
    oews_c = oews_c[(oews_c["emp_2022"] > 0) & (oews_c["emp_2025"] > 0)].copy()
    oews_c["log_chg"] = np.log(oews_c["emp_2025"] / oews_c["emp_2022"])
    oews_c["pct_chg"] = (oews_c["emp_2025"] / oews_c["emp_2022"] - 1.0) * 100.0
    oews_c["quintile"] = oews_c.index.str.extract(r"-q(\d)").astype(int)[0].to_numpy()

    # 2. Rule baseline (10 seeds, n=2000, Eloundou) + 5 main LLMs (10 seeds each)
    rule_ce = compute_rule_cells(occ, cfg)
    llm_ce = pd.read_csv(FS / "cell_emp_start_end.csv")
    llm_ce = llm_ce[llm_ce["model"].isin(MODELS)]
    all_ce = pd.concat([rule_ce, llm_ce], ignore_index=True)

    # Quintile cascade summary
    q_rows = []
    for q, g in oews_c.groupby("quintile"):
        q_rows.append({"model": "oews", "quintile": int(q), "cells": int(len(g)), "mean_log_chg": round(float(g["log_chg"].mean()), 4), "mean_pct_chg": round(float(g["pct_chg"].mean()), 2)})

    net_rows = [{
        "model": "oews",
        "active_cells": int(len(oews_c)),
        "mean_log_chg": round(float(oews_c["log_chg"].mean()), 4),
        "sd_log_chg": round(float(oews_c["log_chg"].std()), 4),
        "decline_cell_share": round(float((oews_c["log_chg"] < 0).mean()), 4),
        "severe_loss_cell_share": round(float((oews_c["log_chg"] < -0.20).mean()), 4),
        "q5_minus_q1_log_chg": round(float(oews_c.groupby("quintile")["log_chg"].mean().loc[5] - oews_c.groupby("quintile")["log_chg"].mean().loc[1]), 4),
        "corr_net_pos_density_05": np.nan,
        "corr_net_mean_abs_r": np.nan,
        "corr_net_mean_signed_r": np.nan,
        "same_quintile_r": np.nan,
        "diff_quintile_r": np.nan,
        "top10_cell_loss_share": round(float(np.maximum(0.0, oews_c["emp_2022"] - oews_c["emp_2025"]).nlargest(10).sum() / max(1.0, np.maximum(0.0, oews_c["emp_2022"] - oews_c["emp_2025"]).sum())), 4),
    }]

    for m in ["rule"] + MODELS:
        dm = all_ce[all_ce["model"] == m]
        net_rows.append(network_stats_for_model(dm, m))
        agg = dm.groupby("cell")[["emp0", "emp1"]].mean()
        agg = agg[(agg["emp0"] >= 1.0) & (agg["emp1"] > 0)].copy()
        agg["log_chg"] = np.log(agg["emp1"] / agg["emp0"])
        agg["pct_chg"] = (agg["emp1"] / agg["emp0"] - 1.0) * 100.0
        agg["quintile"] = agg.index.str.extract(r"-q(\d)").astype(int)[0].to_numpy()
        for q, g in agg.groupby("quintile"):
            q_rows.append({"model": m, "quintile": int(q), "cells": int(len(g)), "mean_log_chg": round(float(g["log_chg"].mean()), 4), "mean_pct_chg": round(float(g["pct_chg"].mean()), 2)})

    q_df = pd.DataFrame(q_rows)
    net_df = pd.DataFrame(net_rows)
    q_df.to_csv(OUT_CSV / "quintile_cascade.csv", index=False)
    net_df.to_csv(OUT_CSV / "network_metrics.csv", index=False)

    # 3. Early-warning signals across all 50 main LLM runs
    qemp = pd.read_csv(FS / "quarterly_emp.csv")
    qemp = qemp[qemp["model"].isin(MODELS)]
    piv_q = qemp.pivot_table(index=["model", "seed"], columns="quarter", values="employment_rate")
    quarters = sorted(piv_q.columns)
    end_vals = piv_q["2025Q4"].to_numpy()

    ews_rows = []
    for q in quarters[:-1]:
        vals = piv_q[q].to_numpy()
        rho = float(spearmanr(vals, end_vals).statistic)
        r_pear = float(np.corrcoef(vals, end_vals)[0, 1])
        ews_rows.append({
            "quarter": q,
            "spearman_with_end": round(rho, 4),
            "r2_with_end": round(r_pear ** 2, 4),
            "cross_run_sd": round(float(np.std(vals, ddof=1)), 4),
            "mean_emp": round(float(np.mean(vals)), 4),
        })
    ews_df = pd.DataFrame(ews_rows)
    ews_df.to_csv(OUT_CSV / "early_warning_by_quarter.csv", index=False)

    # 4. Behavioral early-warning correlations across the 50 runs (employer_decisions_by_run + runs.csv)
    ed = pd.read_csv(FS / "employer_decisions_by_run.csv")
    ed = ed[ed["model"].isin(MODELS)]
    runs = pd.read_csv(FS / "exp2_all" / "runs.csv")
    runs = runs[(runs["model"].isin(MODELS)) & (runs["exposure"] == "eloundou") & (runs["variant"] == "a")]
    merged = ed.merge(runs[["model", "seed", "emp_end", "emp_drop", "change"]], on=["model", "seed"], how="inner")
    merged["fill_rate"] = merged["hires_filled"] / np.maximum(1.0, merged["hires_planned"])
    ew_mech = {}
    for col in ["delay_per_cq", "layoffs_total", "fill_rate", "hires_filled", "adopted_end"]:
        ew_mech[col] = round(float(spearmanr(merged[col], merged["emp_end"]).statistic), 4)

    make_figure(q_df, ews_df, net_df)

    pd.set_option("display.max_columns", 20)
    pd.set_option("display.width", 180)
    print("\n=== OCCUPATION-CELL NETWORK & COLLECTIVE METRICS ===")
    print(net_df.to_string(index=False))
    print("\n=== QUINTILE CASCADE (% CHANGE BY EXPOSURE QUINTILE) ===")
    print(q_df.pivot(index="model", columns="quintile", values="mean_pct_chg").round(1))
    print("\n=== EARLY-WARNING LOCK-IN BY QUARTER (50 LLM RUNS) ===")
    print(ews_df.to_string(index=False))
    print("\n=== MECHANISM SPEARMAN WITH 2025Q4 EMPLOYMENT (50 LLM RUNS) ===")
    print(ew_mech)


if __name__ == "__main__":
    main()

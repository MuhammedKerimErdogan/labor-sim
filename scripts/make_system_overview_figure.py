"""Generate publication-grade Figure 1: System Overview (accurate 2-level validation architecture).

Replaces the professor's draft diagram (which inaccurately listed Patent Data, Wages, and Llama 3 only)
with a 100% factually accurate vector architecture matching our actual Python/Ollama pipeline.
"""
from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = ROOT.parent / "manuscript_v5_ipm" / "figures" / "fig_system_overview.pdf"


def box(ax, x, y, w, h, title, body="", fc="#eef4fa", ec="#2c4c70", lw=1.2,
        title_fs=8.5, body_fs=7.3, title_color="#111111", bold=True, align_top=False, top_pad=0.018):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.0,rounding_size=0.015",
                       facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3)
    ax.add_patch(p)
    if align_top:
        ax.text(x + w / 2, y + h - top_pad, title, ha="center", va="top",
                fontsize=title_fs, fontweight="bold" if bold else "normal",
                color=title_color, linespacing=1.18, zorder=4)
    elif body:
        ax.text(x + w / 2, y + h * 0.68, title, ha="center", va="center",
                fontsize=title_fs, fontweight="bold" if bold else "normal",
                color=title_color, linespacing=1.12, zorder=4)
        ax.text(x + w / 2, y + h * 0.29, body, ha="center", va="center",
                fontsize=body_fs, color="#222222", linespacing=1.24, zorder=4)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=title_fs, fontweight="bold" if bold else "normal",
                color=title_color, zorder=4)


def arrow(ax, x1, y1, x2, y2, color="#222222", lw=1.25, rad=0.0, style="-|>"):
    a = FancyArrowPatch((x1, y1), (x2, y2),
                        connectionstyle=f"arc3,rad={rad}",
                        arrowstyle=style, mutation_scale=11,
                        color=color, linewidth=lw, zorder=6)
    ax.add_patch(a)


def main() -> None:
    plt.rcParams.update({"font.family": "serif"})
    fig, ax = plt.subplots(figsize=(12.2, 6.1))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Main Title
    ax.text(0.50, 0.968, "System Overview: Two-Level Empirical Validation of Local LLM Labor-Market Agents",
            ha="center", va="center", fontsize=12.4, fontweight="bold", color="#111111")

    # ==================== COLUMN 1: DATA & MODEL INPUTS ====================
    box(ax, 0.010, 0.03, 0.230, 0.895, "1. Empirical Data &\nLocal LLM Inputs",
        fc="#f5f6f8", ec="#555555", lw=1.3, title_fs=9.3, align_top=True, top_pad=0.020)

    box(ax, 0.024, 0.650, 0.202, 0.165, "Pew ATP Wave 157",
        "5,273 US workers (Oct 2024)\n7 AI items + weighted personas", fc="#dce8f5", ec="#2b5c8f")
    box(ax, 0.024, 0.455, 0.202, 0.165, "IPUMS CPS & BLS OEWS",
        "2.5M person-months (2021-25)\n831 SOCs + O*NET + Indeed", fc="#dce8f5", ec="#2b5c8f")
    box(ax, 0.024, 0.260, 0.202, 0.165, "4 AI Exposure Indices",
        "Eloundou (main, tie-free),\nAnthropic, Microsoft, AIOE", fc="#dce8f5", ec="#2b5c8f")
    box(ax, 0.024, 0.055, 0.202, 0.175, "5 Local 4-Bit LLMs (Ollama)",
        "Llama-3.1-8B & Mistral-7B\n(base/instruct) + Qwen2.5-7B", fc="#c7def2", ec="#1f4f82")

    # ==================== COLUMN 2: DUAL-EXPERIMENT FRAMEWORK ====================
    box(ax, 0.268, 0.03, 0.464, 0.895, "2. Python / Ollama Dual-Experiment Framework",
        fc="#edf3fa", ec="#1f5f99", lw=1.5, title_fs=9.6, title_color="#123a63", align_top=True, top_pad=0.022)

    # Top container: Experiment 1
    box(ax, 0.284, 0.540, 0.432, 0.320, "Experiment 1: Worker Attitude Survey & XAI Audit",
        fc="#f9fcff", ec="#2b5c8f", lw=1.2, title_fs=8.7, title_color="#123a63", align_top=True, top_pad=0.016)
    box(ax, 0.298, 0.690, 0.190, 0.115, "Main Survey",
        "1,500 personas $\\times$ 7 items\n52,500 answers (3 seeds)", fc="#ffffff", ec="#4f79a7", title_fs=8.2, body_fs=7.2)
    box(ax, 0.512, 0.690, 0.190, 0.115, "Control Ablations",
        "84,000 answers: format,\n3 wordings, minimal/none", fc="#ffffff", ec="#4f79a7", title_fs=8.2, body_fs=7.2)
    box(ax, 0.298, 0.558, 0.404, 0.105, "XAI Feature Attribution & Rationale Audit",
        "5-fold CV $R^2$ (5 demographics) + 31,500 natural-language\nreasons: faithfulness, cue omission, and dissonance",
        fc="#fff4e8", ec="#b84b0c", title_fs=8.1, body_fs=7.1)
    arrow(ax, 0.488, 0.748, 0.512, 0.748, color="#2b5c8f", lw=1.15)
    arrow(ax, 0.393, 0.690, 0.393, 0.663, color="#b84b0c", lw=1.15)
    arrow(ax, 0.607, 0.690, 0.607, 0.663, color="#b84b0c", lw=1.15)

    # Bottom container: Experiment 2
    box(ax, 0.284, 0.052, 0.432, 0.462, "Experiment 2: Quarterly Agent-Based Market (2022Q4-2025Q4)",
        fc="#f9fbfa", ec="#3d6b4a", lw=1.2, title_fs=7.9, title_color="#1e4a2b", align_top=True, top_pad=0.017)

    box(ax, 0.298, 0.340, 0.190, 0.115, "82 Employer Cells",
        "SOC $\\times$ Eloundou quintile\nhire / delay / augment / layoff", fc="#e8f3ec", ec="#3d6b4a", title_fs=8.1, body_fs=7.1)
    box(ax, 0.298, 0.200, 0.190, 0.115, "2,000 Worker Agents",
        "Logged: search / upskill /\nswitch / adopt AI (10 seeds)", fc="#e8f3ec", ec="#3d6b4a", title_fs=8.1, body_fs=7.1)
    box(ax, 0.516, 0.260, 0.186, 0.135, "Matching & AI Path",
        "Rule matching, logistic $C_c(t)$\n13 quarters; 50 + 4 runs", fc="#ffffff", ec="#3d6b4a", title_fs=8.1, body_fs=7.1)
    box(ax, 0.298, 0.070, 0.404, 0.100, "Non-LLM Validation Baselines",
        "Rule engine (2,720 runs: $n=500/2\\mathrm{k}/5\\mathrm{k}$, AI on/off)\n+ 5-fold CV Random Forest (OEWS 2022-2025)",
        fc="#f1f1f4", ec="#666666", title_fs=8.1, body_fs=7.1)

    arrow(ax, 0.488, 0.395, 0.516, 0.355, color="#1e4a2b", lw=1.15)
    arrow(ax, 0.488, 0.260, 0.516, 0.300, color="#1e4a2b", lw=1.15)
    arrow(ax, 0.609, 0.260, 0.488, 0.220, color="#3d6b4a", lw=1.05, rad=-0.20)

    # ==================== COLUMN 3: EMPIRICAL VALIDATION & DIAGNOSTICS ====================
    box(ax, 0.760, 0.03, 0.230, 0.895, "3. Empirical Benchmarks\n& Collective Diagnostics",
        fc="#f5f6f8", ec="#555555", lw=1.3, title_fs=9.3, align_top=True, top_pad=0.020)

    box(ax, 0.774, 0.650, 0.202, 0.165, "Survey Fidelity & Bias",
        "JSD vs. Uniform (0.201) &\nMarginal (0.013); spread CIs", fc="#fceee8", ec="#b84b0c")
    box(ax, 0.774, 0.455, 0.202, 0.165, "XAI Faithfulness Audit",
        "Demographic $R^2$ (33-79%)\nvs. Pew (3.4%); cue omission", fc="#fceee8", ec="#b84b0c")
    box(ax, 0.774, 0.260, 0.202, 0.165, "Market & Tuning Tests",
        "CPS cluster-bootstrap DiD;\n10-seed perm. & mixed model", fc="#e6f2ea", ec="#2f6f44")
    box(ax, 0.774, 0.055, 0.202, 0.175, "Collective Cascades &\nEarly-Warning Signals",
        "82-cell OEWS spillover;\n2023Q3 lock-in ($\\rho=0.93$)", fc="#e6f2ea", ec="#2f6f44")

    # ==================== INTER-COLUMN ARROWS ====================
    # Inputs -> Framework
    arrow(ax, 0.226, 0.735, 0.298, 0.745, color="#2b5c8f", lw=1.3)
    arrow(ax, 0.226, 0.535, 0.298, 0.415, color="#2b5c8f", lw=1.3)
    arrow(ax, 0.226, 0.340, 0.298, 0.365, color="#2b5c8f", lw=1.3)
    arrow(ax, 0.226, 0.145, 0.298, 0.255, color="#1f4f82", lw=1.3)
    arrow(ax, 0.226, 0.180, 0.298, 0.610, color="#1f4f82", lw=1.1, rad=-0.08)

    # Framework -> Outputs
    arrow(ax, 0.702, 0.745, 0.774, 0.735, color="#b84b0c", lw=1.3)
    arrow(ax, 0.702, 0.610, 0.774, 0.540, color="#b84b0c", lw=1.3)
    arrow(ax, 0.702, 0.330, 0.774, 0.340, color="#2f6f44", lw=1.3)
    arrow(ax, 0.702, 0.125, 0.774, 0.140, color="#2f6f44", lw=1.3)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, bbox_inches="tight")
    print(f"Saved {OUT_PATH}")


if __name__ == "__main__":
    main()

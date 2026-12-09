"""Generate publication-grade Figure 2: Experiment 1 format, wording, and persona ablations."""
from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT.parent / "manuscript_v4" / "figures" / "fig_exp1_ablations.pdf"


def main() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 3.8))

    # Panel A: Feeling optimism gap across Format (base, base-chatlike, instruct-rawtext, instruct) + Wording b/c
    families = ["Llama-3.1-8B", "Mistral-7B v0.2"]
    x = np.arange(len(families))
    w = 0.14
    series = [
        ("Base (transcript)",      [0.165, 0.105], "#7aa6c8"),
        ("Base (chatlike)",        [0.144, 0.158], "#a8c7de"),
        ("Instruct (rawtext)",     [0.330, 0.449], "#e07b39"),
        ("Instruct (chat, a)",     [0.283, 0.376], "#1f5f99"),
        ("Instruct (wording b)",   [0.111, 0.261], "#4c8a5b"),
        ("Instruct (wording c)",   [0.348, 0.407], "#7a5195"),
    ]
    offsets = np.linspace(-2.5 * w, 2.5 * w, len(series))
    for (label, vals, col), off in zip(series, offsets):
        ax1.bar(x + off, vals, width=w * 0.92, color=col, label=label, zorder=3)
    ax1.axhline(0.0, color="#222222", linewidth=0.9, zorder=2)
    ax1.set_xticks(x)
    ax1.set_xticklabels(families)
    ax1.set_ylim(0, 0.62)
    ax1.set_ylabel("Optimism gap on 4 feeling items (agent \u2212 Pew)")
    ax1.set_title("(a) Format and wording controls", fontsize=10, pad=8)
    ax1.grid(axis="y", color="#e5e5e5", linewidth=0.7, zorder=0)
    ax1.legend(loc="upper left", ncol=2, frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=7.5)

    # Panel B: Persona ablation (Full -> Minimal -> None) JSD to Pew (all workers)
    levels = ["Full\n(5 fields)", "Minimal\n(age, gender)", "None\n(no persona)"]
    xl = np.arange(len(levels))
    models = [
        ("Llama base",       [0.287, 0.293, 0.309], "#7aa6c8", "--", "o"),
        ("Llama instruct",   [0.301, 0.350, 0.353], "#1f5f99", "-",  "s"),
        ("Mistral base",     [0.268, 0.291, 0.284], "#e0a067", "--", "o"),
        ("Mistral instruct", [0.384, 0.506, 0.535], "#b84b0c", "-",  "s"),
        ("Qwen instruct",    [0.344, 0.513, 0.623], "#4c8a5b", "-",  "^"),
    ]
    for label, vals, col, ls, mk in models:
        ax2.plot(xl, vals, color=col, linestyle=ls, marker=mk, linewidth=1.9, markersize=5.5, label=label, zorder=4)
    ax2.axhline(0.201, color="#222222", linestyle=":", linewidth=1.2, zorder=2)
    ax2.text(0.03, 0.211, "Uniform random (0.201)", fontsize=8, color="#222222")
    ax2.set_xticks(xl)
    ax2.set_xticklabels(levels)
    ax2.set_ylim(0.15, 0.70)
    ax2.set_ylabel("Jensen\u2013Shannon distance to Pew (all items)")
    ax2.set_title("(b) Persona detail ablation", fontsize=10, pad=8)
    ax2.grid(axis="y", color="#e5e5e5", linewidth=0.7, zorder=0)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#cccccc", fontsize=7.8)

    fig.tight_layout(w_pad=2.0)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, bbox_inches="tight")
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()

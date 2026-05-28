"""
plot_pareto_front.py — Publication-grade Pareto front (two-column width).

SR hall-of-fame Pareto front overlaid with literature profile losses.

Usage:
    python plot_pareto_front.py
"""
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.lines import Line2D
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent

mpl.rcParams.update({
    "text.usetex":         True,
    "font.family":         "serif",
    "font.size":           12,
    "axes.labelsize":      13,
    "axes.titlesize":      12,
    "xtick.labelsize":     11,
    "ytick.labelsize":     11,
    "xtick.direction":     "in",
    "ytick.direction":     "in",
    "xtick.top":           True,
    "ytick.right":         True,
    "xtick.minor.visible": True,
    "ytick.minor.visible": True,
    "axes.linewidth":      0.7,
    "lines.linewidth":     1.4,
    "legend.frameon":      False,
    "legend.fontsize":     11,
    "figure.dpi":          150,
    "savefig.dpi":         300,
})

# ColorBrewer Set1 — distinct, publication-grade
CHARCOAL  = "#222222"
SR_A_COLOR = "#E41A1C"

PROFILE_STYLE = {
    #           marker  color       LaTeX label
    "pISO":    ("x",   "#377EB8",  r"pISO"),
    "NFW":     ("x",   "#FF7F00",  r"NFW"),
    "Burkert": ("x",   "#4DAF4A",  r"Burkert"),
    "coreNFW": ("x",   "#984EA3",  r"coreNFW"),
    "Lucky13": ("x",   "#A65628",  r"Lucky 13"),
}

SR_A_COMPLEXITY = 11

HOF_PATH = ROOT / "outputs/SR/thesis/hall_of_fame.csv"
LIT_PATH = ROOT / "literature_losses.csv"
OUT_STEM = ROOT / "figures" / "pareto_front"


def main():
    hof = pd.read_csv(HOF_PATH)
    hof.columns = [c.strip() for c in hof.columns]
    hof = hof.sort_values("Complexity").reset_index(drop=True)

    lit = pd.read_csv(LIT_PATH)

    cx = hof["Complexity"].values.astype(float)
    ly = hof["Loss"].values.astype(float)

    # ── figure ────────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(7.1, 3.12))

    # SR Pareto front
    ax.plot(cx, ly, color=CHARCOAL, lw=1.6, zorder=2, solid_capstyle="round")
    ax.scatter(cx, ly, color=CHARCOAL, s=14, zorder=3, linewidths=0)

    handles = [
        Line2D([0], [0], color=CHARCOAL, lw=1.6, marker="o",
               markersize=4.5, markerfacecolor=CHARCOAL, markeredgewidth=0,
               label=r"SR Pareto front"),
    ]

    # literature profiles
    for _, row in lit.iterrows():
        name = row["profile"]
        if name not in PROFILE_STYLE:
            continue
        c_lit = float(row["complexity"])
        loss  = float(row["loss"])
        marker, color, label = PROFILE_STYLE[name]

        sr_at_c = float(np.interp(c_lit, cx, ly))

        # dashed vertical gap line
        ax.plot([c_lit, c_lit], [sr_at_c, loss],
                color=color, lw=1.1, ls="--", alpha=0.55, zorder=4)
        # marker
        ax.scatter(c_lit, loss, marker=marker, color=color, s=60,
                   zorder=6, linewidths=1.2)

        handles.append(
            Line2D([0], [0], linestyle="none", marker=marker,
                   color=color, markersize=8, markeredgewidth=1.2,
                   label=label))

    # SR-A highlight at C11
    sr_a_row = hof[hof["Complexity"] == SR_A_COMPLEXITY].iloc[0]
    sr_a_loss = float(sr_a_row["Loss"])
    ax.scatter(SR_A_COMPLEXITY, sr_a_loss, marker="x", color=SR_A_COLOR,
               s=60, zorder=7, linewidths=1.2)
    handles.insert(1, Line2D([0], [0], linestyle="none", marker="x",
                              color=SR_A_COLOR, markersize=8, markeredgewidth=1.2,
                              label=r"SR-A"))

    # ── axes ──────────────────────────────────────────────────────────────────
    y_min = ly.min() * 0.83
    y_max = float(lit["loss"].max()) * 1.09

    # xlim starts just before c=4 so the line enters from the left edge
    ax.set_xlim(3.0, cx.max() + 1.5)
    ax.set_ylim(y_min, y_max)

    ax.set_xlabel("Expression complexity")
    ax.set_ylabel(r"Population-averaged loss $\mathcal{L}$")

    ax.xaxis.set_major_locator(ticker.MultipleLocator(4))
    ax.xaxis.set_minor_locator(ticker.MultipleLocator(2))
    ax.yaxis.set_major_locator(ticker.MultipleLocator(0.2))
    ax.yaxis.set_minor_locator(ticker.MultipleLocator(0.1))

    ax.legend(handles=handles, loc="upper right", ncol=1,
              handletextpad=0.4, labelspacing=0.3, borderpad=0.4)

    fig.tight_layout(pad=0.5)
    OUT_STEM.parent.mkdir(exist_ok=True)
    fig.savefig(str(OUT_STEM) + ".pdf", bbox_inches="tight")
    fig.savefig(str(OUT_STEM) + ".png", dpi=150, bbox_inches="tight")
    print(f"Saved → {OUT_STEM}.{{pdf,png}}")


if __name__ == "__main__":
    main()

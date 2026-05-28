"""
plot_chi2_cdf.py — Side-by-side CDF of reduced chi-squared, thesis profiles.

Left panel : training galaxies (selected).
Right panel: test galaxies (excluded; Q=3 / i<30 / n<10).
"""

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from pathlib import Path

ROOT     = Path(__file__).resolve().parent.parent.parent

mpl.rcParams.update({
    "text.usetex":         True,
    "font.family":         "serif",
    "font.size":           14,
    "axes.labelsize":      16,
    "axes.titlesize":      15,
    "xtick.labelsize":     13,
    "ytick.labelsize":     13,
    "xtick.direction":     "in",
    "ytick.direction":     "in",
    "xtick.top":           True,
    "ytick.right":         True,
    "xtick.minor.visible": True,
    "ytick.minor.visible": True,
    "axes.linewidth":      0.6,
    "lines.linewidth":     1.0,
    "legend.frameon":      False,
    "legend.fontsize":     12,
    "figure.dpi":          150,
    "savefig.dpi":         300,
})

PROFILES = [
    ("pISO",    "pISO",    "#0072B2"),  # Wong blue
    ("NFW",     "NFW",     "#E69F00"),  # Wong amber
    ("Burkert", "Burkert", "#009E73"),  # Wong green
    ("Einasto", "Einasto", "#CC79A7"),  # Wong pink
    ("coreNFW", "coreNFW", "#56B4E9"),  # Wong sky blue
    ("Lucky13", "Lucky13", "#F0E442"),  # Wong yellow
    ("DC14",    "DC14",    "#999999"),  # grey
    ("SR-A",    "SR-A",    "#D55E00"),  # Wong vermillion
]

MCMC_DIR = ROOT / "outputs/MCMC/thesis"
GP_PATH  = ROOT / "data/SPARC/galaxy_parameters.csv"

gp = pd.read_csv(GP_PATH, usecols=["galaxy", "selected"]).set_index("galaxy")

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

for ax, use_selected, title in [
    (axes[0], False, r"(a) Held-out test galaxies"),
    (axes[1], None,  r"(b) Full \textit{SPARC} sample"),
]:
    for key, label, color in PROFILES:
        csv = MCMC_DIR / f"{key}.csv"
        if not csv.exists():
            print(f"Missing: {csv}")
            continue

        df = pd.read_csv(csv).join(gp, on="galaxy", how="left")
        if use_selected is not None:
            df = df[df["selected"] == use_selected]

        chi2 = df["chi2_reduced"].dropna().values
        chi2 = chi2[np.isfinite(chi2)]
        if len(chi2) == 0:
            continue

        chi2_sorted = np.sort(chi2)
        cdf = np.arange(1, len(chi2_sorted) + 1) / len(chi2_sorted)
        is_sr = key.startswith("SR")
        lw    = 2.4 if is_sr else 0.7
        disp_label = r"\textbf{" + label + "}" if is_sr else label
        ax.step(chi2_sorted, cdf, color=color, lw=lw, label=disp_label, where="post")

    ax.axvline(2.0, color="k", lw=0.8, ls="--", alpha=0.4)
    ax.set_xlabel(r"$\chi^2_\nu$")
    ax.set_ylabel("CDF")
    ax.set_xscale("log")
    ax.set_xlim(0.1, 20)
    ax.set_ylim(0, 1)
    ax.yaxis.set_minor_locator(ticker.MultipleLocator(0.1))
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(
        lambda v, _: "" if v == 0 else f"{v:g}"))
    ax.legend(loc="upper left")
    ax.set_title(title, pad=4)

axes[1].set_ylabel("")
axes[1].set_yticklabels([])
fig.tight_layout(pad=0.6, w_pad=2.0)
out = ROOT / "figures"
out.mkdir(exist_ok=True)
fig.savefig(out / "chi2_cdf.pdf", bbox_inches="tight")
fig.savefig(out / "chi2_cdf.png", dpi=200, bbox_inches="tight")
print(f"Saved {out}/chi2_cdf.{{pdf,png}}")

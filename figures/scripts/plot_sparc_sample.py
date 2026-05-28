"""
Recreate SPARC Figure 1 with selected-galaxy overlay.
Grey = all 175 galaxies, teal = selected subsample (115 galaxies).
"""
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.patches import Patch
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent

mpl.rcParams.update({
    "text.usetex":         True,
    "font.family":         "serif",
    "font.size":           12,
    "axes.labelsize":      13,
    "axes.titlesize":      13,
    "xtick.labelsize":     11,
    "ytick.labelsize":     11,
    "xtick.direction":     "in",
    "ytick.direction":     "in",
    "xtick.top":           True,
    "ytick.right":         True,
    "xtick.minor.visible": True,
    "ytick.minor.visible": True,
    "axes.linewidth":      0.6,
    "lines.linewidth":     1.0,
    "legend.frameon":      False,
    "legend.fontsize":     11,
    "figure.dpi":          150,
    "savefig.dpi":         300,
})

# ── data ──────────────────────────────────────────────────────────────────────
gp     = pd.read_csv(ROOT / "data/SPARC/galaxy_parameters.csv")
all_gp = gp.copy()
sel_gp = gp[gp["selected"]].copy()

for df in (all_gp, sel_gp):
    df["logL"]    = np.log10(df["L36_1e9_Lsun"] * 1e9)
    df["logReff"]  = np.log10(df["Reff_kpc"])
    df["logSBeff"] = np.log10(df["SBeff_Lsun_pc2"])
    df["logMHIL"]  = np.log10(df["MHI_1e9_Msun"] / df["L36_1e9_Lsun"])
    df["RHIR"]     = df["RHI_kpc"] / df["Reff_kpc"]
    df["logD"]     = np.log10(df["D_Mpc"])

# ── panel definitions ─────────────────────────────────────────────────────────
panels = [
    ("T",         r"Hubble type",       "Morphology",
     np.arange(-0.5, 12.5, 1),   (-0.5, 11.5),  ticker.MultipleLocator(2)),
    ("logL",      r"$\log(L_{[3.6]}/L_\odot)$", "Luminosity",
     np.arange(6.5, 12.5, 0.5),  (6.5, 12.5),   ticker.MultipleLocator(1)),
    ("logReff",   r"$\log(R_\mathrm{eff}/\mathrm{kpc})$", "Effective radius",
     np.arange(-0.75, 1.25, 0.25),(-.75, 1.25),  ticker.MultipleLocator(0.5)),
    ("logSBeff",  r"$\log(\Sigma_\mathrm{eff}/L_\odot\,\mathrm{pc}^{-2})$", "Surface brightness",
     np.arange(0.5, 4.0, 0.5),   (0.5, 4.0),    ticker.MultipleLocator(1)),
    ("Vflat_kms", r"$V_\mathrm{flat}\ (\mathrm{km\,s}^{-1})$", "Flat rotation velocity",
     np.arange(0, 325, 25),      (0, 325),       ticker.MultipleLocator(100)),
    ("logMHIL",   r"$\log(M_\mathrm{HI}/L_{[3.6]})$", "HI mass-to-light ratio",
     np.arange(-2.5, 1.25, 0.5), (-2.5, 1.25),  ticker.MultipleLocator(1)),
    ("RHIR",      r"$R_\mathrm{HI}/R_\mathrm{eff}$", "HI radius ratio",
     np.arange(0, 15, 1),        (0, 14),        ticker.MultipleLocator(4)),
    ("logD",      r"$\log(D/\mathrm{Mpc})$", "Distance",
     np.arange(-0.25, 2.75, 0.25),(-0.25, 2.75), ticker.MultipleLocator(1)),
]

# ── colours ───────────────────────────────────────────────────────────────────
C_ALL  = "#cccccc"       # light grey  — all SPARC
C_SEL  = "#1f6ea8"       # steel blue  — selected
E_ALL  = "#999999"
E_SEL  = "#154e7a"

# ── figure ────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 4, figsize=(8.28, 4.8))
axes = axes.flatten()

for i, (ax, (col, xlabel, title, bins, xlim, xminor)) in enumerate(zip(axes, panels)):
    a_vals = all_gp[col].dropna()
    s_vals = sel_gp[col].dropna()

    kw_all = dict(color=C_ALL, edgecolor=E_ALL, linewidth=0.5, zorder=2)
    kw_sel = dict(color=C_SEL, edgecolor=E_SEL, linewidth=0.5, zorder=3)

    if col == "Vflat_kms":
        n_zero_all = (a_vals == 0).sum()
        n_zero_sel = (s_vals == 0).sum()
        ax.bar([0], [n_zero_all], width=25, align="edge", **kw_all)
        ax.bar([0], [n_zero_sel], width=25, align="edge", **kw_sel)
        ax.hist(a_vals[a_vals > 0], bins=bins[1:], **kw_all)
        ax.hist(s_vals[s_vals > 0], bins=bins[1:], **kw_sel)
    else:
        ax.hist(a_vals, bins=bins, **kw_all)
        ax.hist(s_vals, bins=bins, **kw_sel)

    ax.set_xlabel(xlabel)
    ax.set_title(f"({chr(ord('a') + i)}) {title}", pad=8, fontsize=12)
    ax.set_xlim(xlim)
    ax.set_ylim(0, 60)
    ax.yaxis.set_major_locator(ticker.MultipleLocator(10))
    ax.yaxis.set_minor_locator(ticker.MultipleLocator(5))
    ax.xaxis.set_minor_locator(xminor)

# y-axis labels: left column only
for i, ax in enumerate(axes):
    if i % 4 == 0:
        ax.set_ylabel("Number of galaxies")
    else:
        ax.set_yticklabels([])
        ax.tick_params(axis="y", which="both", left=False, right=True)


# legend — inside top-right of panel (5) which has whitespace on the left
legend_handles = [
    Patch(facecolor=C_ALL, edgecolor=E_ALL,
          label=rf"All SPARC ($N={len(all_gp)}$)"),
    Patch(facecolor=C_SEL, edgecolor=E_SEL,
          label=rf"Selected ($N={len(sel_gp)}$)"),
]
fig.tight_layout(pad=0.4, h_pad=2.0, w_pad=0.3)
fig.legend(handles=legend_handles, loc="lower center", ncol=2,
           bbox_to_anchor=(0.5, 0.0),
           handlelength=1.2, handletextpad=0.5, columnspacing=1.5,
           borderpad=0.0)
fig.subplots_adjust(bottom=0.19)
out = ROOT / "figures"
out.mkdir(exist_ok=True)
fig.savefig(out / "sparc_sample_properties.pdf", bbox_inches="tight")
fig.savefig(out / "sparc_sample_properties.png", dpi=200, bbox_inches="tight")
print(f"Saved {out}/sparc_sample_properties.{{pdf,png}}")

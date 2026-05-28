"""
plot_btfr_rar_sra.py — BTFR and RAR for SR-A MCMC fits.

Left:  BTFR scatter coloured by morphological type T.
Right: RAR density heatmap with binned means (McGaugh+16 style).
"""

import sys
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import matplotlib.colors as mcolors
from matplotlib.colorbar import ColorbarBase
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
from datawrangling import produce_SPARC_df

# ---------------------------------------------------------------------------
# Style
# ---------------------------------------------------------------------------
mpl.rcParams.update({
    "text.usetex":         True,
    "font.family":         "serif",
    "font.size":           11,
    "axes.labelsize":      12,
    "axes.titlesize":      12,
    "xtick.labelsize":     10,
    "ytick.labelsize":     10,
    "xtick.direction":     "in",
    "ytick.direction":     "in",
    "xtick.top":           True,
    "ytick.right":         True,
    "xtick.minor.visible": True,
    "ytick.minor.visible": True,
    "axes.linewidth":      0.7,
    "lines.linewidth":     1.1,
    "legend.frameon":      False,
    "legend.fontsize":     9,
    "figure.dpi":          150,
    "savefig.dpi":         300,
})

GRAY = "#888888"

# T colormap — matches plot_predobs_triple.py
T_MIN, T_MAX, N_T = 0, 11, 12
cmap_t = mpl.colormaps.get_cmap("Spectral_r").resampled(N_T)
norm_t = mcolors.BoundaryNorm(np.arange(T_MIN - 0.5, T_MAX + 1.5), N_T)

# ---------------------------------------------------------------------------
# Unit conversion: (km/s)² / kpc  →  m/s²
# ---------------------------------------------------------------------------
KPC_TO_M = 3.0857e19
G_CONV   = 1e6 / KPC_TO_M
G_DAGGER = 1.2e-10   # m/s^2

def rar_ref(g_bar):
    return g_bar / (1.0 - np.exp(-np.sqrt(g_bar / G_DAGGER)))

# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------
mcmc     = pd.read_csv(ROOT / "outputs/MCMC/thesis/SR-A.csv")
gp       = pd.read_csv(ROOT / "data/SPARC/galaxy_parameters.csv")
sparc_df = produce_SPARC_df(str(ROOT / "data/SPARC"))

mcmc = mcmc[mcmc["converged"]].copy()
df   = mcmc.merge(gp, on="galaxy", how="inner")
print(f"Galaxies: {len(df)}")

# ---------------------------------------------------------------------------
# BTFR
# ---------------------------------------------------------------------------
btfr_rows = []
for _, row in df.iterrows():
    galaxy = row["galaxy"]
    gdf    = sparc_df[sparc_df["galaxy"] == galaxy]
    if gdf.empty:
        continue

    upsd   = float(row["upsilon_disk"])
    upsb   = float(row["upsilon_bulge"]) if row["has_bulge"] else 0.0
    fD     = float(row["fD"])
    i_mcmc = float(row["i_deg"])
    i0     = float(row["Inc_deg_0"])
    T_val  = int(row["T"])

    r_kpc  = gdf["Rad_kpc"].values
    L_disk  = (2*np.pi/1000) * np.trapz(gdf["SBdisk_L/pc^2"].values * r_kpc, r_kpc) * fD**2
    L_bulge = (2*np.pi/1000) * np.trapz(gdf["SBbul_L/pc^2"].values  * r_kpc, r_kpc) * fD**2
    M_star = upsd*L_disk + upsb*L_bulge
    M_gas  = float(row["M_gas_1e9_Msun"]) * fD**2
    M_bar  = M_gas + M_star

    vflat = float(row["Vflat_kms"])
    if vflat <= 0:
        vflat = float(gdf["Vobs_km/s"].values[-1]) / np.sin(np.deg2rad(i0))
    V_flat = vflat * np.sin(np.deg2rad(i0)) / np.sin(np.deg2rad(i_mcmc))

    if M_bar > 0 and V_flat > 0:
        btfr_rows.append({"M_bar": M_bar, "V_flat": V_flat, "T": T_val})

btfr = pd.DataFrame(btfr_rows)
print(f"BTFR: {len(btfr)} galaxies")

# ---------------------------------------------------------------------------
# RAR
# ---------------------------------------------------------------------------
g_obs_all, g_bar_all = [], []
for _, row in df.iterrows():
    galaxy = row["galaxy"]
    gdf    = sparc_df[sparc_df["galaxy"] == galaxy]
    if gdf.empty:
        continue

    upsd   = float(row["upsilon_disk"])
    upsb   = float(row["upsilon_bulge"]) if row["has_bulge"] else 0.0
    fD     = float(row["fD"])
    i_mcmc = float(row["i_deg"])
    i0     = float(row["Inc_deg_0"])

    sin_ratio = np.sin(np.deg2rad(i0)) / np.sin(np.deg2rad(i_mcmc))
    r_kpc  = gdf["Rad_kpc"].values * fD
    vobs   = gdf["Vobs_km/s"].values * sin_ratio
    vgas   = gdf["Vgas_km/s"].values
    vdisk  = gdf["Vdisk_km/s"].values
    vbul   = gdf["Vbul_km/s"].values

    vbar2 = np.sign(vgas)*vgas**2*fD + upsd*vdisk**2*fD + upsb*vbul**2*fD
    g_obs = vobs**2  / r_kpc * G_CONV
    g_bar = vbar2    / r_kpc * G_CONV

    mask = (g_bar > 0) & (g_obs > 0) & (r_kpc > 0)
    g_obs_all.append(g_obs[mask])
    g_bar_all.append(g_bar[mask])

g_obs_all = np.concatenate(g_obs_all)
g_bar_all = np.concatenate(g_bar_all)
log_gobs  = np.log10(g_obs_all)
log_gbar  = np.log10(g_bar_all)
print(f"RAR: {len(g_obs_all)} data points")

# ---------------------------------------------------------------------------
# Binned means for RAR
# ---------------------------------------------------------------------------
bin_edges  = np.linspace(-13.0, -9.0, 17)
bin_centres, bin_mean_gobs = [], []
for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
    m = (log_gbar >= lo) & (log_gbar < hi)
    if m.sum() < 20:
        continue
    bin_centres.append(0.5*(lo+hi))
    bin_mean_gobs.append(log_gobs[m].mean())

# ---------------------------------------------------------------------------
# Figure layout: two panels + T colorbar under left only
# ---------------------------------------------------------------------------
fig, (ax_btfr, ax_rar) = plt.subplots(1, 2, figsize=(8.5, 4.0))
fig.subplots_adjust(left=0.09, right=0.97, bottom=0.22, wspace=0.38)

# T colorbar under left panel only
pos_l = ax_btfr.get_position()
cbar_ax = fig.add_axes([pos_l.x0, 0.07, pos_l.width, 0.030])

# ---------------------------------------------------------------------------
# Panel (a): BTFR
# ---------------------------------------------------------------------------
T_btfr    = btfr["T"].values.astype(int)
log_Mbar  = np.log10(btfr["M_bar"].values * 1e9)
log_Vflat = np.log10(btfr["V_flat"].values)

order = np.argsort(T_btfr)
ax_btfr.scatter(log_Vflat[order], log_Mbar[order],
                c=T_btfr[order], cmap=cmap_t, norm=norm_t,
                s=18, linewidths=0.3, edgecolors="0.3", zorder=2)

v_ref = np.array([1.4, 2.6])
ax_btfr.plot(v_ref, 3.71*v_ref + 2.27, color="k", lw=1.2, ls="--", zorder=1,
             label=r"Lelli+16 ($M\propto V^{3.71}$)")
ax_btfr.set_xlabel(r"$\log_{10}(V_\mathrm{flat}\ [\mathrm{km\,s^{-1}}])$")
ax_btfr.set_ylabel(r"$\log_{10}(M_\mathrm{bar}\ [M_\odot])$")
ax_btfr.xaxis.set_minor_locator(ticker.AutoMinorLocator())
ax_btfr.yaxis.set_minor_locator(ticker.AutoMinorLocator())
ax_btfr.legend(loc="upper left", fontsize=8)
ax_btfr.set_title("(a) Baryonic Tully--Fisher Relation (BTFR)", pad=4)

cb = ColorbarBase(cbar_ax, cmap=cmap_t, norm=norm_t, orientation="horizontal")
cb.set_ticks(np.arange(T_MIN, T_MAX + 1))
cb.set_ticklabels([str(t) for t in range(T_MIN, T_MAX + 1)])
cbar_ax.set_xlabel(r"Morphological type $T$", fontsize=11, labelpad=4)
cbar_ax.tick_params(labelsize=9, top=False, bottom=True,
                    labeltop=False, labelbottom=True)

# ---------------------------------------------------------------------------
# Panel (b): RAR heatmap
# ---------------------------------------------------------------------------
hb = ax_rar.hexbin(log_gbar, log_gobs, gridsize=55, cmap="Blues",
                   mincnt=1, linewidths=0.0, zorder=1)

# Binned means
ax_rar.scatter(bin_centres, bin_mean_gobs,
               marker="s", s=16, color="#D55E00",
               zorder=3, linewidths=0, label="Bin mean")

# Reference lines
g_ref = np.logspace(-13, -9, 300)
ax_rar.plot(np.log10(g_ref), np.log10(rar_ref(g_ref)),
            color="k", lw=1.4, ls="--", zorder=2, label=r"McGaugh+16")
ax_rar.plot([-13, -9], [-13, -9], color=GRAY, lw=0.8, ls=":", zorder=2, label="1:1")

ax_rar.set_xlabel(r"$\log_{10}(g_\mathrm{bar}\ [\mathrm{m\,s^{-2}}])$")
ax_rar.set_ylabel(r"$\log_{10}(g_\mathrm{obs}\ [\mathrm{m\,s^{-2}}])$")
ax_rar.set_xlim(-13.5, -9)
ax_rar.set_ylim(-13.5, -9)
ax_rar.xaxis.set_minor_locator(ticker.MultipleLocator(0.5))
ax_rar.yaxis.set_minor_locator(ticker.MultipleLocator(0.5))
ax_rar.legend(loc="upper left", fontsize=8)
ax_rar.set_title("(b) Radial Acceleration Relation (RAR)", pad=4)

# ---------------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------------
out = ROOT / "figures"
out.mkdir(exist_ok=True)
fig.savefig(out / "btfr_rar_sra_T.pdf", bbox_inches="tight")
fig.savefig(out / "btfr_rar_sra_T.png", dpi=200, bbox_inches="tight")
print(f"Saved {out}/btfr_rar_sra_T.{{pdf,png}}")

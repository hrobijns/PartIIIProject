"""
Joint figure: NGC4100 SR-A corner plot (top) + rotation curve (bottom).
Saves figures/NGC4100_joint.{pdf,png}
"""

import sys, warnings
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import corner
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
from profiles import vdm2_SR_A

# ── Paths ─────────────────────────────────────────────────────────────────────
GALAXY       = "NGC4100"
MCMC_CSV     = ROOT / "outputs/MCMC/thesis/SR-A.csv"
SAMPLES_NPZ  = ROOT / "outputs/MCMC/thesis/SR-A_samples.npz"
SPARC_DIR    = ROOT / "data/SPARC"
OUT_STEM     = ROOT / "figures/NGC4100_joint"

# ── Style ─────────────────────────────────────────────────────────────────────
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
    "legend.fontsize":     13,
    "savefig.dpi":         300,
})

_C_GAS  = "#009E73"
_C_DISK = "#E69F00"
_C_DM   = "#0072B2"
_C_TOT  = "#D55E00"
_CORNER_COLOR = "#1f6ea8"

# ── Load data ─────────────────────────────────────────────────────────────────
csv  = pd.read_csv(MCMC_CSV).set_index("galaxy")
row  = csv.loc[GALAXY]
data = np.load(SAMPLES_NPZ, allow_pickle=False)

has_bulge   = bool(row["has_bulge"])
samples_raw = data[GALAXY]          # (16000, 6)

# Transform samples: exp(ln_upsd), keep ln_a/ln_b, exp(ln_fD), rad→deg, keep γ
def transform(s, has_bulge):
    s = s.copy()
    col = 0
    s[:, col] = np.exp(s[:, col])       # ln Υ_d → Υ_d
    col += 1
    if has_bulge:
        s[:, col] = np.exp(s[:, col])   # ln Υ_b → Υ_b
        col += 1
    col += 1                             # ln a (keep)
    col += 1                             # ln b (keep)
    s[:, col] = np.exp(s[:, col])       # ln fD → fD
    col += 1
    s[:, col] = np.rad2deg(s[:, col])   # i_rad → i_deg
    return s

samples = transform(samples_raw, has_bulge)

labels = [r"$\Upsilon_\mathrm{d}$"]
if has_bulge:
    labels.append(r"$\Upsilon_\mathrm{b}$")
labels += [r"$\ln c$", r"$\ln d$", r"$f_D$", r"$i\ [^\circ]$", r"$\gamma$"]

ndim = samples.shape[1]

# ── Rotation curve data ───────────────────────────────────────────────────────
cols = ["Rad_kpc","Vobs_km/s","errV_km/s","Vgas_km/s",
        "Vdisk_km/s","Vbul_km/s","SBdisk_L/pc^2","SBbul_L/pc^2"]
gdf = (pd.read_csv(SPARC_DIR / f"{GALAXY}_rotmod.dat",
                   comment="#", sep=r"\s+", names=cols)
       .sort_values("Rad_kpc").reset_index(drop=True))

fD       = float(row["fD"])
i0_rad   = np.deg2rad(float(row["Inc_deg_0"]))
i_rad    = np.deg2rad(float(row["i_deg"]))
upsd     = float(row["upsilon_disk"])
a        = float(row["a"])
b        = float(row["b_kpc"])
gamma    = float(row["gamma"])
chi2     = float(row["chi2_reduced"])

sin_ratio = np.sin(i0_rad) / np.sin(i_rad)
r_data    = gdf["Rad_kpc"].values * fD
vobs      = gdf["Vobs_km/s"].values * sin_ratio
verr      = gdf["errV_km/s"].values * sin_ratio
vgas2     = np.sign(gdf["Vgas_km/s"].values) * gdf["Vgas_km/s"].values**2 * fD
vd2       = gdf["Vdisk_km/s"].values**2 * fD

r_fine    = np.linspace(r_data.min(), r_data.max() * 1.05, 500)
vdm2_fine = vdm2_SR_A(r_fine, a, b, gamma)
vgas2_f   = np.interp(r_fine, r_data, vgas2)
vd2_f     = np.interp(r_fine, r_data, vd2)

v_gas  = np.sign(vgas2_f) * np.sqrt(np.abs(vgas2_f))
v_disk = np.sqrt(np.maximum(upsd * vd2_f, 0.0))
v_dm   = np.sqrt(np.maximum(vdm2_fine, 0.0))
v_tot  = np.sqrt(np.maximum(vgas2_f + upsd*vd2_f + vdm2_fine, 0.0))

# ── Build joint figure ────────────────────────────────────────────────────────
# Corner plot occupies top ~80%, rotation curve bottom ~20%
fig = plt.figure(figsize=(10, 13))
gs  = fig.add_gridspec(2, 1, height_ratios=[4.5, 1.5], hspace=0.08)

subfig_top = fig.add_subfigure(gs[0])
subfig_bot = fig.add_subfigure(gs[1])

# ── Corner ────────────────────────────────────────────────────────────────────
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    corner.corner(
        samples,
        labels=labels,
        fig=subfig_top,
        show_titles=True,
        title_fmt=".3f",
        title_kwargs={"fontsize": 15, "pad": 8},
        label_kwargs={"fontsize": 17},
        quantiles=[0.16, 0.50, 0.84],
        smooth=1.0,
        plot_datapoints=False,
        fill_contours=True,
        levels=(0.68, 0.95),
        color=_CORNER_COLOR,
    )

for ax in subfig_top.axes:
    ax.tick_params(labelsize=12, direction="in", top=True, right=True)
    for lbl in ax.get_xticklabels():
        lbl.set_rotation(90); lbl.set_ha("center")
    for lbl in ax.get_yticklabels():
        lbl.set_rotation(0); lbl.set_ha("right")

# Strip variable names from titles, keep values only
axes_grid = np.array(subfig_top.axes).reshape((ndim, ndim))
for i in range(ndim):
    ax = axes_grid[i, i]
    t  = ax.get_title()
    if " = " in t:
        ax.set_title(t.split(" = ", 1)[1], fontsize=15, pad=8)


# ── Rotation curve ────────────────────────────────────────────────────────────
# Centre a narrow axes in the bottom subfigure
ax = subfig_bot.add_axes([0.0719, 0.06, 0.8993, 0.897])

lw = 1.8
ax.errorbar(r_data, vobs, yerr=verr,
            fmt="o", color="k", ms=5.0, capsize=2.5,
            lw=0.8, elinewidth=0.8, label="Observed", zorder=5)
ax.plot(r_fine, v_gas,  color=_C_GAS,  lw=lw,       label="Gas")
ax.plot(r_fine, v_disk, color=_C_DISK, lw=lw,       label="Disc")
ax.plot(r_fine, v_dm,   color=_C_DM,   lw=lw+0.3,   label="DM halo")
ax.plot(r_fine, v_tot,  color=_C_TOT,  lw=lw+0.6,   label="Total (fit)")

ax.set_xlabel(r"Radius $[\mathrm{kpc}]$")
ax.set_ylabel(r"$V\ [\mathrm{km\,s^{-1}}]$")
ax.set_xlim(left=0.0)
ax.set_ylim(bottom=min(0.0, v_gas.min()) * 1.15)
ax.xaxis.set_minor_locator(ticker.AutoMinorLocator())
ax.yaxis.set_minor_locator(ticker.AutoMinorLocator())
leg = ax.legend(loc="lower right", labelspacing=0.3, handlelength=1.2,
                frameon=True, framealpha=0.85, edgecolor="0.80")
leg.get_frame().set_linewidth(0.5)

# ── Save ──────────────────────────────────────────────────────────────────────
OUT_STEM.parent.mkdir(exist_ok=True)
fig.savefig(str(OUT_STEM) + ".pdf", bbox_inches="tight")
fig.savefig(str(OUT_STEM) + ".png", dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"Saved {OUT_STEM}.pdf / .png")

"""
make_all_rotation_curves_SR_A.py — Batch rotation curve plots for all converged SR-A fits.

For each converged galaxy in outputs/MCMC/thesis/SR-A.csv, produces a single-panel
rotation curve plot showing gas, disc, DM halo, and total velocity components.

Output: figures/rotation_curves_SR-A/<GALAXY>.pdf  (and .png)
"""

import sys
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from pathlib import Path
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
from profiles import vdm2_SR_A

# ── Style ─────────────────────────────────────────────────────────────────────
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
    "axes.linewidth":      0.6,
    "lines.linewidth":     1.6,
    "legend.frameon":      True,
    "legend.fontsize":     10,
    "savefig.dpi":         300,
})

_C_GAS  = "#009E73"
_C_DISK = "#E69F00"
_C_BUL  = "#CC79A7"
_C_DM   = "#0072B2"
_C_TOT  = "#D55E00"

# ── Paths ─────────────────────────────────────────────────────────────────────
MCMC_CSV  = ROOT / "outputs/MCMC/thesis/SR-A.csv"
SPARC_DIR = ROOT / "data/SPARC"
OUT_DIR   = ROOT / "outputs/MCMC/thesis/rotation_curves_SR-A"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Column names for SPARC .dat files ─────────────────────────────────────────
_COLS = ["Rad_kpc", "Vobs_km/s", "errV_km/s", "Vgas_km/s",
         "Vdisk_km/s", "Vbul_km/s", "SBdisk_L/pc^2", "SBbul_L/pc^2"]


def plot_rotation_curve(galaxy: str, row: pd.Series) -> None:
    dat_path = SPARC_DIR / f"{galaxy}_rotmod.dat"
    if not dat_path.exists():
        print(f"  [skip] no .dat file for {galaxy}")
        return

    gdf = (pd.read_csv(dat_path, comment="#", sep=r"\s+", names=_COLS)
           .sort_values("Rad_kpc").reset_index(drop=True))

    fD        = float(row["fD"])
    i0_rad    = np.deg2rad(float(row["Inc_deg_0"]))
    i_rad     = np.deg2rad(float(row["i_deg"]))
    upsd      = float(row["upsilon_disk"])
    has_bulge = bool(row["has_bulge"])
    upsb      = float(row["upsilon_bulge"]) if has_bulge else 0.0
    a         = float(row["a"])
    b         = float(row["b_kpc"])
    gamma     = float(row["gamma"])
    chi2      = float(row["chi2_reduced"])

    sin_ratio = np.sin(i0_rad) / np.sin(i_rad)
    r_data    = gdf["Rad_kpc"].values * fD
    vobs      = gdf["Vobs_km/s"].values  * sin_ratio
    verr      = gdf["errV_km/s"].values  * sin_ratio
    vgas2     = np.sign(gdf["Vgas_km/s"].values) * gdf["Vgas_km/s"].values**2 * fD
    vd2       = gdf["Vdisk_km/s"].values**2 * fD
    vb2       = gdf["Vbul_km/s"].values**2  * fD if has_bulge else None

    r_fine    = np.linspace(r_data.min(), r_data.max() * 1.05, 500)
    vdm2_fine = vdm2_SR_A(r_fine, a, b, gamma)
    vgas2_f   = np.interp(r_fine, r_data, vgas2)
    vd2_f     = np.interp(r_fine, r_data, vd2)

    v_gas  = np.sign(vgas2_f) * np.sqrt(np.abs(vgas2_f))
    v_disk = np.sqrt(np.maximum(upsd * vd2_f, 0.0))
    v_dm   = np.sqrt(np.maximum(vdm2_fine, 0.0))

    bary2 = vgas2_f + upsd * vd2_f
    if has_bulge and vb2 is not None:
        vb2_f  = np.interp(r_fine, r_data, vb2)
        v_bul  = np.sqrt(np.maximum(upsb * vb2_f, 0.0))
        bary2 += upsb * vb2_f
    else:
        v_bul = None

    v_tot = np.sqrt(np.maximum(bary2 + vdm2_fine, 0.0))

    # ── Plot ──────────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(5.5, 3.8))

    lw = 1.8
    ax.errorbar(r_data, vobs, yerr=verr,
                fmt="o", color="k", ms=4.5, capsize=2.5,
                lw=0.8, elinewidth=0.8, label="Observed", zorder=5)
    ax.plot(r_fine, v_gas,  color=_C_GAS,  lw=lw,     label="Gas")
    ax.plot(r_fine, v_disk, color=_C_DISK, lw=lw,     label="Disc")
    if v_bul is not None:
        ax.plot(r_fine, v_bul, color=_C_BUL, lw=lw,   label="Bulge")
    ax.plot(r_fine, v_dm,   color=_C_DM,   lw=lw+0.3, label="DM halo (SR-A)")
    ax.plot(r_fine, v_tot,  color=_C_TOT,  lw=lw+0.6, label="Total")

    ax.set_xlabel(r"Radius $[\mathrm{kpc}]$")
    ax.set_ylabel(r"$V\ [\mathrm{km\,s^{-1}}]$")
    ax.set_title(rf"{galaxy} \ \ $\chi^2_\nu = {chi2:.2f}$", pad=4)
    ax.set_xlim(left=0.0)
    ax.set_ylim(bottom=min(0.0, v_gas.min()) * 1.15)
    ax.xaxis.set_minor_locator(ticker.AutoMinorLocator())
    ax.yaxis.set_minor_locator(ticker.AutoMinorLocator())

    leg = ax.legend(loc="lower right", labelspacing=0.3, handlelength=1.2,
                    framealpha=0.85, edgecolor="0.80")
    leg.get_frame().set_linewidth(0.5)

    fig.tight_layout(pad=0.4)
    stem = OUT_DIR / galaxy
    fig.savefig(str(stem) + ".pdf", bbox_inches="tight")
    fig.savefig(str(stem) + ".png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# ── Main ──────────────────────────────────────────────────────────────────────
csv = pd.read_csv(MCMC_CSV)
converged = csv[csv["converged"]].set_index("galaxy")
print(f"Plotting rotation curves for {len(converged)} converged SR-A galaxies → {OUT_DIR}")

for galaxy, row in tqdm(converged.iterrows(), total=len(converged), unit="galaxy"):
    plot_rotation_curve(galaxy, row)

print(f"\nDone. {len(converged)} figures saved to {OUT_DIR}/")

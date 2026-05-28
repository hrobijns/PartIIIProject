"""
plot_profile_density_sra.py — SR-A implied DM density profiles.

Derives ρ(x) from the velocity profile via:
  M(<x) ∝ x · f(x, γ)
  ρ(x)  ∝ (1/x²) · d[x · f(x, γ)] / dx

Two panels:
  (a) Normalised density ρ(x) — log-log
  (b) Logarithmic density slope d ln ρ / d ln x
"""

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import matplotlib.cm as cm
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
OUT  = ROOT / "figures"
OUT.mkdir(exist_ok=True)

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
    "lines.linewidth":     1.2,
    "legend.frameon":      False,
    "legend.fontsize":     10,
    "figure.dpi":          150,
    "savefig.dpi":         300,
})

# ── x grid (fine, log-spaced to resolve inner behaviour) ──────────────────────
x = np.geomspace(0.03, 30.0, 8000)

def sr_a_f(x, gamma):
    xc = np.maximum(x, 1e-12)
    return xc**(-gamma) * np.arctan(3.0 * np.log1p(xc**(1.0 + 2.0 * gamma)))

def density_from_f(x, f_vals):
    """ρ(x) ∝ (1/x²) · d(x·f)/dx, computed via central differences on log grid."""
    mass = x * f_vals                          # M(<x) ∝ x·f(x)
    lx   = np.log(x)
    # d(mass)/d(ln x) via gradient on log x, then divide by x to get d/dx
    dmass_dlnx = np.gradient(mass, lx)
    rho = dmass_dlnx / x**3                    # = d(x·f)/dx / x² → ρ ∝ this
    return np.maximum(rho, 1e-30)

def normalise(x, rho, x_ref=5.0):
    rho_ref = np.interp(x_ref, x, rho)
    return rho / rho_ref

# ── SR-A family ────────────────────────────────────────────────────────────────
g_vals  = [0.1, 0.3, 0.5, 0.7, 0.9]
colors  = [cm.Oranges(v) for v in np.linspace(0.90, 0.35, len(g_vals))]

sra_curves = []
for g, col in zip(g_vals, colors):
    f    = sr_a_f(x, g)
    rho  = density_from_f(x, f)
    rho  = normalise(x, rho, x_ref=1.0)
    slp  = np.gradient(np.log(rho), np.log(x))
    sra_curves.append((rf"$\gamma = {g}$", rho, slp, col))

# ── Figure ─────────────────────────────────────────────────────────────────────
fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(8.28, 3.4))

# ── Panel (a): density ────────────────────────────────────────────────────────
for label, rho, _, col in sra_curves:
    ax_a.plot(x, rho, color=col, label=label)

ax_a.set_xscale("log")
ax_a.set_yscale("log")
ax_a.set_xlim(0.05, 5.0)
ax_a.set_ylim(1e-2, None)
ax_a.set_xlabel(r"$x \equiv r/d$")
ax_a.set_ylabel(r"$\rho(x)\ /\ \rho(x{=}1)$")
ax_a.set_title("(a) SR-A implied density", pad=4)
ax_a.legend(loc="lower left", labelspacing=0.3, handlelength=1.2, ncol=1)
ax_a.yaxis.set_minor_locator(ticker.LogLocator(subs="all", numticks=10))

# ── Panel (b): logarithmic slope ──────────────────────────────────────────────
for label, _, slp, col in sra_curves:
    ax_b.plot(x, slp, color=col, label=label)

# Asymptote reference lines
_c   = "0.25"
_akw = dict(color=_c, lw=0.9, ls=":", alpha=0.85, zorder=0)
_tkw = dict(color=_c, alpha=0.85, fontsize=10)

for y, lbl, xpos, ha, box in [
    ( 0.0, r"pISO inner ($x\!\to\!0$)",      0.75, "left",  False),
    (-1.0, r"NFW inner ($x\!\to\!0$)",       0.75, "left",  False),
    (-2.0, r"pISO outer ($x\!\to\!\infty$)", 12.0, "right", False),
    (-3.0, r"NFW outer ($x\!\to\!\infty$)",  12.0, "right", True),
]:
    ax_b.axhline(y, **_akw)
    kw = dict(**_tkw, va="bottom", ha=ha)
    if box:
        kw["bbox"] = dict(facecolor="white", edgecolor="none",
                          alpha=0.75, boxstyle="square,pad=0.15")
    ax_b.text(xpos, y + 0.12, lbl, **kw)

ax_b.set_xscale("log")
ax_b.set_xlim(0.05, 20.0)
ax_b.set_ylim(-4.2, 0.8)
ax_b.set_xlabel(r"$x \equiv r/d$")
ax_b.set_ylabel(r"$\mathrm{d}\ln\rho\,/\,\mathrm{d}\ln x$", labelpad=-2)
ax_b.set_title("(b) Logarithmic density slope", pad=4)
ax_b.yaxis.set_minor_locator(ticker.AutoMinorLocator())
ax_b.legend(loc="lower left", labelspacing=0.3, handlelength=1.2,
            frameon=True, framealpha=0.75, edgecolor="none")

fig.tight_layout(pad=0.4, w_pad=2.5)

stem = str(OUT / "profiles_density_SR_A")
fig.savefig(stem + ".pdf", bbox_inches="tight")
fig.savefig(stem + ".png", dpi=150, bbox_inches="tight")
print(f"Saved -> {stem}.{{pdf,png}}")

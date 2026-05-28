"""
profiles.py — DM halo profiles from Li et al. (2020), arXiv:2001.10538.

Seven profiles: pISO, Burkert, NFW, Einasto, DC14, coreNFW, Lucky13.

All profiles have signature  f(r, a, b[, γ]) → V²_DM  [km²/s²]
built via the factory:

    vdm2_profile(shape, *, density=False)
        shape(x)        or  shape(x, γ)     where x = r/b
        density=False → V²_DM = a · shape(x)
        density=True  → V²_DM(r) = (a/r) ∫₀ʳ shape(r'/b) r'² dr'
                         a [km²/s²/kpc²] absorbs 4πGρ₀
"""

import inspect
import numpy as np
from scipy.integrate import cumulative_trapezoid
from typing import Callable

###############################################################################
# FACTORY

def vdm2_profile(f: Callable, *, density: bool = False) -> Callable:
    two_param = len(inspect.signature(f).parameters) >= 2

    def _jeans(r, a, b, h, n_fine=200):
        r_max = r.max()
        r_fine = np.linspace(0.0, r_max, n_fine + 1)
        x_fine = np.where(r_fine > 0, r_fine / b, 1.0)
        ig_fine = np.where(r_fine > 0, h(x_fine) * r_fine**2, 0.0)
        cum_fine = cumulative_trapezoid(ig_fine, r_fine, initial=0.0)
        cum_at_r = np.interp(r, r_fine, cum_fine)
        return np.where(r > 0, a * cum_at_r / r, 0.0)

    if density and two_param:
        def _profile(r, a, b, gamma): return _jeans(r, a, b, lambda x: f(x, gamma))
    elif density:
        def _profile(r, a, b): return _jeans(r, a, b, f)
    elif two_param:
        def _profile(r, a, b, gamma): return a * f(r / b, gamma)
    else:
        def _profile(r, a, b): return a * f(r / b)
    return _profile

###############################################################################
# 7 PROFILES — Li et al. (2020)

# pISO  ρ = ρ₀/(1+x²)  →  f(x) = 1 − atan(x)/x
vdm2_pISO = vdm2_profile(
    lambda x: np.where(x > 0, 1.0 - np.arctan(np.maximum(x, 1e-12)) / np.maximum(x, 1e-12), 0.0)
)

# Burkert  ρ = ρ₀/((1+x)(1+x²))  →  f(x) = (ln(1+x²)/2 + ln(1+x) − atan(x)) / x
def _burkert(x):
    safe = np.maximum(x, 1e-12)
    return np.where(x > 0, (0.5 * np.log1p(safe**2) + np.log1p(safe) - np.arctan(safe)) / safe, 0.0)
vdm2_Burkert = vdm2_profile(_burkert)

# NFW  ρ ∝ 1/(x(1+x)²)  →  f(x) = (ln(1+x) − x/(1+x)) / x
def _nfw(x):
    safe = np.maximum(x, 1e-12)
    return np.where(x > 0, (np.log1p(safe) - safe / (1.0 + safe)) / safe, 0.0)
vdm2_NFW = vdm2_profile(_nfw)

# Einasto  ρ = ρ₀ exp(−(2/α)·(x^α−1)),  α > 0  (density integral)
vdm2_Einasto = vdm2_profile(
    lambda x, alpha: np.exp(-(2.0 / alpha) * (np.maximum(x, 1e-12)**alpha - 1.0)),
    density=True,
)

# DC14  ρ ∝ x^{−γ}(1+x^α)^{−(β−γ)/α},  shape params from SHM ratio X = log₁₀(M★/M₂₀₀)
# X ∈ (−4.1, −1.3);  density integral via vdm2_profile
def _dc14_density(x, X):
    X = float(np.clip(X, -4.1, -1.3))
    alpha = 2.94 - np.log10((10**(X + 2.33))**(-1.08) + (10**(X + 2.33))**2.29)
    beta  = 4.23 + 1.34 * X + 0.26 * X**2
    gamma = -0.06 + np.log10((10**(X + 2.56))**(-0.68) + 10**(X + 2.56))
    x = np.maximum(x, 1e-12)
    return x**(-gamma) * (1.0 + x**alpha)**(-(beta - gamma) / alpha)

vdm2_DC14 = vdm2_profile(_dc14_density, density=True)

# coreNFW  M(r) = M_NFW(r)·tanh(r/rc)^n,  n ∈ (0,1) as shape param, rcore = b (rs)
# Simplification: rc = rs; in Li+2020 rc = 1.75·R_half (not available generically)
def _corenfw_shape(x, n):
    x = np.maximum(x, 1e-12)
    m_nfw = np.log1p(x) - x / (1.0 + x)
    return m_nfw * np.tanh(x)**n / x

vdm2_coreNFW = vdm2_profile(_corenfw_shape)

# Lucky13  ρ ∝ 1/(1+x)³  →  f(x) = (ln(1+x) + 2/(1+x) − 1/(2(1+x)²) − 3/2) / x
def _lucky13(x):
    safe = np.maximum(x, 1e-12)
    numer = np.log1p(safe) + 2.0 / (1.0 + safe) - 0.5 / (1.0 + safe)**2 - 1.5
    return np.where(x > 0, numer / safe, 0.0)
vdm2_Lucky13 = vdm2_profile(_lucky13)

# SR-A  HOF C11 from production run (20260520_213908_hhLWdV)
# f = #3 · atan(#6 · log1p((#1/#3)/#3))  where #1=x, #3=x^{-γ}, #6=3
# → x^{-γ} · atan(3 · log1p(x^{1+2γ})),  γ ∈ (0, 1)
def _sr_a_shape(x, gamma):
    x = np.maximum(x, 1e-12)
    return x**(-gamma) * np.arctan(3.0 * np.log1p(x**(1.0 + 2.0 * gamma)))

vdm2_SR_A = vdm2_profile(_sr_a_shape)

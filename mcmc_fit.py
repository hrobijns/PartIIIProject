"""
mcmc_fit.py — MCMC rotation curve fitting for SPARC galaxies.
Follows Li et al. (2020): marginalises over distance D and inclination i.

Model:  V²_tot = sign(Vgas)·Vgas²·f_D + Υ_d·Vdisk²·f_D + Υ_b·Vbul²·f_D + V²_DM(r·f_D; a, b[,γ])

All dm_profile callables must conform to:
    dm_profile(r, a, b[, γ]) → V²_DM   [km²/2s²]

Use vdm2_profile() from profiles.py to wrap shape/density functions.

Usage:
    df = produce_SPARC_df("data/SPARC", quality=1)
    results = fit_all_galaxies(df, "data/SPARC/galaxy_parameters.csv", vdm2_pISO)  # from profiles.py
"""

import warnings
import numpy as np
import pandas as pd
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Callable
from scipy.optimize import minimize
from scipy.special import gammaln
import emcee
from tqdm import tqdm

###################################################################################################
# CONSTANTS

_LN_A_BOUNDS = (-2.0, 20.0)
_LN_B_BOUNDS = (-5.0,  8.0)
_MU_DISK     = np.log(0.5)
_MU_BULGE    = np.log(0.7)
_SIGMA_UPS   = 0.1 * np.log(10) # 0.1 dex
_NU_T        = 3.0 # student-t degrees of freedom
_SIGMA_FLOOR = 0.5 # km/s, quadrature velocity error floor
_LOG_NORM_T  = (gammaln((_NU_T + 1) / 2) - gammaln(_NU_T / 2)
                - 0.5 * np.log(_NU_T * np.pi)) # per-point Student-t log normalisation

###################################################################################################
# PARAMETER DATACLASS

@dataclass
class FitParams:
    """Named parameter container; serializes to/from flat θ vector for emcee."""
    ln_upsd: float
    ln_a:    float
    ln_b:    float
    ln_fD:   float
    i_rad:   float
    ln_upsb: float | None = None   # None when bulgeless
    gamma:   float | None = None   # None when no shape parameter

    @property
    def upsd(self) -> float: return np.exp(self.ln_upsd)
    @property
    def upsb(self) -> float: return np.exp(self.ln_upsb) if self.ln_upsb is not None else 0.0
    @property
    def a(self)    -> float: return np.exp(self.ln_a)
    @property
    def b(self)    -> float: return np.exp(self.ln_b)
    @property
    def fD(self)   -> float: return np.exp(self.ln_fD)

    @staticmethod
    def _names(has_bulge: bool, extra_param: bool) -> list[str]:
        names = ["ln_upsd"]
        if has_bulge: names.append("ln_upsb")
        names += ["ln_a", "ln_b", "ln_fD", "i_rad"]
        if extra_param: names.append("gamma")
        return names

    @classmethod
    def from_theta(cls, theta: np.ndarray, has_bulge: bool, extra_param: bool) -> "FitParams":
        return cls(**dict(zip(cls._names(has_bulge, extra_param), theta)))

    def to_theta(self) -> np.ndarray:
        names = self._names(self.ln_upsb is not None, self.gamma is not None)
        return np.array([getattr(self, n) for n in names])

    @staticmethod
    def ndim(has_bulge: bool, extra_param: bool) -> int:
        return len(FitParams._names(has_bulge, extra_param))

    @staticmethod
    def idx(has_bulge: bool, extra_param: bool) -> dict[str, int]:
        return {n: i for i, n in enumerate(FitParams._names(has_bulge, extra_param))}

###################################################################################################
# GALAXY DATA

@dataclass
class GalaxyData:
    r_tab:     np.ndarray
    vobs_tab:  np.ndarray
    verr_tab:  np.ndarray
    vgas_tab:  np.ndarray
    vdisk_tab: np.ndarray
    vbul_tab:  np.ndarray
    i0_rad:    float
    sig_i_rad: float
    sig_ln_fD: float
    has_bulge: bool


def _galaxy_data(galaxy_df: pd.DataFrame, galaxy_info: dict) -> GalaxyData:
    vbul = galaxy_df["Vbul_km/s"].values.astype(float)
    return GalaxyData(
        r_tab     = galaxy_df["Rad_kpc"].values.astype(float),
        vobs_tab  = galaxy_df["Vobs_km/s"].values.astype(float),
        verr_tab  = galaxy_df["errV_km/s"].values.astype(float),
        vgas_tab  = galaxy_df["Vgas_km/s"].values.astype(float),
        vdisk_tab = galaxy_df["Vdisk_km/s"].values.astype(float),
        vbul_tab  = vbul,
        i0_rad    = np.deg2rad(galaxy_info["Inc_deg"]),
        sig_i_rad = np.deg2rad(galaxy_info["e_Inc_deg"]),
        sig_ln_fD = galaxy_info["e_D_Mpc"] / galaxy_info["D_Mpc"],
        has_bulge = bool((vbul > 0).any()),
    )

###################################################################################################
# FORWARD MODEL

def _forward(p: FitParams, gdat: GalaxyData, dm_profile: Callable) -> SimpleNamespace:
    """
    Evaluate the rotation curve model at data radii.
    Applies inclination and distance corrections; returns all V² components.
    """
    sin_ratio = np.sin(gdat.i0_rad) / np.sin(p.i_rad)
    vobs = gdat.vobs_tab * sin_ratio
    verr = np.sqrt((gdat.verr_tab * sin_ratio) ** 2 + _SIGMA_FLOOR ** 2)

    f_D   = p.fD
    r     = gdat.r_tab   * f_D
    vgas2 = np.sign(gdat.vgas_tab) * gdat.vgas_tab ** 2 * f_D
    vd2   = gdat.vdisk_tab ** 2 * f_D
    vb2   = gdat.vbul_tab  ** 2 * f_D

    dm_args = (r, p.a, p.b) + ((p.gamma,) if p.gamma is not None else ())
    vdm2   = dm_profile(*dm_args)
    v2_tot = vgas2 + p.upsd * vd2 + p.upsb * vb2 + vdm2

    return SimpleNamespace(
        r=r, vobs=vobs, verr=verr,
        vgas2=vgas2, vd2=vd2, vb2=vb2, vdm2=vdm2,
        v2_tot=v2_tot, upsd=p.upsd, upsb=p.upsb,
    )

###################################################################################################
# STATISTICS

def _log_prior(p: FitParams, gdat: GalaxyData, gamma_range: tuple) -> float:
    if not (_LN_A_BOUNDS[0] < p.ln_a  < _LN_A_BOUNDS[1]): return -np.inf
    if not (_LN_B_BOUNDS[0] < p.ln_b  < _LN_B_BOUNDS[1]): return -np.inf
    if not (0.0 < p.i_rad < np.pi / 2):                    return -np.inf
    if p.gamma is not None and not (gamma_range[0] < p.gamma < gamma_range[1]): return -np.inf

    lp  = -0.5 * ((p.ln_upsd - _MU_DISK)   / _SIGMA_UPS)   ** 2
    lp += -0.5 * (p.ln_fD                   / gdat.sig_ln_fD) ** 2
    lp += -0.5 * ((p.i_rad   - gdat.i0_rad) / gdat.sig_i_rad) ** 2
    if gdat.has_bulge:
        lp += -0.5 * ((p.ln_upsb - _MU_BULGE) / _SIGMA_UPS) ** 2
    return lp


def _log_likelihood(fwd: SimpleNamespace) -> float:
    if not np.all(np.isfinite(fwd.v2_tot)) or np.any(fwd.v2_tot < 0.0):
        return -np.inf
    v_pred = np.sqrt(fwd.v2_tot)
    z2 = ((fwd.vobs - v_pred) / fwd.verr) ** 2
    n  = len(z2)
    return (n * _LOG_NORM_T
            - np.sum(np.log(fwd.verr))
            - 0.5 * (_NU_T + 1) * np.sum(np.log1p(z2 / _NU_T)))


def _build_log_posterior(
    gdat: GalaxyData, dm_profile: Callable,
    has_bulge: bool, extra_param: bool, gamma_range: tuple,
) -> Callable:
    def log_post(theta: np.ndarray) -> float:
        p = FitParams.from_theta(theta, has_bulge, extra_param)
        lp = _log_prior(p, gdat, gamma_range)
        if not np.isfinite(lp):
            return -np.inf
        return lp + _log_likelihood(_forward(p, gdat, dm_profile))
    return log_post

###################################################################################################
# INITIALISATION

def _initial_theta(
    log_post: Callable, has_bulge: bool, extra_param: bool,
    gamma_range: tuple, n_tries: int = 5, density_mode: bool = False,
) -> np.ndarray:
    """Find a good starting θ by Nelder-Mead over multiple random restarts."""
    rng = np.random.default_rng()
    lo, hi = gamma_range
    # density profiles: a ~ 4πGρ₀ in km²/s²/kpc²; typical range e^{-3}..e^5 ≈ 0.05..150
    ln_a_default = np.log(1e4) if not density_mode else np.log(10.0)
    ln_a_lo      = 5.0         if not density_mode else -3.0
    ln_a_hi      = 12.0        if not density_mode else  5.0

    def _make_start(random: bool = False) -> np.ndarray:
        return FitParams(
            ln_upsd = rng.uniform(-0.8, 0.2)          if random else np.log(0.5),
            ln_upsb = rng.uniform(-0.5, 0.5)          if (has_bulge and random) else (np.log(0.7) if has_bulge else None),
            ln_a    = rng.uniform(ln_a_lo, ln_a_hi)   if random else ln_a_default,
            ln_b    = rng.uniform(-2.0, 3.0)          if random else np.log(5.0),
            ln_fD   = rng.uniform(-0.3, 0.3)          if random else 0.0,
            i_rad   = rng.uniform(0.5, 1.4)           if random else 1.0,
            gamma   = rng.uniform(lo+0.01, hi-0.01)   if (extra_param and random) else (1.0 if extra_param else None),
        ).to_theta()

    starts = [_make_start(False)] + [_make_start(True) for _ in range(n_tries - 1)]
    best_x, best_val = None, -np.inf
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for x0 in starts:
            res = minimize(lambda t: -log_post(t), x0, method="Nelder-Mead",
                           options={"maxiter": 5000, "xatol": 1e-4, "fatol": 1e-4})
            val = log_post(res.x)
            if val > best_val:
                best_val, best_x = val, res.x
    return best_x if best_x is not None else starts[0]

###################################################################################################
# PUBLIC API

def fit_galaxy(
    galaxy_df: pd.DataFrame,
    galaxy_info: dict,
    dm_profile: Callable,
    extra_param: bool = False,
    extra_param_range: tuple = (0.0, 3.0),
    n_walkers: int = 32,
    n_steps: int = 2000,
    n_burn: int = 500,
    max_steps: int | None = None,
    min_n_eff: int = 200,
    progress: bool = False,
    return_samples: bool = False,
    density_mode: bool = False,
) -> dict:
    """
    MCMC fit for a single galaxy.

    galaxy_df      : DataFrame slice (from produce_SPARC_df).
    galaxy_info    : dict with D_Mpc, e_D_Mpc, Inc_deg, e_Inc_deg.
    dm_profile     : (r, a, b[, γ]) → V²_DM. All profiles in profiles.py conform to this.
    extra_param    : Fit a shape parameter γ ∈ extra_param_range (uniform prior).
    density_mode   : Set True for density profiles (rescales ln_a initialisation bounds).
    max_steps      : Hard cap on total MCMC steps (default 4 × n_steps). Chain extends in
                     chunks of n_steps until min_n_eff is reached or max_steps is hit.
    min_n_eff      : Target effective sample size before stopping extension (default 200).
    return_samples : If True, add 'samples' (n_post × ndim array) to the result for corner plots.
    """
    if max_steps is None:
        max_steps = 4 * n_steps

    gdat = _galaxy_data(galaxy_df, galaxy_info)
    has_bulge = gdat.has_bulge
    ndim = FitParams.ndim(has_bulge, extra_param)
    idx  = FitParams.idx(has_bulge, extra_param)
    n_walkers = max(n_walkers, 4 * ndim)

    log_post = _build_log_posterior(gdat, dm_profile, has_bulge, extra_param, extra_param_range)
    theta0   = _initial_theta(log_post, has_bulge, extra_param, extra_param_range,
                              density_mode=density_mode)

    rng = np.random.default_rng()
    pos = theta0 + 1e-3 * rng.standard_normal((n_walkers, ndim))
    pos[:, idx["i_rad"]] = np.clip(pos[:, idx["i_rad"]], 0.05, np.pi / 2 - 0.05)
    if extra_param:
        lo, hi = extra_param_range
        pos[:, idx["gamma"]] = np.clip(theta0[idx["gamma"]] + 0.5 * rng.standard_normal(n_walkers), lo + 0.01, hi - 0.01)

    # DEMove handles correlated posteriors (a↔b, upsilons↔a) much better than stretch
    moves = [(emcee.moves.DEMove(), 0.8), (emcee.moves.DESnookerMove(), 0.2)]
    sampler = emcee.EnsembleSampler(n_walkers, ndim, log_post, moves=moves)
    sampler.run_mcmc(pos, n_steps, progress=progress)

    # extend in n_steps chunks until min_n_eff reached or max_steps exhausted
    converged = False
    while sampler.iteration < max_steps:
        try:
            _tau = sampler.get_autocorr_time(quiet=True)
            _n_eff = (sampler.iteration - n_burn) * n_walkers / (2.0 * float(np.mean(_tau)))
            if _n_eff >= min_n_eff:
                converged = True
                break
        except Exception:
            pass
        extend_by = min(n_steps, max_steps - sampler.iteration)
        sampler.run_mcmc(None, extend_by, progress=progress)
    else:
        converged = False

    # final convergence check on the completed chain
    try:
        _tau_f = sampler.get_autocorr_time(quiet=True)
        converged = (sampler.iteration - n_burn) * n_walkers / (2.0 * float(np.mean(_tau_f))) >= min_n_eff
    except Exception:
        pass

    samples   = sampler.get_chain(discard=n_burn, flat=True)
    log_probs = sampler.get_log_prob(discard=n_burn, flat=True)
    acc_frac  = float(np.mean(sampler.acceptance_fraction))

    try:
        tau = sampler.get_autocorr_time(quiet=True)
        tau_mean = float(np.mean(tau))
        n_eff    = float((sampler.iteration - n_burn) * n_walkers / (2.0 * tau_mean))
    except Exception:
        tau_mean, n_eff = np.nan, np.nan
    p16, p50, p84 = np.percentile(samples, [16, 50, 84], axis=0)

    p_med = FitParams.from_theta(p50,                           has_bulge, extra_param)
    p_lo  = FitParams.from_theta(p16,                           has_bulge, extra_param)
    p_hi  = FitParams.from_theta(p84,                           has_bulge, extra_param)
    p_map = FitParams.from_theta(samples[np.argmax(log_probs)], has_bulge, extra_param)

    fwd     = _forward(p_map, gdat, dm_profile)
    v_pred  = np.sqrt(np.maximum(fwd.v2_tot, 0.0))
    chi2_red = float(np.sum(((fwd.vobs - v_pred) / fwd.verr) ** 2) / max(len(gdat.r_tab) - ndim, 1))

    result = {
        "upsilon_disk":    p_med.upsd, "upsilon_disk_lo": p_lo.upsd, "upsilon_disk_hi": p_hi.upsd,
        "upsilon_bulge":   p_med.upsb, "upsilon_bulge_lo": p_lo.upsb, "upsilon_bulge_hi": p_hi.upsb,
        "a":     p_med.a,  "a_lo":     p_lo.a,    "a_hi":     p_hi.a,
        "b_kpc": p_med.b,  "b_kpc_lo": p_lo.b,    "b_kpc_hi": p_hi.b,
        "fD":    p_med.fD, "fD_lo":    p_lo.fD,   "fD_hi":    p_hi.fD,
        "i_deg":    np.rad2deg(p_med.i_rad),
        "i_deg_lo": np.rad2deg(p_lo.i_rad),
        "i_deg_hi": np.rad2deg(p_hi.i_rad),
        "Inc_deg_0":           np.rad2deg(gdat.i0_rad),
        "chi2_reduced":        chi2_red,
        "n_data":              len(gdat.r_tab),
        "has_bulge":           has_bulge,
        "acceptance_fraction": acc_frac,
        "tau_mean":  tau_mean,
        "n_eff":     n_eff,
        "converged": converged,
        "n_steps_total": sampler.iteration,
    }
    if extra_param:
        result.update({"gamma": p_med.gamma, "gamma_lo": p_lo.gamma, "gamma_hi": p_hi.gamma})
    if return_samples:
        result["samples"] = samples
    return result


def fit_all_galaxies(
    df: pd.DataFrame,
    params_csv: str,
    dm_profile: Callable,
    extra_param: bool = False,
    extra_param_range: tuple = (0.0, 3.0),
    n_walkers: int = 32,
    n_steps: int = 2000,
    n_burn: int = 500,
    max_steps: int | None = None,
    min_n_eff: int = 200,
    galaxies: list | None = None,
    density_mode: bool = False,
    samples_path: str | None = None,
) -> pd.DataFrame:
    """
    Run per-galaxy MCMC fits for all (or a subset of) galaxies.

    params_csv   : galaxy_parameters.csv (provides D and Inc priors).
    galaxies     : Optional list of names; defaults to all in df.
    density_mode : Set True for density profiles (rescales ln_a initialisation bounds).
    max_steps    : Hard cap on total steps per galaxy (default 4 × n_steps).
    min_n_eff    : Target effective sample size before stopping extension (default 200).
    samples_path : If given, save per-galaxy posterior samples to this path as a
                   compressed .npz (keys = galaxy names, values = (n_post × ndim) arrays).
    """
    gparams = pd.read_csv(params_csv).set_index("galaxy")
    if galaxies is None:
        galaxies = sorted(df["galaxy"].unique())

    rows, n_failed = [], 0
    galaxy_samples: dict[str, np.ndarray] = {}
    _save_samples = samples_path is not None

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for gal in tqdm(galaxies, desc="Fitting galaxies"):
            gdf = df[df["galaxy"] == gal]
            has_bulge = bool((gdf["Vbul_km/s"] > 0).any())
            if len(gdf) < FitParams.ndim(has_bulge, extra_param) + 1 or gal not in gparams.index:
                n_failed += 1; continue
            row = gparams.loc[gal]
            galaxy_info = {k: row[k] for k in ("D_Mpc", "e_D_Mpc", "Inc_deg", "e_Inc_deg")}
            try:
                result = fit_galaxy(gdf, galaxy_info, dm_profile,
                                    extra_param, extra_param_range,
                                    n_walkers=n_walkers, n_steps=n_steps, n_burn=n_burn,
                                    max_steps=max_steps, min_n_eff=min_n_eff,
                                    density_mode=density_mode,
                                    return_samples=_save_samples)
                if _save_samples and "samples" in result:
                    galaxy_samples[gal] = result.pop("samples")
                result["galaxy"] = gal
                rows.append(result)
            except Exception:
                n_failed += 1

    results = pd.DataFrame(rows).reset_index(drop=True)

    if _save_samples and galaxy_samples:
        np.savez_compressed(samples_path, **galaxy_samples)

    _print_summary(results, n_failed)
    return results

###################################################################################################
# SUMMARY

def _print_summary(results: pd.DataFrame, n_failed: int) -> None:
    chi2 = results["chi2_reduced"]
    acc  = results["acceptance_fraction"]
    n, sep = len(results), "─" * 50
    print(f"\n{'MCMC fit summary':^50}\n{sep}")
    print(f"  Galaxies fitted : {n}   (failed / skipped: {n_failed})")
    print(f"  {'χ²_ν':<20} mean={chi2.mean():.3f}  median={chi2.median():.3f}")
    print(f"  {'acceptance frac':<20} mean={acc.mean():.3f}  median={acc.median():.3f}")
    good = (chi2 < 2).sum()
    print(f"  χ²_ν < 2 (good) : {good}/{n}  ({100*good/n:.0f}%)")
    if "tau_mean" in results.columns:
        tau  = results["tau_mean"].dropna()
        neff = results["n_eff"].dropna()
        if len(tau):
            print(f"  {'autocorr τ':<20} mean={tau.mean():.1f}  median={tau.median():.1f}")
            print(f"  {'n_eff':<20} mean={neff.mean():.0f}  median={neff.median():.0f}")
    if "converged" in results.columns:
        n_not_conv = (~results["converged"]).sum()
        if n_not_conv:
            names = results.loc[~results["converged"], "galaxy"].tolist() if "galaxy" in results.columns else []
            print(f"  ⚠ {n_not_conv} galaxies hit max_steps without reaching min_n_eff: {names}")
    if (acc < 0.15).sum():
        print(f"  ⚠ {(acc<0.15).sum()} galaxies: acceptance < 0.15")
    print(sep)

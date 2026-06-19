"""
core/wave_methods.py
Significant wave height (Hs) calculation — three methods.

Method A  Rectangular  Hs = 4σ(displacement)
Method B  Spectral     Hs = 4√m₀  via Welch PSD
Method C  Zero-crossing  Hs = mean of top-1/3 individual wave heights
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional

import numpy as np
from scipy.integrate import trapezoid
from scipy.signal import welch


# ─── Method A: Rectangular ────────────────────────────────────────────────────

def hs_rectangular(disp: np.ndarray) -> float:
    """
    Hs_rect = 4 × σ(displacement).

    Based on the relationship Hs ≈ 4√m₀ where m₀ = σ² for a
    zero-mean, narrow-band Gaussian sea surface.
    """
    return 4.0 * float(np.std(disp))


# ─── Method B: Spectral (Welch) ───────────────────────────────────────────────

def hs_spectral(
    disp: np.ndarray,
    fs: float,
    lowcut:  float = 0.05,
    highcut: float = 2.0,
    nperseg: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Welch power spectral density → spectral moments → Hs, Tp, Tm02.

    nperseg is chosen as the largest power-of-2 ≤ N/4 (minimum 16),
    capped at 512, giving the best balance of frequency resolution and
    variance reduction.  Caller may override via the nperseg argument.

    Returns
    -------
    dict with keys:
        Hs_spec, Tp, Tm02, fp, f_arr (band-masked), Pxx_arr (band-masked)
    """
    N = len(disp)

    # Choose nperseg: largest power-of-2 ≤ N/4, bounded [16, 512]
    if nperseg is None:
        p = max(4, int(math.log2(max(N // 4, 1))))
        nperseg = min(512, max(16, 2 ** p))

    f, Pxx = welch(disp, fs=fs, nperseg=nperseg)

    _nan = {
        "Hs_spec": np.nan, "Tp": np.nan, "Tm02": np.nan,
        "f_arr": f, "Pxx_arr": Pxx, "fp": np.nan,
    }

    mask = (f >= lowcut) & (f <= highcut)
    if not np.any(mask):
        return _nan

    f_m   = f[mask]
    Pxx_m = Pxx[mask]

    m0 = float(trapezoid(Pxx_m,        f_m))
    m2 = float(trapezoid(Pxx_m * f_m ** 2, f_m))

    if m0 <= 0:
        return _nan

    Hs_spec = 4.0 * math.sqrt(m0)
    fp_idx  = int(np.argmax(Pxx_m))
    fp      = float(f_m[fp_idx])
    Tp      = 1.0 / fp if fp > 0 else np.nan
    Tm02    = math.sqrt(m0 / m2) if m2 > 0 else np.nan

    return {
        "Hs_spec": Hs_spec,
        "Tp":      Tp,
        "Tm02":    Tm02,
        "fp":      fp,
        "f_arr":   f_m,
        "Pxx_arr": Pxx_m,
    }


# ─── Method C: Zero-crossing ──────────────────────────────────────────────────

def hs_zero_crossing(
    disp: np.ndarray,
    fs: float,
) -> Dict[str, Any]:
    """
    Up-crossing zero-crossing method (WMO standard).

    Individual wave height: H_i = max(segment) − min(segment)
    Individual wave period: T_i = (end_sample − start_sample) / fs
    Hs_zc = mean of the top 1/3 wave heights (≥1 wave minimum).

    Returns
    -------
    dict with keys: Hs_zc, H_max, T_mean, wave_count
    """
    _nan_result = {"Hs_zc": np.nan, "H_max": np.nan, "T_mean": np.nan, "wave_count": 0}

    s = disp - np.mean(disp)  # ensure zero-mean

    # Sign array: positive = above zero, negative = below zero.
    # Interpolate through consecutive exact-zero runs to avoid phantom crossings.
    signs = np.sign(s).astype(float)
    zero_mask = signs == 0
    if zero_mask.any() and not zero_mask.all():
        idx_all   = np.arange(len(signs))
        idx_valid = idx_all[~zero_mask]
        signs[zero_mask] = np.interp(idx_all[zero_mask], idx_valid, signs[idx_valid])
    signs = np.sign(signs)
    signs[signs == 0] = 1  # last-resort fallback for all-zero signals

    diff_signs = np.diff(signs)

    # Up-crossings: sign goes from negative to positive  (diff > 0)
    up_crossings = np.where(diff_signs > 0)[0]  # index of sample BEFORE the crossing

    if len(up_crossings) < 2:
        return _nan_result

    wave_heights: list[float] = []
    wave_periods: list[float] = []

    for k in range(len(up_crossings) - 1):
        i_start = int(up_crossings[k])
        i_end   = int(up_crossings[k + 1])
        seg = s[i_start : i_end + 1]
        if len(seg) < 2:
            continue
        wave_heights.append(float(np.max(seg) - np.min(seg)))
        wave_periods.append((i_end - i_start) / fs)

    if not wave_heights:
        return _nan_result

    H = np.array(wave_heights)
    T = np.array(wave_periods)

    sorted_h = np.sort(H)[::-1]
    n_third  = max(1, len(sorted_h) // 3)

    return {
        "Hs_zc":     float(np.mean(sorted_h[:n_third])),
        "H_max":     float(sorted_h[0]),
        "T_mean":    float(np.mean(T)),
        "wave_count": len(H),
    }


# ─── JONSWAP reference spectrum ───────────────────────────────────────────────

def jonswap_spectrum(
    f: np.ndarray,
    Hs: float,
    Tp: float,
    gamma: float = 3.3,
) -> np.ndarray:
    """
    JONSWAP energy spectrum scaled to match the requested Hs.

    S(f) = S_PM(f) × γ^r
    S_PM(f) = (5/16) Hs² fp⁴ f⁻⁵ exp(−1.25 (fp/f)⁴)   [PM base]
    r       = exp(−0.5 ((f − fp) / (σ fp))²)
    σ       = 0.07  if f ≤ fp,  else 0.09
    Result normalised so that 4√m₀ = Hs exactly.
    """
    if Tp <= 0 or Hs <= 0:
        return np.zeros_like(f)

    fp    = 1.0 / Tp
    sigma = np.where(f <= fp, 0.07, 0.09)
    r     = np.exp(-0.5 * ((f - fp) / (sigma * fp)) ** 2)

    with np.errstate(divide="ignore", invalid="ignore"):
        S_pm = (5.0 / 16.0) * (Hs ** 2) * (fp ** 4) * (f ** -5) * \
               np.exp(-1.25 * (fp / f) ** 4)
        S_pm = np.where(np.isfinite(S_pm), S_pm, 0.0)

    S = S_pm * (gamma ** r)

    # Normalise to exact Hs
    mask = f > 0
    m0   = float(trapezoid(S[mask], f[mask]))
    if m0 > 0:
        S *= ((Hs / 4.0) ** 2) / m0

    return S


# ─── Unified result dict ──────────────────────────────────────────────────────

def compute_all_methods(
    ax: np.ndarray,
    ay: np.ndarray,
    az: np.ndarray,
    disp: np.ndarray,
    fs: float,
    lowcut:  float = 0.05,
    highcut: float = 2.0,
    nperseg: Optional[int] = None,
    epoch_start: Optional[Any] = None,
    epoch_end:   Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Run all three Hs methods on a single epoch and return a unified result dict.
    """
    Hs_rect = hs_rectangular(disp)
    spec    = hs_spectral(disp, fs, lowcut, highcut, nperseg)
    zc      = hs_zero_crossing(disp, fs)

    return {
        "epoch_start": epoch_start,
        "epoch_end":   epoch_end,
        # Method results
        "Hs_rect":  Hs_rect,
        "Hs_spec":  spec["Hs_spec"],
        "Hs_zc":    zc["Hs_zc"],
        # Spectral parameters
        "Tp":       spec["Tp"],
        "Tm02":     spec["Tm02"],
        "fp":       spec.get("fp", np.nan),
        "f_arr":    spec["f_arr"],
        "Pxx_arr":  spec["Pxx_arr"],
        # Zero-crossing parameters
        "H_max":       zc["H_max"],
        "T_mean":      zc["T_mean"],
        "wave_count":  zc["wave_count"],
    }

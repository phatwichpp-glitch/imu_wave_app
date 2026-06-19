"""
core/signal_proc.py
Signal processing pipeline for IMU buoy wave height analysis.

Pipeline per epoch:
  1) Tilt correction   — complementary-filter (pitch / roll)
  2) Bandpass filter   — 4th-order Butterworth (accel domain)
  3) Double integrate  — accel → velocity → displacement, DC-drift removed at each stage
  4) High-pass filter  — removes residual long-period displacement drift
"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, filtfilt, welch, spectrogram


# ─── Tilt correction ──────────────────────────────────────────────────────────

def tilt_correct(
    ax: np.ndarray,
    ay: np.ndarray,
    az: np.ndarray,
) -> np.ndarray:
    """
    Complementary-filter tilt correction.

    Estimates pitch and roll from static accelerometer axes,
    then projects az onto the true vertical.

    Parameters
    ----------
    ax, ay, az : ndarray
        Raw accelerometer axes (m/s² or g-units, consistent units).

    Returns
    -------
    az_corrected : ndarray
        Vertical acceleration estimate (same units as input).
    """
    pitch = np.arctan2(ax, np.sqrt(ay ** 2 + az ** 2))
    roll  = np.arctan2(ay, np.sqrt(ax ** 2 + az ** 2))

    cos_pitch = np.cos(pitch)
    cos_roll  = np.cos(roll)

    # Guard: prevent division by near-zero (tilt > ~89°)
    MIN_COS = 1e-6
    cos_pitch = np.where(np.abs(cos_pitch) < MIN_COS, np.sign(cos_pitch) * MIN_COS, cos_pitch)
    cos_roll  = np.where(np.abs(cos_roll)  < MIN_COS, np.sign(cos_roll)  * MIN_COS, cos_roll)

    return az / cos_pitch / cos_roll


# ─── Filter design ────────────────────────────────────────────────────────────

def _butter_bandpass(
    lowcut: float,
    highcut: float,
    fs: float,
    order: int = 4,
):
    nyq = 0.5 * fs
    low  = np.clip(lowcut  / nyq, 1e-6, 1 - 1e-6)
    high = np.clip(highcut / nyq, 1e-6, 1 - 1e-6)
    if low >= high:
        raise ValueError(f"Invalid bandpass range: low={lowcut} >= high={highcut}")
    return butter(order, [low, high], btype="band")


def _butter_highpass(
    cutoff: float,
    fs: float,
    order: int = 4,
):
    nyq = 0.5 * fs
    normal_cutoff = np.clip(cutoff / nyq, 1e-6, 1 - 1e-6)
    return butter(order, normal_cutoff, btype="high")


def _min_filtfilt_len(order: int) -> int:
    """filtfilt requires at least 3 × padlen = 3 × (3*order) = 9*order samples."""
    return 9 * order + 1


# ─── Public filter functions ──────────────────────────────────────────────────

def bandpass_filter(
    data: np.ndarray,
    lowcut: float,
    highcut: float,
    fs: float,
    order: int = 4,
) -> np.ndarray:
    """4th-order zero-phase Butterworth bandpass filter."""
    if len(data) < _min_filtfilt_len(order):
        return data.copy()
    b, a = _butter_bandpass(lowcut, highcut, fs, order)
    return filtfilt(b, a, data)


def highpass_filter(
    data: np.ndarray,
    cutoff: float,
    fs: float,
    order: int = 4,
) -> np.ndarray:
    """4th-order zero-phase Butterworth high-pass filter."""
    if len(data) < _min_filtfilt_len(order):
        return data.copy()
    b, a = _butter_highpass(cutoff, fs, order)
    return filtfilt(b, a, data)


# ─── Double integration ────────────────────────────────────────────────────────

def double_integrate(
    az_filtered: np.ndarray,
    fs: float,
) -> np.ndarray:
    """
    Convert filtered vertical acceleration to displacement via Euler integration.

    DC drift is removed after each integration stage (constant bias removal).

    Parameters
    ----------
    az_filtered : ndarray   Bandpass-filtered vertical acceleration.
    fs          : float     Sampling rate (Hz).

    Returns
    -------
    displacement : ndarray  Zero-mean displacement (metres, assuming SI input).
    """
    dt = 1.0 / fs

    velocity     = np.cumsum(az_filtered) * dt
    velocity    -= np.mean(velocity)          # remove velocity drift

    displacement  = np.cumsum(velocity) * dt
    displacement -= np.mean(displacement)     # remove displacement offset

    return displacement


# ─── Full epoch pipeline ──────────────────────────────────────────────────────

def process_epoch(
    ax: np.ndarray,
    ay: np.ndarray,
    az: np.ndarray,
    fs: float,
    lowcut:  float = 0.05,
    highcut: float = 2.0,
    filter_order: int = 4,
    apply_tilt_correction: bool = True,
) -> np.ndarray:
    """
    Full signal-processing pipeline for one epoch.

    Steps:
      1. (Optional) Tilt correction
      2. Bandpass filter acceleration  [lowcut – highcut Hz]
      3. Double integrate → displacement
      4. High-pass filter displacement [lowcut Hz]

    Returns
    -------
    displacement : ndarray  Processed wave displacement (m).
    """
    az_work = tilt_correct(ax, ay, az) if apply_tilt_correction else az.copy()
    az_filt = bandpass_filter(az_work, lowcut, highcut, fs, filter_order)
    disp    = double_integrate(az_filt, fs)
    disp    = highpass_filter(disp, lowcut, fs, filter_order)
    return disp


# ─── Spike detection ──────────────────────────────────────────────────────────

def detect_spikes(
    series: np.ndarray,
    threshold: float = 5.0,
) -> np.ndarray:
    """Return boolean mask where |z-score| > threshold."""
    mean = np.nanmean(series)
    std  = np.nanstd(series)
    if std == 0:
        return np.zeros(len(series), dtype=bool)
    z = np.abs((series - mean) / std)
    return z > threshold


# ─── Spectrogram ──────────────────────────────────────────────────────────────

def compute_spectrogram(
    displacement: np.ndarray,
    fs: float,
    nperseg: int = 256,
):
    """
    Short-time Fourier transform spectrogram of displacement.

    Returns
    -------
    t   : ndarray   Time axis (s)
    f   : ndarray   Frequency axis (Hz)
    Sxx : ndarray   Power spectral density (m²/Hz)
    """
    f, t, Sxx = spectrogram(
        displacement,
        fs=fs,
        nperseg=nperseg,
        noverlap=nperseg // 2,
    )
    return t, f, Sxx

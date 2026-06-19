"""
pages/2_processing.py
Signal Processing & Hs Calculation page.

Reads all parameters from st.session_state (set in app.py sidebar).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from core.signal_proc import process_epoch
from core.wave_methods import compute_all_methods

import matplotlib
matplotlib.rcParams["font.family"]        = "DejaVu Sans"
matplotlib.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.family"]               = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"]        = False

st.title("⚙️ Signal Processing & Hs Calculation")

# ─── Prerequisites ────────────────────────────────────────────────────────────
if "df" not in st.session_state:
    st.warning("⚠️ Upload data first on the 📁 page.")
    st.stop()

df: pd.DataFrame = st.session_state["df"]

fs           = st.session_state.get("fs",           5.0)
epoch_sec    = st.session_state.get("epoch_sec",    60)
hp_cutoff    = st.session_state.get("hp_cutoff",    0.05)
lp_cutoff    = st.session_state.get("lp_cutoff",    2.0)
filter_order = st.session_state.get("filter_order", 4)
nperseg      = st.session_state.get("nperseg",      256)
use_tilt     = st.session_state.get("use_tilt_correction", True)

epoch_samples       = int(fs * epoch_sec)
MIN_SPECTRAL_SAMPLES = 64

st.markdown(f"""
**Active parameters (set in the sidebar):**
- Sampling rate: **{fs} Hz** | Epoch: **{epoch_sec} s** ({epoch_samples} samples)
- Bandpass: **{hp_cutoff}–{lp_cutoff} Hz** | Filter order: **{filter_order}**
- Tilt correction: **{"on" if use_tilt else "off"}** | Welch nperseg: **{nperseg}**
""")

# ─── Validate columns ─────────────────────────────────────────────────────────
for col in ["accel_x", "accel_y", "accel_z"]:
    if col not in df.columns:
        st.error(f"Required column '{col}' not found. Re-check column mapping on the upload page.")
        st.stop()

n_total  = len(df)
n_epochs = n_total // epoch_samples

if n_epochs == 0:
    st.error(
        f"Not enough data: {n_total} samples available, but one epoch requires "
        f"{epoch_samples} samples ({epoch_sec} s × {fs} Hz). "
        "Reduce epoch length or check fs."
    )
    st.stop()

st.info(f"🔢 **{n_epochs}** epoch(s) will be processed "
        f"({n_total:,} samples total, {n_total - n_epochs * epoch_samples} samples unused).")

# ─── Process button ───────────────────────────────────────────────────────────
run = st.button("▶️ Start Processing", type="primary", use_container_width=True)

if run or "results" not in st.session_state:
    ax_all = df["accel_x"].values.astype(float)
    ay_all = df["accel_y"].values.astype(float)
    az_all = df["accel_z"].values.astype(float)

    has_ts = "timestamp" in df.columns
    ts_all = df["timestamp"].values if has_ts else None

    results: list[dict] = []
    progress   = st.progress(0, text="Processing epochs…")
    status_box = st.empty()

    for i in range(n_epochs):
        i0, i1 = i * epoch_samples, (i + 1) * epoch_samples

        ax_ep = ax_all[i0:i1].copy()
        ay_ep = ay_all[i0:i1].copy()
        az_ep = az_all[i0:i1].copy()

        # Skip epoch if >10% NaN
        nan_frac = np.mean(np.isnan(ax_ep) | np.isnan(ay_ep) | np.isnan(az_ep))
        if nan_frac > 0.10:
            status_box.warning(f"Epoch {i+1}: skipped — {nan_frac*100:.0f}% NaN.")
            continue

        # Interpolate remaining NaN
        for arr in [ax_ep, ay_ep, az_ep]:
            nan_mask = np.isnan(arr)
            if nan_mask.any():
                idx      = np.arange(len(arr))
                arr[nan_mask] = np.interp(idx[nan_mask], idx[~nan_mask], arr[~nan_mask])

        if epoch_samples < MIN_SPECTRAL_SAMPLES:
            status_box.info(f"Epoch {i+1}: fewer than {MIN_SPECTRAL_SAMPLES} samples — "
                            "spectral results may be inaccurate.")

        try:
            disp = process_epoch(
                ax_ep, ay_ep, az_ep, fs,
                lowcut=hp_cutoff, highcut=lp_cutoff,
                filter_order=filter_order,
                apply_tilt_correction=use_tilt,
            )
        except Exception as exc:
            status_box.error(f"Epoch {i+1}: processing error — {exc}")
            continue

        # Epoch timestamps
        ep_start: object = float(i0) / fs
        ep_end:   object = float(i1) / fs
        if has_ts and ts_all is not None:
            try:
                ep_start = pd.Timestamp(ts_all[i0]).isoformat()
                ep_end   = pd.Timestamp(ts_all[min(i1, len(ts_all) - 1)]).isoformat()
            except Exception:
                pass

        result = compute_all_methods(
            ax_ep, ay_ep, az_ep, disp, fs,
            lowcut=hp_cutoff, highcut=lp_cutoff,
            nperseg=nperseg,
            epoch_start=ep_start,
            epoch_end=ep_end,
        )
        result["disp"] = disp
        results.append(result)

        progress.progress((i + 1) / n_epochs, text=f"Epoch {i+1} / {n_epochs}")

    progress.progress(1.0, text="✅ Processing complete.")
    status_box.empty()

    if not results:
        st.error("No epochs were successfully processed. Check the data and parameters.")
        st.stop()

    st.session_state["results"] = results
    st.success(f"✅ Processed **{len(results)}** epoch(s).")

elif "results" in st.session_state:
    results = st.session_state["results"]
    st.info(f"Using cached results ({len(results)} epoch(s)). Press ▶️ to reprocess.")
else:
    st.stop()

results: list[dict] = st.session_state.get("results", [])
if not results:
    st.stop()

# ─── Results table ────────────────────────────────────────────────────────────
st.markdown("### 📊 Epoch Results")


def _safe_round(v, d: int = 4):
    try:
        return round(float(v), d) if np.isfinite(float(v)) else float("nan")
    except Exception:
        return float("nan")


rows = []
for i, r in enumerate(results):
    rows.append({
        "Epoch":       i + 1,
        "Hs_rect (m)": _safe_round(r.get("Hs_rect")),
        "Hs_spec (m)": _safe_round(r.get("Hs_spec")),
        "Hs_zc (m)":   _safe_round(r.get("Hs_zc")),
        "Tp (s)":      _safe_round(r.get("Tp"),      2),
        "Tm02 (s)":    _safe_round(r.get("Tm02"),    2),
        "H_max (m)":   _safe_round(r.get("H_max")),
        "T_mean (s)":  _safe_round(r.get("T_mean"),  2),
        "Waves":       r.get("wave_count", 0),
    })

st.dataframe(pd.DataFrame(rows), use_container_width=True)

# ─── Displacement preview (epoch 1) ───────────────────────────────────────────
st.markdown("### 🌊 Displacement Preview — Epoch 1")

if results and "disp" in results[0]:
    disp0  = results[0]["disp"]
    t_axis = np.arange(len(disp0)) / fs
    hs_r   = results[0].get("Hs_rect", np.nan)

    fig, ax = plt.subplots(figsize=(12, 3), facecolor="white")
    ax.set_facecolor("white")
    ax.plot(t_axis, disp0, color="steelblue", linewidth=0.8, rasterized=True)
    ax.axhline(0, color="gray", linewidth=0.5, linestyle="--")
    if np.isfinite(hs_r):
        ax.axhline( hs_r / 2, color="red", linewidth=1, linestyle=":",
                    label=f"+Hs/2 = {hs_r/2:.3f} m")
        ax.axhline(-hs_r / 2, color="red", linewidth=1, linestyle=":")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Displacement (m)")
    ax.set_title("Processed Wave Displacement — Epoch 1")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

# ─── Summary statistics ───────────────────────────────────────────────────────
st.markdown("### 📐 Summary Statistics")


def _vals(key: str) -> np.ndarray:
    return np.array([r[key] for r in results
                     if r.get(key) is not None and np.isfinite(r.get(key, np.nan))])


c1, c2, c3 = st.columns(3)
for ui_col, key, label in [
    (c1, "Hs_rect", "Hs_rect"),
    (c2, "Hs_spec", "Hs_spec"),
    (c3, "Hs_zc",   "Hs_zc"),
]:
    v = _vals(key)
    if len(v):
        ui_col.metric(f"Mean {label}", f"{np.mean(v):.3f} m")
        ui_col.caption(f"Max {np.max(v):.3f} m | Min {np.min(v):.3f} m | σ {np.std(v):.3f} m")
    else:
        ui_col.metric(f"Mean {label}", "N/A")

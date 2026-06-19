"""
pages/3_spectrum.py
Spectral Analysis page.

Shows:
  - Energy spectrum S(f) with JONSWAP overlay option
  - Spectrogram (time-frequency)
  - Multi-epoch spectrum comparison
"""

from __future__ import annotations

import numpy as np
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

from core.signal_proc import compute_spectrogram
from core.wave_methods import jonswap_spectrum

import matplotlib
matplotlib.rcParams["font.family"]        = "DejaVu Sans"
matplotlib.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.family"]               = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"]        = False

st.title("📊 Spectral Analysis")

# ─── Prerequisites ────────────────────────────────────────────────────────────
if "results" not in st.session_state:
    st.warning("⚠️ Process data first on the ⚙️ page.")
    st.stop()

results  = st.session_state["results"]
fs       = st.session_state.get("fs",           5.0)
hp_cut   = st.session_state.get("hp_cutoff",    0.05)
lp_cut   = st.session_state.get("lp_cutoff",    2.0)
gamma    = st.session_state.get("jonswap_gamma", 3.3)
n_results = len(results)


def _fmt(v, dec: int = 3, unit: str = "") -> str:
    if v is None or not np.isfinite(float(v)):
        return "N/A"
    return f"{v:.{dec}f} {unit}".strip()


# ─── Epoch selector ───────────────────────────────────────────────────────────
st.markdown("### 🔢 Select Epoch")
epoch_idx = st.slider("Epoch", 1, n_results, 1, step=1) - 1

r       = results[epoch_idx]
f_arr   = r.get("f_arr")
Pxx_arr = r.get("Pxx_arr")
Hs_spec = r.get("Hs_spec", np.nan)
Tp      = r.get("Tp",      np.nan)
Tm02    = r.get("Tm02",    np.nan)
fp      = r.get("fp",      np.nan)
disp    = r.get("disp")

# ─── JONSWAP toggle ───────────────────────────────────────────────────────────
show_jonswap = st.toggle(
    f"Show JONSWAP reference spectrum (γ = {gamma})", value=False,
    help="JONSWAP overlay is normalized to match Hs_spec of the selected epoch.",
)

# ─── Energy spectrum ──────────────────────────────────────────────────────────
st.markdown("### 🌊 Energy Spectrum S(f)")

if f_arr is not None and Pxx_arr is not None and len(f_arr) > 0:
    chart_col, stat_col = st.columns([2, 1])

    with chart_col:
        fig, ax = plt.subplots(figsize=(9, 4.5), facecolor="white")
        ax.set_facecolor("white")

        ax.fill_between(f_arr, Pxx_arr, alpha=0.30, color="steelblue")
        ax.plot(f_arr, Pxx_arr, color="steelblue", linewidth=1.5, label="Welch PSD")

        if show_jonswap and np.isfinite(Hs_spec) and np.isfinite(Tp) and Tp > 0:
            S_j = jonswap_spectrum(f_arr, Hs_spec, Tp, gamma=gamma)
            ax.plot(f_arr, S_j, color="darkorange", linewidth=1.5,
                    linestyle="--", label=f"JONSWAP (γ={gamma})")

        if np.isfinite(fp):
            ax.axvline(fp, color="red", linestyle="--", linewidth=1.2,
                       label=f"fp = {fp:.4f} Hz")

        ax.set_xlabel("Frequency (Hz)", fontsize=11)
        ax.set_ylabel("Spectral density (m²/Hz)", fontsize=11)
        ax.set_title(f"Energy Spectrum — Epoch {epoch_idx + 1}", fontsize=12)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
        ax.set_xlim(left=0)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with stat_col:
        st.markdown("#### Wave Parameters")
        st.metric("Hs_spec",          _fmt(Hs_spec, 3, "m"))
        st.metric("Tp  (peak period)",_fmt(Tp,      2, "s"))
        st.metric("Tm02 (mean period)",_fmt(Tm02,   2, "s"))
        st.metric("fp  (peak freq.)", _fmt(fp,      4, "Hz"))
        st.markdown("---")
        st.metric("Hs_rect",  _fmt(r.get("Hs_rect"),  3, "m"))
        st.metric("Hs_zc",    _fmt(r.get("Hs_zc"),    3, "m"))
        st.metric("H_max",    _fmt(r.get("H_max"),     3, "m"))
        st.metric("Wave count", str(r.get("wave_count", 0)))
else:
    st.warning(f"No spectral data available for Epoch {epoch_idx + 1}.")

# ─── Spectrogram ─────────────────────────────────────────────────────────────
st.markdown("### 🗺️ Spectrogram (Time–Frequency)")

if disp is not None and len(disp) >= 64:
    try:
        nperseg_sg = max(8, min(256, len(disp) // 4))
        t_sg, f_sg, Sxx = compute_spectrogram(disp, fs, nperseg=nperseg_sg)

        band    = (f_sg >= hp_cut) & (f_sg <= lp_cut)
        f_band  = f_sg[band]
        Sxx_band = Sxx[band, :]

        if Sxx_band.size > 0 and np.any(Sxx_band > 0):
            fig2, ax2 = plt.subplots(figsize=(12, 4), facecolor="white")
            ax2.set_facecolor("white")
            Sxx_plot = np.maximum(Sxx_band, 1e-12)
            pcm = ax2.pcolormesh(
                t_sg, f_band, Sxx_plot,
                norm=LogNorm(vmin=Sxx_plot.min(), vmax=Sxx_plot.max()),
                cmap="viridis", shading="gouraud",
            )
            cbar = fig2.colorbar(pcm, ax=ax2, label="Power (m²/Hz)")
            cbar.ax.tick_params(labelsize=8)
            ax2.set_xlabel("Time (s)",      fontsize=11)
            ax2.set_ylabel("Frequency (Hz)", fontsize=11)
            ax2.set_title(f"Spectrogram — Epoch {epoch_idx + 1}", fontsize=12)
            fig2.tight_layout()
            st.pyplot(fig2)
            plt.close(fig2)
        else:
            st.info("Signal energy in the wave frequency band is too low for a spectrogram.")
    except Exception as e:
        st.warning(f"Could not generate spectrogram: {e}")
else:
    st.info("At least 64 displacement samples are required for a spectrogram.")

# ─── Multi-epoch spectrum comparison ─────────────────────────────────────────
st.markdown("### 📈 Compare Spectra Across Epochs")

selected = st.multiselect(
    "Select epochs to overlay (max 10)",
    options=list(range(1, n_results + 1)),
    default=[1] if n_results >= 1 else [],
    max_selections=10,
    format_func=lambda x: f"Epoch {x}",
)

if selected:
    fig3, ax3 = plt.subplots(figsize=(11, 4.5), facecolor="white")
    ax3.set_facecolor("white")
    cmap = matplotlib.colormaps.get_cmap("tab10")

    for ci, ep_num in enumerate(selected):
        idx = ep_num - 1
        if 0 <= idx < n_results:
            rv  = results[idx]
            fa  = rv.get("f_arr")
            pa  = rv.get("Pxx_arr")
            if fa is not None and pa is not None and len(fa) > 0:
                ax3.plot(fa, pa, color=cmap(ci / max(len(selected), 1)),
                         linewidth=1.2, alpha=0.85, label=f"Epoch {ep_num}")

    ax3.set_xlabel("Frequency (Hz)",          fontsize=10)
    ax3.set_ylabel("Spectral density (m²/Hz)", fontsize=10)
    ax3.set_title("Multi-Epoch Spectrum Comparison",   fontsize=11)
    ax3.legend(fontsize=8, loc="upper right")
    ax3.grid(True, alpha=0.3)
    ax3.set_xlim(left=0)
    fig3.tight_layout()
    st.pyplot(fig3)
    plt.close(fig3)

"""
app.py — Entry point for the IMU Buoy Wave Height Analysis application.
Streamlit multi-page app using st.navigation.

All global analysis parameters are controlled from the sidebar and stored in
st.session_state so every page can read them without importing app.py.
"""

from __future__ import annotations

import glob
import os

import streamlit as st

st.set_page_config(
    page_title="IMU Buoy — Wave Height Analysis",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ─── Thai font (process-global, cached once) ──────────────────────────────────

@st.cache_resource
def _setup_thai_font() -> str:
    """
    Locate a Thai-capable TTF installed via packages.txt and register it
    globally with matplotlib.  Returns the resolved font-family name.
    """
    import matplotlib
    import matplotlib.font_manager as fm
    import matplotlib.pyplot as plt

    candidates = [
        "/usr/share/fonts/truetype/noto/NotoSansThai-Regular.ttf",
        "/usr/share/fonts/truetype/tlwg/Garuda.ttf",
        "/usr/share/fonts/truetype/tlwg/Loma.ttf",
        "/usr/share/fonts/truetype/tlwg/Sarabun.ttf",
        "/usr/share/fonts/truetype/thai-tlwg/Garuda.ttf",
    ]
    found = next((p for p in candidates if os.path.exists(p)), None)
    if not found:
        for pat in ["/usr/share/fonts/**/NotoSansThai*.ttf",
                    "/usr/share/fonts/**/Garuda*.ttf",
                    "/usr/share/fonts/**/*Thai*.ttf"]:
            hits = glob.glob(pat, recursive=True)
            if hits:
                found = hits[0]
                break

    if found:
        fm.fontManager.addfont(found)
        prop = fm.FontProperties(fname=found)
        name = prop.get_name()
        plt.rcParams["font.family"]        = name
        matplotlib.rcParams["font.family"] = name
        plt.rcParams["axes.unicode_minus"] = False
        return name
    return ""


_thai_font = _setup_thai_font()
st.session_state["_thai_font_family"] = _thai_font
if not _thai_font:
    st.sidebar.warning(
        "No Thai font found — charts may show boxes instead of Thai characters.\n\n"
        "Ensure `packages.txt` contains `fonts-thai-tlwg` and `fonts-noto-core`, "
        "then reboot the app in Streamlit Cloud."
    )


# ─── Sidebar — Global Settings ────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## 🌊 Wave Analysis Settings")
    st.markdown("---")

    st.markdown("### 📡 Acquisition")
    fs = st.number_input(
        "Sampling rate — fs (Hz)",
        min_value=1.0, max_value=100.0, value=5.0, step=0.5,
        help="Data acquisition frequency of the IMU sensor.",
    )
    epoch_sec = st.number_input(
        "Epoch length (seconds)",
        min_value=10, max_value=3600, value=60, step=10,
        help="Duration of each analysis window.",
    )

    st.markdown("### 🔧 Filter Parameters")
    hp_cutoff = st.number_input(
        "High-pass cutoff (Hz)",
        min_value=0.01, max_value=0.5, value=0.05, step=0.01, format="%.3f",
        help="Lower bound of the wave frequency band; also used for displacement drift removal.",
    )
    lp_cutoff = st.number_input(
        "Low-pass cutoff (Hz)",
        min_value=0.5, max_value=5.0, value=2.0, step=0.1,
        help="Upper bound of the wave frequency band.",
    )
    filter_order = st.select_slider(
        "Butterworth filter order",
        options=[2, 4, 6, 8], value=4,
        help="Higher order = sharper roll-off, but more ringing on short epochs.",
    )

    nyquist = fs / 2.0
    if lp_cutoff >= nyquist:
        st.warning(f"Low-pass cutoff ({lp_cutoff} Hz) >= Nyquist ({nyquist:.1f} Hz).")
    if hp_cutoff >= lp_cutoff:
        st.warning("High-pass cutoff >= low-pass cutoff — band is invalid.")

    st.markdown("### 📊 Spectral Analysis")
    nperseg_val = st.select_slider(
        "Welch nperseg (samples)",
        options=[32, 64, 128, 256, 512], value=256,
        help="Samples per FFT segment. Larger = finer frequency resolution.",
    )
    jonswap_gamma = st.number_input(
        "JONSWAP gamma (peak enhancement)",
        min_value=1.0, max_value=7.0, value=3.3, step=0.1, format="%.1f",
        help="Peak enhancement factor for JONSWAP overlay. Typical swell: 1-2; wind sea: 3.3.",
    )

    st.markdown("### ⚙️ Processing Options")
    use_tilt_correction = st.toggle(
        "Tilt correction",
        value=True,
        help="Apply complementary-filter tilt correction before integration.",
    )
    spike_threshold = st.number_input(
        "Spike z-score threshold",
        min_value=2.0, max_value=20.0, value=5.0, step=0.5, format="%.1f",
        help="Samples with |z-score| above this value are flagged as spikes in QC.",
    )

    st.markdown("---")
    st.caption("IMU Buoy (9-axis)  |  Significant Wave Height (Hs)")

# ─── Persist all settings to session_state ────────────────────────────────────
st.session_state.update({
    "fs":                  float(fs),
    "epoch_sec":           int(epoch_sec),
    "hp_cutoff":           float(hp_cutoff),
    "lp_cutoff":           float(lp_cutoff),
    "filter_order":        int(filter_order),
    "nperseg":             int(nperseg_val),
    "jonswap_gamma":       float(jonswap_gamma),
    "use_tilt_correction": bool(use_tilt_correction),
    "spike_threshold":     float(spike_threshold),
})

# ─── Navigation ───────────────────────────────────────────────────────────────
pages = [
    st.Page("pages/1_upload.py",     title="Data Upload",       icon="📁"),
    st.Page("pages/2_processing.py", title="Signal Processing", icon="⚙️"),
    st.Page("pages/3_spectrum.py",   title="Spectral Analysis", icon="📊"),
    st.Page("pages/4_comparison.py", title="Method Comparison", icon="📈"),
    st.Page("pages/5_report.py",     title="Export Report",     icon="📤"),
]
pg = st.navigation(pages)
pg.run()

"""
pages/5_report.py
Export Report page — PDF and Excel download.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from core.export import build_excel, build_pdf, THAI_FONT_PATH

st.title("📤 Export Report")

# ─── Prerequisites ────────────────────────────────────────────────────────────
if "results" not in st.session_state:
    st.warning("⚠️ Process data first on the ⚙️ page.")
    st.stop()

results   = st.session_state["results"]
n_results = len(results)
n_samples = st.session_state.get("n_samples_raw", 0)
t_start   = st.session_state.get("t_start", "")
t_end     = st.session_state.get("t_end",   "")
fs        = st.session_state.get("fs",           5.0)
hp_cutoff = st.session_state.get("hp_cutoff",    0.05)
lp_cutoff = st.session_state.get("lp_cutoff",    2.0)
f_order   = st.session_state.get("filter_order", 4)

date_range = f"{t_start} → {t_end}" if t_start and t_end else "Not specified"

st.markdown(f"""
| Item | Value |
|---|---|
| Time range | {date_range} |
| Total samples | {n_samples:,} |
| Epoch count | {n_results} |
| fs | {fs} Hz |
| Bandpass | {hp_cutoff}–{lp_cutoff} Hz |
| Filter order | {f_order} |
""")

# ─── Epoch selector ───────────────────────────────────────────────────────────
epoch_for_spectrum = st.number_input(
    "Epoch for the spectrum page / sheet in the report",
    min_value=1, max_value=n_results, value=1, step=1,
) - 1   # 0-based

st.markdown("---")

# ─── Excel ────────────────────────────────────────────────────────────────────
st.markdown("### 📊 Excel Export")
st.markdown(
    "Three sheets: **Summary** (statistics), **Time Series** (all epochs), "
    "**Spectrum** (f and Pxx for the selected epoch)."
)

if st.button("📥 Generate Excel", type="primary"):
    with st.spinner("Building Excel workbook…"):
        try:
            xlsx_bytes = build_excel(results, selected_epoch_idx=epoch_for_spectrum)
            st.download_button(
                label="⬇️ Download Excel (.xlsx)",
                data=xlsx_bytes,
                file_name="wave_height_report.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
            )
            st.success("✅ Excel ready.")
        except Exception as e:
            st.error(f"Excel generation failed: {e}")

st.markdown("---")

# ─── PDF ──────────────────────────────────────────────────────────────────────
st.markdown("### 📄 PDF Export")
st.markdown(
    "Six pages: **Cover + summary**, **Formulas**, **Hs time series**, "
    "**Energy spectrum**, **Scatter comparison**, **Full epoch table**."
)

import os
if not (THAI_FONT_PATH and os.path.exists(THAI_FONT_PATH)):
    st.warning(
        "Thai font not found on this system. The PDF will fall back to Helvetica "
        "(ASCII characters only). Add `fonts-thai-tlwg` and `fonts-noto-core` "
        "to `packages.txt` and reboot the app."
    )

if st.button("📥 Generate PDF", type="primary"):
    with st.spinner("Building PDF report (this may take 10–30 seconds)…"):
        try:
            pdf_bytes = build_pdf(
                results=results,
                epoch_idx=epoch_for_spectrum,
                date_range=date_range,
                n_samples=n_samples,
                fs=fs,
                lowcut=hp_cutoff,
                highcut=lp_cutoff,
                filter_order=f_order,
            )
            st.download_button(
                label="⬇️ Download PDF Report",
                data=pdf_bytes,
                file_name="wave_height_report.pdf",
                mime="application/pdf",
                use_container_width=True,
            )
            st.success("✅ PDF ready.")
        except Exception as e:
            st.error(f"PDF generation failed: {e}")

st.markdown("---")

# ─── Inline data preview ──────────────────────────────────────────────────────
st.markdown("### 👀 Selected Epoch Data Preview")

r = results[epoch_for_spectrum]


def _fv(v, dec: int = 3) -> str:
    try:
        return f"{float(v):.{dec}f}" if np.isfinite(float(v)) else "N/A"
    except Exception:
        return "N/A"


preview = pd.DataFrame({
    "Parameter": [
        "Hs_rect (m)", "Hs_spec (m)", "Hs_zc (m)",
        "Tp (s)", "Tm02 (s)", "fp (Hz)", "H_max (m)",
        "T_mean (s)", "Wave count",
    ],
    "Value": [
        _fv(r.get("Hs_rect")),
        _fv(r.get("Hs_spec")),
        _fv(r.get("Hs_zc")),
        _fv(r.get("Tp"),   2),
        _fv(r.get("Tm02"), 2),
        _fv(r.get("fp"),   4),
        _fv(r.get("H_max")),
        _fv(r.get("T_mean"), 2),
        str(r.get("wave_count", 0)),
    ],
})
st.table(preview)

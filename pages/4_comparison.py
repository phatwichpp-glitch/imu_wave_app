"""
pages/4_comparison.py
Method Comparison Dashboard page.

Charts:
  1. Hs time series (all 3 methods)
  2. Scatter plots (Hs_rect vs Hs_spec, Hs_rect vs Hs_zc)
  3. Per-method statistics table
  4. Bias histogram (Hs_rect − Hs_spec)
  5. Wave period time series (Tp, Tm02)
  6. H_max and Hs_zc time series
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import pearsonr

import matplotlib
matplotlib.rcParams["font.family"]        = "DejaVu Sans"
matplotlib.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.family"]               = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"]        = False

st.title("📈 Hs Method Comparison")

# ─── Prerequisites ────────────────────────────────────────────────────────────
if "results" not in st.session_state:
    st.warning("⚠️ Process data first on the ⚙️ page.")
    st.stop()

results   = st.session_state["results"]
n         = len(results)
epochs    = np.arange(1, n + 1)

Hs_rect = np.array([r.get("Hs_rect", np.nan) for r in results])
Hs_spec = np.array([r.get("Hs_spec", np.nan) for r in results])
Hs_zc   = np.array([r.get("Hs_zc",   np.nan) for r in results])
Tp      = np.array([r.get("Tp",       np.nan) for r in results])
Tm02    = np.array([r.get("Tm02",     np.nan) for r in results])
H_max   = np.array([r.get("H_max",    np.nan) for r in results])


def _rmse(a: np.ndarray, b: np.ndarray) -> float:
    m = np.isfinite(a) & np.isfinite(b)
    return float(np.sqrt(np.mean((a[m] - b[m]) ** 2))) if m.sum() > 1 else np.nan


def _r2(a: np.ndarray, b: np.ndarray) -> float:
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 2:
        return np.nan
    r, _ = pearsonr(a[m], b[m])
    return float(r ** 2)


# ─── 1. Hs time series ────────────────────────────────────────────────────────
st.markdown("### 🌊 Hs Time Series — All Methods")

fig1, ax1 = plt.subplots(figsize=(12, 4), facecolor="white")
ax1.set_facecolor("white")
ax1.plot(epochs, Hs_rect, "b-o", markersize=3, linewidth=1,
         label="Hs_rect (rectangular)")
ax1.plot(epochs, Hs_spec, "r-s", markersize=3, linewidth=1,
         label="Hs_spec (spectral)")
ax1.plot(epochs, Hs_zc,   "g-^", markersize=3, linewidth=1,
         label="Hs_zc (zero-crossing)")
ax1.set_xlabel("Epoch", fontsize=10)
ax1.set_ylabel("Hs (m)", fontsize=10)
ax1.set_title("Significant Wave Height — All Methods", fontsize=11)
ax1.legend(fontsize=9)
ax1.grid(True, alpha=0.3)
fig1.tight_layout()
st.pyplot(fig1)
plt.close(fig1)

# ─── 2. Scatter plots ─────────────────────────────────────────────────────────
st.markdown("### 📐 Scatter Plots")

fig2, axes = plt.subplots(1, 2, figsize=(12, 5), facecolor="white")
pairs = [
    (Hs_rect, Hs_spec, "Hs_rect (m)", "Hs_spec (m)", "red",   "Hs_rect vs Hs_spec"),
    (Hs_rect, Hs_zc,   "Hs_rect (m)", "Hs_zc (m)",   "green", "Hs_rect vs Hs_zc"),
]
for ax, (x, y, xl, yl, color, title) in zip(axes, pairs):
    ax.set_facecolor("white")
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() > 1:
        xm, ym = x[m], y[m]
        ax.scatter(xm, ym, c=color, alpha=0.6, s=30,
                   edgecolors="white", linewidths=0.3)
        lo = min(xm.min(), ym.min()) * 0.95
        hi = max(xm.max(), ym.max()) * 1.05
        ax.plot([lo, hi], [lo, hi], "k--", lw=1, label="1:1")
        r2   = _r2(x, y)
        rmse = _rmse(x, y)
        ax.set_title(f"{title}\nR²={r2:.3f}  RMSE={rmse:.4f} m", fontsize=10)
        ax.legend(fontsize=8)
    else:
        ax.set_title(f"{title}\nInsufficient data", fontsize=10)
    ax.set_xlabel(xl, fontsize=9)
    ax.set_ylabel(yl, fontsize=9)
    ax.grid(True, alpha=0.3)
fig2.tight_layout()
st.pyplot(fig2)
plt.close(fig2)

# ─── 3. Statistics table ──────────────────────────────────────────────────────
st.markdown("### 📋 Per-Method Statistics")

rmse_rs = _rmse(Hs_rect, Hs_spec)
rmse_zs = _rmse(Hs_zc,   Hs_spec)
r2_rs   = _r2(Hs_rect, Hs_spec)
r2_zs   = _r2(Hs_zc,   Hs_spec)

stat_rows = []
for label, arr, rmse_vs, r2_vs in [
    ("Hs_rect", Hs_rect, rmse_rs, r2_rs),
    ("Hs_spec", Hs_spec, 0.0,     1.0),
    ("Hs_zc",   Hs_zc,   rmse_zs, r2_zs),
]:
    v = arr[np.isfinite(arr)]
    if len(v):
        stat_rows.append({
            "Method":              label,
            "Mean (m)":            f"{np.mean(v):.4f}",
            "Max (m)":             f"{np.max(v):.4f}",
            "Min (m)":             f"{np.min(v):.4f}",
            "S.D. (m)":            f"{np.std(v):.4f}",
            "RMSE vs Hs_spec (m)": f"{rmse_vs:.4f}" if np.isfinite(rmse_vs) else "—",
            "R² vs Hs_spec":       f"{r2_vs:.4f}"   if np.isfinite(r2_vs)   else "—",
        })
    else:
        stat_rows.append({"Method": label,
                           **{k: "—" for k in ["Mean (m)", "Max (m)", "Min (m)",
                                                "S.D. (m)", "RMSE vs Hs_spec (m)",
                                                "R² vs Hs_spec"]}})
st.dataframe(pd.DataFrame(stat_rows), use_container_width=True)

# ─── 4. Bias histogram ────────────────────────────────────────────────────────
st.markdown("### 📊 Bias Histogram (Hs_rect − Hs_spec)")

m_bias = np.isfinite(Hs_rect) & np.isfinite(Hs_spec)
if m_bias.sum() > 1:
    bias = Hs_rect[m_bias] - Hs_spec[m_bias]
    fig3, ax3 = plt.subplots(figsize=(8, 3.5), facecolor="white")
    ax3.set_facecolor("white")
    ax3.hist(bias, bins=min(20, max(5, n // 3)), color="steelblue",
             edgecolor="white", alpha=0.8)
    ax3.axvline(float(np.mean(bias)), color="red", linestyle="--", linewidth=1.2,
                label=f"Mean bias = {np.mean(bias):.4f} m")
    ax3.axvline(0, color="black", linewidth=0.8)
    ax3.set_xlabel("Hs_rect − Hs_spec (m)", fontsize=10)
    ax3.set_ylabel("Frequency",              fontsize=10)
    ax3.set_title("Bias Distribution (Hs_rect − Hs_spec)", fontsize=11)
    ax3.legend(fontsize=9)
    ax3.grid(True, alpha=0.3)
    fig3.tight_layout()
    st.pyplot(fig3)
    plt.close(fig3)
else:
    st.info("Insufficient overlapping data for a bias histogram.")

# ─── 5. Wave period time series ───────────────────────────────────────────────
st.markdown("### ⏱️ Wave Period Time Series")

m_tp  = np.isfinite(Tp)
m_tm  = np.isfinite(Tm02)
if m_tp.any() or m_tm.any():
    fig4, ax4 = plt.subplots(figsize=(12, 3.5), facecolor="white")
    ax4.set_facecolor("white")
    if m_tp.any():
        ax4.plot(epochs[m_tp], Tp[m_tp],   "b-o", markersize=3, lw=1, label="Tp (peak period)")
    if m_tm.any():
        ax4.plot(epochs[m_tm], Tm02[m_tm], "r-s", markersize=3, lw=1, label="Tm02 (mean period)")
    ax4.set_xlabel("Epoch",      fontsize=10)
    ax4.set_ylabel("Period (s)", fontsize=10)
    ax4.set_title("Wave Period Time Series", fontsize=11)
    ax4.legend(fontsize=9)
    ax4.grid(True, alpha=0.3)
    fig4.tight_layout()
    st.pyplot(fig4)
    plt.close(fig4)
else:
    st.info("No wave period data available.")

# ─── 6. H_max and Hs_zc ─────────────────────────────────────────────────────
st.markdown("### 🔺 H_max and Hs_zc Time Series")

m_hm  = np.isfinite(H_max)
m_hz  = np.isfinite(Hs_zc)
if m_hm.any() or m_hz.any():
    fig5, ax5 = plt.subplots(figsize=(12, 3.5), facecolor="white")
    ax5.set_facecolor("white")
    if m_hz.any():
        ax5.fill_between(epochs[m_hz], Hs_zc[m_hz], alpha=0.2, color="green")
        ax5.plot(epochs[m_hz], Hs_zc[m_hz],  "g-s", markersize=3, lw=1, label="Hs_zc")
    if m_hm.any():
        ax5.plot(epochs[m_hm], H_max[m_hm], "r-o", markersize=3, lw=1, label="H_max")
    ax5.set_xlabel("Epoch",           fontsize=10)
    ax5.set_ylabel("Wave height (m)", fontsize=10)
    ax5.set_title("H_max and Hs_zc Time Series", fontsize=11)
    ax5.legend(fontsize=9)
    ax5.grid(True, alpha=0.3)
    fig5.tight_layout()
    st.pyplot(fig5)
    plt.close(fig5)
else:
    st.info("No H_max / Hs_zc data available.")

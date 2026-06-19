"""
pages/1_upload.py
Data Upload & Preview page.

Supports:
  - Multiple CSV files (comma or semicolon delimited)
  - ISO 8601 or Unix-epoch timestamps
  - Auto-mapping of column names with manual override
  - Resampling to the configured fs
  - Data quality report (missing values, spike detection, gap detection)
  - Raw signal preview chart
"""

from __future__ import annotations

import io
import sys
import os

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── Thai font re-apply (process-global but be defensive) ──────────────────────
import matplotlib
matplotlib.rcParams["font.family"]        = "DejaVu Sans"
matplotlib.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.family"]               = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"]        = False

st.title("📁 Data Upload & Preview")

# ─── Column name definitions ──────────────────────────────────────────────────
REQUIRED_COLS = ["timestamp", "accel_x", "accel_y", "accel_z",
                  "gyro_x",   "gyro_y",  "gyro_z"]
OPTIONAL_COLS = ["mag_x", "mag_y", "mag_z",
                  "latitude", "longitude", "pressure", "temperature"]
ALL_EXPECTED  = REQUIRED_COLS + OPTIONAL_COLS

ALIASES: dict[str, list[str]] = {
    "timestamp":   ["timestamp", "time", "datetime", "t", "date", "ts"],
    "accel_x":     ["accel_x", "ax", "acc_x", "acceleration_x", "a_x", "accx"],
    "accel_y":     ["accel_y", "ay", "acc_y", "acceleration_y", "a_y", "accy"],
    "accel_z":     ["accel_z", "az", "acc_z", "acceleration_z", "a_z", "accz"],
    "gyro_x":      ["gyro_x", "gx", "gyroscope_x", "angular_x", "wx"],
    "gyro_y":      ["gyro_y", "gy", "gyroscope_y", "angular_y", "wy"],
    "gyro_z":      ["gyro_z", "gz", "gyroscope_z", "angular_z", "wz"],
    "mag_x":       ["mag_x", "mx", "magnetometer_x"],
    "mag_y":       ["mag_y", "my", "magnetometer_y"],
    "mag_z":       ["mag_z", "mz", "magnetometer_z"],
    "latitude":    ["latitude", "lat"],
    "longitude":   ["longitude", "lon", "lng", "long"],
    "pressure":    ["pressure", "press", "baro", "baro_press"],
    "temperature": ["temperature", "temp", "t_celsius", "temp_c"],
}

LABEL_MAP: dict[str, str] = {
    "accel_z":    "Vertical accel az (m/s²)",
    "accel_x":    "Accel ax (m/s²)",
    "accel_y":    "Accel ay (m/s²)",
    "gyro_z":     "Gyro gz (°/s)",
    "gyro_x":     "Gyro gx (°/s)",
    "gyro_y":     "Gyro gy (°/s)",
    "pressure":   "Pressure (hPa)",
    "temperature":"Temperature (°C)",
}
CHART_COLORS = ["steelblue", "coral", "seagreen", "mediumpurple", "gold"]


# ─── Helper functions ─────────────────────────────────────────────────────────

def _detect_delimiter(sample: str) -> str:
    return ";" if sample.count(";") > sample.count(",") else ","


def _parse_timestamp(series: pd.Series) -> pd.Series:
    """Try ISO 8601, then Unix-epoch (seconds), then pandas inference."""
    for method in (
        lambda s: pd.to_datetime(s, utc=True),
        lambda s: pd.to_datetime(s.astype(float), unit="s", utc=True),
        lambda s: pd.to_datetime(s, infer_datetime_format=True, utc=True),
    ):
        try:
            return method(series)
        except Exception:
            continue
    raise ValueError("Cannot parse timestamp column. "
                     "Supported formats: ISO 8601, Unix epoch (seconds).")


def _auto_map(df_cols: list[str]) -> dict[str, str | None]:
    lower = {c.lower().strip(): c for c in df_cols}
    mapping: dict[str, str | None] = {}
    for expected, aliases in ALIASES.items():
        found = next((lower[a] for a in aliases if a in lower), None)
        mapping[expected] = found
    return mapping


def _fill_nan_interp(arr: np.ndarray) -> np.ndarray:
    """Linear interpolation for interior NaN; forward/back-fill at edges."""
    nan_idx = np.isnan(arr)
    if not nan_idx.any() or nan_idx.all():
        return arr.copy()
    idx     = np.arange(len(arr))
    arr_out = arr.copy()
    arr_out[nan_idx] = np.interp(idx[nan_idx], idx[~nan_idx], arr[~nan_idx])
    return arr_out


@st.cache_data(show_spinner=False)
def _load_files(files_bytes: list[tuple[str, bytes]]) -> pd.DataFrame:
    dfs = []
    for name, content in files_bytes:
        try:
            sample = content[:4096].decode("utf-8", errors="replace")
            delim  = _detect_delimiter(sample)
            df     = pd.read_csv(io.BytesIO(content), delimiter=delim,
                                  encoding="utf-8", on_bad_lines="skip")
            dfs.append(df)
        except Exception as e:
            st.error(f"Could not read '{name}': {e}")
    return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()


# ─── File uploader ────────────────────────────────────────────────────────────
uploaded = st.file_uploader(
    "Upload one or more IMU Buoy CSV files",
    type=["csv"],
    accept_multiple_files=True,
    help="Comma or semicolon delimited. Timestamps: ISO 8601 or Unix epoch (seconds).",
)

if not uploaded:
    st.info("📂 Upload at least one CSV file to begin.")
    st.stop()

with st.spinner("Loading and merging files…"):
    files_bytes = [(f.name, f.read()) for f in uploaded]
    raw_df = _load_files(files_bytes)

if raw_df.empty:
    st.error("No data found in the uploaded files.")
    st.stop()

st.success(f"✅ Loaded {len(raw_df):,} rows × {len(raw_df.columns)} columns "
           f"from {len(uploaded)} file(s).")

# ─── Column mapping UI ────────────────────────────────────────────────────────
st.markdown("### 🗂️ Column Mapping")
auto_map   = _auto_map(raw_df.columns.tolist())
col_opts   = ["(none)"] + raw_df.columns.tolist()
missing_req = [c for c in REQUIRED_COLS if auto_map.get(c) is None]

with st.expander("Adjust column mapping", expanded=bool(missing_req)):
    final_map: dict[str, str | None] = {}
    ui_cols = st.columns(3)
    for i, expected in enumerate(ALL_EXPECTED):
        auto_val = auto_map.get(expected)
        default_idx = col_opts.index(auto_val) if auto_val in col_opts else 0
        sel = ui_cols[i % 3].selectbox(
            expected,
            options=col_opts,
            index=default_idx,
            key=f"col_map_{expected}",
        )
        final_map[expected] = None if sel == "(none)" else sel

# ─── Build mapped DataFrame ───────────────────────────────────────────────────
try:
    rename = {v: k for k, v in final_map.items() if v is not None and v != k}
    df     = raw_df.rename(columns=rename)

    still_missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if still_missing:
        st.error(f"Missing required columns after mapping: {still_missing}")
        st.stop()

    df["timestamp"] = _parse_timestamp(df["timestamp"])
    df = (df.sort_values("timestamp")
            .drop_duplicates(subset=["timestamp"])
            .reset_index(drop=True))

except Exception as e:
    st.error(f"Error processing data: {e}")
    st.stop()

# ─── Resample to uniform fs ───────────────────────────────────────────────────
fs        = st.session_state.get("fs", 5.0)
period_us = int(1e6 / fs)

try:
    df_rs = (df.set_index("timestamp")
               .resample(f"{period_us}us")
               .interpolate(method="time")
               .reset_index()
               .rename(columns={"index": "timestamp"}))
except Exception as e:
    st.warning(f"Resampling failed ({e}) — using raw data.")
    df_rs = df.copy()

# ─── Data quality report ──────────────────────────────────────────────────────
st.markdown("### 📋 Data Quality Report")

spike_threshold = st.session_state.get("spike_threshold", 5.0)

if "timestamp" in df_rs.columns and len(df_rs) > 1:
    t_s    = df_rs["timestamp"].dropna().sort_values()
    diffs  = t_s.diff().dt.total_seconds().dropna()
    med_dt = float(diffs.median()) if len(diffs) else 1.0 / fs
    det_fs = round(1.0 / med_dt, 3) if med_dt > 0 else fs
    t_start, t_end = t_s.iloc[0], t_s.iloc[-1]
    duration_s     = (t_end - t_start).total_seconds()
    n_gaps         = int((diffs > 2 * med_dt).sum())
else:
    det_fs, t_start, t_end, duration_s, n_gaps = fs, None, None, 0.0, 0

c1, c2, c3, c4 = st.columns(4)
c1.metric("Sample count",  f"{len(df_rs):,}")
c2.metric("Duration",      f"{duration_s / 60:.1f} min" if duration_s else "—")
c3.metric("Detected fs",   f"{det_fs} Hz")
c4.metric("Time gaps",     str(n_gaps))

# Missing % + spike table
num_cols = [c for c in ALL_EXPECTED if c in df_rs.columns]
miss_pct = {c: round(100 * df_rs[c].isna().mean(), 2) for c in num_cols}
qc_df = pd.DataFrame.from_dict(miss_pct, orient="index", columns=["% Missing"])
qc_df.index.name = "Column"

spike_cols = ["accel_x", "accel_y", "accel_z", "gyro_x", "gyro_y", "gyro_z"]
spike_counts: dict[str, int] = {}
for c in spike_cols:
    if c in df_rs.columns:
        arr = df_rs[c].dropna().values
        if len(arr) > 3:
            std = np.nanstd(arr)
            if std > 0:
                z = np.abs((arr - np.nanmean(arr)) / std)
                spike_counts[c] = int((z > spike_threshold).sum())

if spike_counts:
    sc_df = pd.DataFrame.from_dict(
        spike_counts, orient="index",
        columns=[f"Spikes (|z|>{spike_threshold:.0f})"])
    qc_df = qc_df.join(sc_df, how="left")
    qc_df[f"Spikes (|z|>{spike_threshold:.0f})"] = (
        qc_df[f"Spikes (|z|>{spike_threshold:.0f})"].fillna(0).astype(int))

st.dataframe(qc_df, use_container_width=True)

# ─── Raw signal preview ───────────────────────────────────────────────────────
st.markdown("### 📉 Raw Signal Preview")

plot_cols = [c for c in ["accel_z", "gyro_z", "pressure", "accel_x", "accel_y"]
             if c in df_rs.columns][:4]

max_preview = int(fs * 300)
df_preview  = df_rs.iloc[:max_preview]

if plot_cols and "timestamp" in df_preview.columns:
    fig, axes = plt.subplots(
        len(plot_cols), 1,
        figsize=(12, 2.5 * len(plot_cols)),
        facecolor="white", sharex=True,
    )
    if len(plot_cols) == 1:
        axes = [axes]

    for idx, (col, ax) in enumerate(zip(plot_cols, axes)):
        ax.set_facecolor("white")
        t_vals = df_preview["timestamp"]
        y_vals = df_preview[col]
        ax.plot(t_vals, y_vals, color=CHART_COLORS[idx % len(CHART_COLORS)],
                linewidth=0.7, rasterized=True)
        ax.set_ylabel(LABEL_MAP.get(col, col), fontsize=9)
        ax.grid(True, alpha=0.3)
        # Spike markers
        if col in spike_counts and spike_counts[col] > 0:
            arr   = df_preview[col].values
            mean_ = np.nanmean(arr)
            std_  = np.nanstd(arr)
            if std_ > 0:
                z_vals     = np.abs((arr - mean_) / std_)
                spike_mask = z_vals > spike_threshold
                ax.scatter(t_vals[spike_mask], y_vals[spike_mask],
                           color="red", s=12, zorder=5, label="Spike")
                ax.legend(fontsize=7, loc="upper right")

    axes[-1].set_xlabel("Time")
    fig.suptitle("Raw IMU Signal (up to 5 min preview)", fontsize=11)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
else:
    st.warning("No plottable columns found in the mapped data.")

# ─── Data table preview ───────────────────────────────────────────────────────
st.markdown("### 🔍 Data Preview (first 50 rows)")
preview_cols = ["timestamp"] + [c for c in ALL_EXPECTED
                                 if c in df_rs.columns and c != "timestamp"]
st.dataframe(df_rs[preview_cols].head(50), use_container_width=True)

# ─── Store to session_state ───────────────────────────────────────────────────
st.session_state.update({
    "df":             df_rs,
    "detected_fs":    det_fs,
    "t_start":        str(t_start) if t_start is not None else "",
    "t_end":          str(t_end)   if t_end   is not None else "",
    "n_samples_raw":  len(df_rs),
})

st.success("✅ Data ready — proceed to ⚙️ Signal Processing.")

"""
core/export.py
PDF (ReportLab) and Excel (openpyxl) export generators.

PDF pages
  1. Cover — project info + summary statistics table
  2. Formulas — signal processing pipeline + all three Hs methods
  3. Hs time series chart
  4. Energy spectrum chart + spectral parameters
  5. Method comparison scatter plots
  6. Full epoch data table
"""

from __future__ import annotations

import io
import os
import glob
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ─── Thai font helpers (shared by matplotlib + ReportLab) ─────────────────────

def _find_thai_font_path() -> str:
    candidates = [
        "/usr/share/fonts/truetype/noto/NotoSansThai-Regular.ttf",
        "/usr/share/fonts/truetype/tlwg/Garuda.ttf",
        "/usr/share/fonts/truetype/tlwg/Loma.ttf",
        "/usr/share/fonts/truetype/tlwg/Sarabun.ttf",
        "/usr/share/fonts/truetype/thai-tlwg/Garuda.ttf",
    ]
    for p in candidates:
        if os.path.exists(p):
            return p
    for pattern in [
        "/usr/share/fonts/**/NotoSansThai*.ttf",
        "/usr/share/fonts/**/Garuda*.ttf",
        "/usr/share/fonts/**/Sarabun*.ttf",
        "/usr/share/fonts/**/*Thai*.ttf",
    ]:
        matches = glob.glob(pattern, recursive=True)
        if matches:
            return matches[0]
    return ""


THAI_FONT_PATH = _find_thai_font_path()
_THAI_RL_NAME  = "NotoThai"   # ReportLab registration name


def _apply_matplotlib_thai_font() -> None:
    if not THAI_FONT_PATH:
        return
    import matplotlib.font_manager as fm
    fm.fontManager.addfont(THAI_FONT_PATH)
    prop = fm.FontProperties(fname=THAI_FONT_PATH)
    plt.rcParams["font.family"]        = prop.get_name()
    plt.rcParams["axes.unicode_minus"] = False


_apply_matplotlib_thai_font()


def _register_rl_thai_font() -> str:
    """Register NotoSansThai with ReportLab and return the font name to use."""
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    global _THAI_RL_NAME
    try:
        pdfmetrics.getFont(_THAI_RL_NAME)
        return _THAI_RL_NAME
    except Exception:
        pass
    if THAI_FONT_PATH and os.path.exists(THAI_FONT_PATH):
        try:
            pdfmetrics.registerFont(TTFont(_THAI_RL_NAME, THAI_FONT_PATH))
            return _THAI_RL_NAME
        except Exception:
            pass
    return "Helvetica"


# ─── Matplotlib figure helpers ────────────────────────────────────────────────

def _fig_to_rl_image(fig: plt.Figure, width: float = 450, height: float = 270):
    """Convert a matplotlib Figure to a ReportLab Image."""
    from reportlab.platypus import Image as RLImage
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight", facecolor="white")
    buf.seek(0)
    return RLImage(buf, width=width, height=height)


def _make_timeseries_fig(results: List[Dict[str, Any]]) -> plt.Figure:
    epochs  = list(range(1, len(results) + 1))
    Hs_rect = [r.get("Hs_rect", np.nan) for r in results]
    Hs_spec = [r.get("Hs_spec", np.nan) for r in results]
    Hs_zc   = [r.get("Hs_zc",   np.nan) for r in results]

    fig, ax = plt.subplots(figsize=(9, 3.5), facecolor="white")
    ax.set_facecolor("white")
    ax.plot(epochs, Hs_rect, "b-o", markersize=3, label="Hs_rect")
    ax.plot(epochs, Hs_spec, "r-s", markersize=3, label="Hs_spec")
    ax.plot(epochs, Hs_zc,   "g-^", markersize=3, label="Hs_zc")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Hs (m)")
    ax.set_title("Significant Wave Height — All Methods")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def _make_spectrum_fig(results: List[Dict[str, Any]], epoch_idx: int) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(9, 3.5), facecolor="white")
    ax.set_facecolor("white")
    if 0 <= epoch_idx < len(results):
        r     = results[epoch_idx]
        f_arr = r.get("f_arr")
        p_arr = r.get("Pxx_arr")
        if f_arr is not None and p_arr is not None:
            ax.fill_between(f_arr, p_arr, alpha=0.35, color="steelblue")
            ax.plot(f_arr, p_arr, color="steelblue", linewidth=1.5, label="Welch PSD")
            fp = r.get("fp", np.nan)
            if np.isfinite(fp):
                ax.axvline(fp, color="red", linestyle="--", linewidth=1.2,
                           label=f"fp = {fp:.4f} Hz")
            ax.set_xlabel("Frequency (Hz)")
            ax.set_ylabel("Spectral density (m²/Hz)")
            ax.set_title(f"Energy Spectrum — Epoch {epoch_idx + 1}")
            ax.legend()
            ax.grid(True, alpha=0.3)
            ax.set_xlim(left=0)
    fig.tight_layout()
    return fig


def _make_scatter_fig(results: List[Dict[str, Any]]) -> plt.Figure:
    from scipy.stats import pearsonr

    Hs_rect = np.array([r.get("Hs_rect", np.nan) for r in results])
    Hs_spec = np.array([r.get("Hs_spec", np.nan) for r in results])
    Hs_zc   = np.array([r.get("Hs_zc",   np.nan) for r in results])

    fig, axes = plt.subplots(1, 2, figsize=(9, 4), facecolor="white")
    for ax in axes:
        ax.set_facecolor("white")

    for ax, y_arr, ylabel, color in [
        (axes[0], Hs_spec, "Hs_spec (m)", "red"),
        (axes[1], Hs_zc,   "Hs_zc (m)",   "green"),
    ]:
        mask = np.isfinite(Hs_rect) & np.isfinite(y_arr)
        if mask.sum() > 1:
            x_m, y_m = Hs_rect[mask], y_arr[mask]
            r_val, _ = pearsonr(x_m, y_m)
            rmse     = float(np.sqrt(np.mean((x_m - y_m) ** 2)))
            ax.scatter(x_m, y_m, c=color, alpha=0.6, s=20)
            lims = [min(x_m.min(), y_m.min()), max(x_m.max(), y_m.max())]
            ax.plot(lims, lims, "k--", lw=1, label="1:1")
            ax.set_xlabel("Hs_rect (m)")
            ax.set_ylabel(ylabel)
            ax.set_title(f"R²={r_val**2:.3f}  RMSE={rmse:.3f} m")
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


# ─── Excel export ─────────────────────────────────────────────────────────────

def build_excel(
    results: List[Dict[str, Any]],
    selected_epoch_idx: int = 0,
) -> bytes:
    """
    Build an Excel workbook with 3 sheets:
      Summary    — mean / max / min / std for all Hs methods
      Time Series — full epoch table
      Spectrum   — f and Pxx for the selected epoch
    """
    import openpyxl
    from openpyxl.styles import Font, PatternFill, Alignment
    from openpyxl.utils import get_column_letter

    wb = openpyxl.Workbook()

    HDR_FONT  = Font(bold=True, color="FFFFFF")
    HDR_FILL  = PatternFill(fill_type="solid", fgColor="1F4E79")
    HDR_ALIGN = Alignment(horizontal="center", vertical="center")

    def _style_header(ws, row: int = 1) -> None:
        for cell in ws[row]:
            cell.font      = HDR_FONT
            cell.fill      = HDR_FILL
            cell.alignment = HDR_ALIGN

    def _auto_width(ws) -> None:
        for col in ws.columns:
            max_len    = max((len(str(c.value)) for c in col if c.value), default=8)
            col_letter = get_column_letter(col[0].column)
            ws.column_dimensions[col_letter].width = min(max_len + 4, 40)

    # Sheet 1: Summary
    ws1 = wb.active
    ws1.title = "Summary"
    ws1.append(["Method", "Mean (m)", "Max (m)", "Min (m)", "Std Dev (m)"])
    _style_header(ws1)

    for name, key in [
        ("Rectangular (Hs_rect)", "Hs_rect"),
        ("Spectral (Hs_spec)",    "Hs_spec"),
        ("Zero-crossing (Hs_zc)", "Hs_zc"),
    ]:
        vals = np.array([r[key] for r in results
                         if r.get(key) is not None and np.isfinite(r.get(key, np.nan))])
        if len(vals):
            ws1.append([name,
                        round(float(np.mean(vals)), 4),
                        round(float(np.max(vals)),  4),
                        round(float(np.min(vals)),  4),
                        round(float(np.std(vals)),  4)])
        else:
            ws1.append([name, "-", "-", "-", "-"])
    _auto_width(ws1)

    # Sheet 2: Time Series
    ws2 = wb.create_sheet("Time Series")
    ws2.append(["Epoch", "Start", "End",
                "Hs_rect (m)", "Hs_spec (m)", "Hs_zc (m)",
                "Tp (s)", "Tm02 (s)", "H_max (m)", "T_mean (s)", "Wave count"])
    _style_header(ws2)

    def _fmt(v, dec: int = 4):
        if v is None or (isinstance(v, float) and not np.isfinite(v)):
            return ""
        if isinstance(v, float):
            return round(v, dec)
        return v

    for i, r in enumerate(results):
        ws2.append([
            i + 1,
            _fmt(r.get("epoch_start")),
            _fmt(r.get("epoch_end")),
            _fmt(r.get("Hs_rect")), _fmt(r.get("Hs_spec")), _fmt(r.get("Hs_zc")),
            _fmt(r.get("Tp"),   2), _fmt(r.get("Tm02"),  2),
            _fmt(r.get("H_max")),   _fmt(r.get("T_mean"), 2),
            r.get("wave_count", 0),
        ])
    _auto_width(ws2)

    # Sheet 3: Spectrum for selected epoch
    ws3 = wb.create_sheet("Spectrum")
    ws3.append(["Frequency (Hz)", "Spectral Density (m²/Hz)"])
    _style_header(ws3)

    if 0 <= selected_epoch_idx < len(results):
        sel   = results[selected_epoch_idx]
        f_arr = sel.get("f_arr")
        p_arr = sel.get("Pxx_arr")
        if f_arr is not None and p_arr is not None:
            for fv, pv in zip(f_arr, p_arr):
                ws3.append([round(float(fv), 6), round(float(pv), 8)])
    _auto_width(ws3)

    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


# ─── PDF export ───────────────────────────────────────────────────────────────

def build_pdf(
    results: List[Dict[str, Any]],
    epoch_idx: int = 0,
    date_range: str = "",
    n_samples: int = 0,
    fs: float = 5.0,
    lowcut:  float = 0.05,
    highcut: float = 2.0,
    filter_order: int = 4,
) -> bytes:
    """
    Build a multi-page PDF report (A4).

    Page 1  Cover + info + summary statistics
    Page 2  Signal processing formulas
    Page 3  Hs time series chart
    Page 4  Energy spectrum chart + spectral parameters
    Page 5  Method comparison scatter plots
    Page 6  Full epoch data table
    """
    from reportlab.platypus import (
        SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak,
    )
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.pagesizes import A4
    from reportlab.lib import colors
    from reportlab.lib.units import cm

    font = _register_rl_thai_font()

    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf, pagesize=A4,
        leftMargin=2*cm, rightMargin=2*cm,
        topMargin=2*cm,  bottomMargin=2*cm,
    )

    # ── Style definitions ──────────────────────────────────────────────────
    def ps(name, base="Normal", **kw) -> ParagraphStyle:
        return ParagraphStyle(name, fontName=font, **kw)

    title_s  = ps("Title",  fontSize=18, leading=26, alignment=1, spaceAfter=10)
    h2_s     = ps("H2",     fontSize=13, leading=18, spaceBefore=10, spaceAfter=5,
                   textColor=colors.HexColor("#1F4E79"))
    h3_s     = ps("H3",     fontSize=11, leading=15, spaceBefore=6, spaceAfter=3,
                   textColor=colors.HexColor("#2E75B6"))
    body_s   = ps("Body",   fontSize=9,  leading=13)
    mono_s   = ParagraphStyle(
                   "Mono", fontName="Courier", fontSize=8, leading=12,
                   backColor=colors.HexColor("#F5F5F5"),
                   leftIndent=10, rightIndent=10,
                   spaceBefore=2, spaceAfter=2,
                   borderPadding=(4, 6, 4, 6))

    tbl_style = TableStyle([
        ("BACKGROUND",   (0, 0), (-1, 0),  colors.HexColor("#1F4E79")),
        ("TEXTCOLOR",    (0, 0), (-1, 0),  colors.white),
        ("FONTNAME",     (0, 0), (-1, -1), font),
        ("FONTSIZE",     (0, 0), (-1, -1), 8),
        ("ALIGN",        (0, 0), (-1, -1), "CENTER"),
        ("VALIGN",       (0, 0), (-1, -1), "MIDDLE"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
            [colors.HexColor("#EBF3FB"), colors.white]),
        ("GRID",         (0, 0), (-1, -1), 0.4, colors.HexColor("#AAAAAA")),
        ("TOPPADDING",   (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING",(0, 0), (-1, -1), 3),
    ])

    story: list = []

    # ── Page 1: Cover + Summary ────────────────────────────────────────────
    story.append(Paragraph("IMU Buoy Wave Height Analysis", title_s))
    story.append(Paragraph("Significant Wave Height (Hs) Report", h2_s))
    story.append(Spacer(1, 0.4*cm))

    info_tbl = Table([
        ["Item",            "Value"],
        ["Data time range", date_range or "—"],
        ["Total samples",   f"{n_samples:,}"],
        ["Epochs analyzed", str(len(results))],
        ["Sampling rate",   f"{fs} Hz"],
        ["Bandpass range",  f"{lowcut}–{highcut} Hz"],
        ["Filter order",    str(filter_order)],
    ], colWidths=[7*cm, 10*cm])
    info_tbl.setStyle(tbl_style)
    story.append(info_tbl)
    story.append(Spacer(1, 0.5*cm))

    story.append(Paragraph("Statistics Summary", h2_s))
    stat_rows = [["Method", "Mean (m)", "Max (m)", "Min (m)", "S.D. (m)"]]
    for name, key in [
        ("Rectangular (Hs_rect)", "Hs_rect"),
        ("Spectral (Hs_spec)",    "Hs_spec"),
        ("Zero-crossing (Hs_zc)", "Hs_zc"),
    ]:
        v = np.array([r[key] for r in results
                      if r.get(key) is not None and np.isfinite(r.get(key, np.nan))])
        if len(v):
            stat_rows.append([name,
                               f"{np.mean(v):.3f}", f"{np.max(v):.3f}",
                               f"{np.min(v):.3f}", f"{np.std(v):.3f}"])
        else:
            stat_rows.append([name, "—", "—", "—", "—"])

    stat_tbl = Table(stat_rows, colWidths=[7*cm, 3*cm, 3*cm, 3*cm, 3*cm])
    stat_tbl.setStyle(tbl_style)
    story.append(stat_tbl)
    story.append(PageBreak())

    # ── Page 2: Formulas ───────────────────────────────────────────────────
    story.append(Paragraph("Signal Processing & Analysis Formulas", h2_s))

    story.append(Paragraph("1. Tilt Correction (Complementary Filter)", h3_s))
    for line in [
        "pitch = atan2(ax,  sqrt(ay² + az²))",
        "roll  = atan2(ay,  sqrt(ax² + az²))",
        "az_corrected = az / cos(pitch) / cos(roll)",
    ]:
        story.append(Paragraph(line, mono_s))
    story.append(Spacer(1, 0.2*cm))

    story.append(Paragraph(
        "Valid for tilt angles < 30°. Guards prevent division by zero near 90°.", body_s))
    story.append(Spacer(1, 0.3*cm))

    story.append(Paragraph(
        f"2. Bandpass Filter — {filter_order}th-order Butterworth, zero-phase (filtfilt)", h3_s))
    for line in [
        f"Pass band : {lowcut} Hz  to  {highcut} Hz",
        f"Applied to: vertical acceleration (az_corrected)",
    ]:
        story.append(Paragraph(line, mono_s))
    story.append(Spacer(1, 0.3*cm))

    story.append(Paragraph("3. Double Integration — Acceleration → Displacement", h3_s))
    for line in [
        "v[n] = (1/fs) × Σ az_filtered[k]    then  v -= mean(v)",
        "d[n] = (1/fs) × Σ v[k]               then  d -= mean(d)",
    ]:
        story.append(Paragraph(line, mono_s))
    story.append(Paragraph(
        "DC drift is removed after each integration stage to suppress long-period bias.", body_s))
    story.append(Spacer(1, 0.3*cm))

    story.append(Paragraph(
        f"4. High-Pass Filter (Displacement) — {filter_order}th-order Butterworth, zero-phase", h3_s))
    for line in [f"Cutoff : {lowcut} Hz   Applied to: displacement d[n]"]:
        story.append(Paragraph(line, mono_s))
    story.append(Spacer(1, 0.4*cm))

    story.append(Paragraph("Method A — Rectangular (Standard Deviation)", h3_s))
    for line in [
        "Hs_rect = 4σ = 4 × std(d)",
        "  where σ = standard deviation of the zero-mean displacement per epoch",
        "  Based on: Hs ≈ 4√m₀  and  m₀ = σ² for a Gaussian sea surface",
    ]:
        story.append(Paragraph(line, mono_s))
    story.append(Spacer(1, 0.3*cm))

    story.append(Paragraph("Method B — Spectral (Welch PSD)", h3_s))
    for line in [
        "S(f) = Welch PSD of d   [nperseg = largest power-of-2 ≤ N/4, max 512]",
        "m₀   = ∫[f_low → f_high]  S(f) df          (zeroth moment)",
        "m₂   = ∫[f_low → f_high]  f²·S(f) df       (second moment)",
        "Hs_spec = 4√m₀",
        "fp      = argmax S(f)    (peak frequency)",
        "Tp      = 1 / fp         (peak period)",
        "Tm02    = √(m₀ / m₂)    (mean zero-crossing period)",
    ]:
        story.append(Paragraph(line, mono_s))
    story.append(Spacer(1, 0.3*cm))

    story.append(Paragraph("Method C — Zero-Crossing (WMO Up-Crossing)", h3_s))
    for line in [
        "Find all up-crossings (signal crosses zero in positive direction)",
        "For each wave i between consecutive up-crossings:",
        "    H_i = max(d_i) - min(d_i)     (individual wave height)",
        "    T_i = (i_end - i_start) / fs  (individual wave period)",
        "Sort H_i descending, select top 1/3:",
        "    Hs_zc  = mean(top 1/3 H_i)",
        "    H_max  = H_1  (largest individual wave)",
        "    T_mean = mean(all T_i)",
    ]:
        story.append(Paragraph(line, mono_s))
    story.append(PageBreak())

    # ── Page 3: Hs Time Series ─────────────────────────────────────────────
    story.append(Paragraph("Significant Wave Height — Time Series", h2_s))
    fig_ts = _make_timeseries_fig(results)
    story.append(_fig_to_rl_image(fig_ts))
    plt.close(fig_ts)
    story.append(PageBreak())

    # ── Page 4: Spectrum ───────────────────────────────────────────────────
    story.append(Paragraph(f"Energy Spectrum — Epoch {epoch_idx + 1}", h2_s))
    fig_sp = _make_spectrum_fig(results, epoch_idx)
    story.append(_fig_to_rl_image(fig_sp))
    plt.close(fig_sp)

    if 0 <= epoch_idx < len(results):
        r = results[epoch_idx]
        sp_rows = [
            ["Parameter", "Value"],
            ["Hs_spec (m)", _fv(r.get("Hs_spec"), 3)],
            ["Tp (s)",      _fv(r.get("Tp"),      2)],
            ["Tm02 (s)",    _fv(r.get("Tm02"),    2)],
            ["fp (Hz)",     _fv(r.get("fp"),       4)],
        ]
        sp_tbl = Table(sp_rows, colWidths=[7*cm, 10*cm])
        sp_tbl.setStyle(tbl_style)
        story.append(Spacer(1, 0.4*cm))
        story.append(sp_tbl)
    story.append(PageBreak())

    # ── Page 5: Comparison ─────────────────────────────────────────────────
    story.append(Paragraph("Method Comparison — Scatter Plots", h2_s))
    fig_sc = _make_scatter_fig(results)
    story.append(_fig_to_rl_image(fig_sc, width=470, height=220))
    plt.close(fig_sc)
    story.append(PageBreak())

    # ── Page 6: Full epoch table ───────────────────────────────────────────
    story.append(Paragraph("Full Epoch Data Table", h2_s))
    hdr = ["Epoch", "Hs_rect\n(m)", "Hs_spec\n(m)", "Hs_zc\n(m)",
           "Tp\n(s)", "Tm02\n(s)", "H_max\n(m)", "T_mean\n(s)", "Waves"]
    rows = [hdr]
    for i, r in enumerate(results):
        rows.append([
            str(i + 1),
            _fv(r.get("Hs_rect")), _fv(r.get("Hs_spec")), _fv(r.get("Hs_zc")),
            _fv(r.get("Tp"),   2), _fv(r.get("Tm02"),   2),
            _fv(r.get("H_max")),   _fv(r.get("T_mean"), 2),
            str(r.get("wave_count", 0)),
        ])
    col_w = [1.3*cm, 2.1*cm, 2.1*cm, 2.1*cm,
              2.0*cm, 2.0*cm, 2.1*cm, 2.1*cm, 1.6*cm]
    epoch_tbl = Table(rows, colWidths=col_w, repeatRows=1)
    epoch_tbl.setStyle(tbl_style)
    story.append(epoch_tbl)

    doc.build(story)
    return buf.getvalue()


def _fv(v: Any, dec: int = 3) -> str:
    """Format a float value for table cells."""
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "—"
    return f"{float(v):.{dec}f}"

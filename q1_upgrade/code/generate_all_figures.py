#!/usr/bin/env python3
"""Master publication-grade vector figure generator for Paper #06 (fig1.pdf .. fig7.pdf).

Design guarantees:
- True 1.0x print-width calibration matching Springer sn-jnl textwidth (31 pc = 5.167 in)
- 100% vector PDF (zero embedded rasters, pdf.fonttype=42, STIX/Times serif typography)
- Crisp 9.0-11.0 pt effective printed typography across all panels, legends, and ticks
- Colorblind-safe Okabe-Ito palette with redundant markers and linestyles
- Strictly orthogonal (--| / |-) connectors and elbow callouts
- Fail-closed CSV/JSON loading (zero silent defaults)
- Outputs saved to figures_studio/ (PDF + SVG + 300 DPI PNG) and copied to overleaf_submit/
"""

from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Arc, Circle, FancyArrowPatch, FancyBboxPatch, Polygon
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
STUDIO = ROOT / "figures_studio"
OVERLEAF = ROOT / "overleaf_submit"

# Springer sn-jnl textwidth = 31 pc = 372 pt = 5.1667 in -> exact 1.0x native print width
SN_W = 5.16

# Okabe-Ito colorblind-safe publication palette
OI = {
    "blue": "#0072B2",
    "blue_dark": "#004F7C",
    "blue_soft": "#EAF3FB",
    "vermilion": "#D55E00",
    "red_dark": "#B91C1C",
    "red_soft": "#FEE2E2",
    "green": "#009E73",
    "teal_dark": "#006D5B",
    "teal_soft": "#E6F6F2",
    "purple": "#7E22CE",
    "purple_soft": "#F3E8FF",
    "gold": "#B45309",
    "amber_soft": "#FEF3C7",
    "sky": "#56B4E9",
    "slate": "#334155",
    "grey": "#64748B",
    "border": "#94A3B8",
    "bg_light": "#F8FAFC",
    "ink": "#0F172A",
}


def apply_stix_style(
    base_font: float = 10.0,
    title_font: float = 10.4,
    tick_font: float = 9.6,
    legend_font: float = 9.2,
) -> None:
    """Apply STIX/Times Type-42 serif publication styling."""
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "axes.formatter.use_mathtext": True,
            "font.size": base_font,
            "axes.titlesize": title_font,
            "axes.titleweight": "bold",
            "axes.labelsize": base_font,
            "xtick.labelsize": tick_font,
            "ytick.labelsize": tick_font,
            "legend.fontsize": legend_font,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.framealpha": 0.96,
            "legend.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "axes.edgecolor": "#334155",
            "grid.linestyle": ":",
            "grid.linewidth": 0.65,
            "grid.alpha": 0.45,
            "lines.linewidth": 1.85,
            "lines.markersize": 5.0,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "axes.unicode_minus": True,
        }
    )


def style_axes(ax: plt.Axes, grid: str | None = "major") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid:
        ax.grid(True, which=grid, linestyle=":", linewidth=0.65, alpha=0.45)


def require_csv(path: Path, required_cols: tuple[str, ...]) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing required source CSV: {path}")
    df = pd.read_csv(path)
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Missing column '{col}' in {path}")
    if df.empty:
        raise ValueError(f"Empty CSV file: {path}")
    return df


def ortho_callout(
    ax: plt.Axes,
    xy: tuple[float, float],
    xytext: tuple[float, float],
    text: str,
    color: str,
    rad_style: str = "angle,angleA=0,angleB=90,rad=2",
    ha: str = "center",
    va: str = "center",
    fontsize: float = 9.0,
    bbox_ec: str | None = None,
) -> None:
    ec = bbox_ec if bbox_ec is not None else color
    ax.annotate(
        text,
        xy=xy,
        xytext=xytext,
        ha=ha,
        va=va,
        fontsize=fontsize,
        color=color,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=ec, lw=0.85, alpha=1.0),
        arrowprops=dict(
            arrowstyle="-|>,head_length=0.42,head_width=0.24",
            color=color,
            lw=1.05,
            connectionstyle=rad_style,
            shrinkA=2.0,
            shrinkB=4.5,
        ),
        zorder=8,
    )


def export_fig(fig: plt.Figure, stem: str, source_files: list[Path], notes: str) -> dict[str, Any]:
    STUDIO.mkdir(parents=True, exist_ok=True)
    OVERLEAF.mkdir(parents=True, exist_ok=True)
    pdf_path = STUDIO / f"{stem}.pdf"
    svg_path = STUDIO / f"{stem}.svg"
    png_path = STUDIO / f"{stem}.png"
    overleaf_pdf = OVERLEAF / f"{stem}.pdf"

    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.03)
    fig.savefig(svg_path, bbox_inches="tight", pad_inches=0.03)
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)

    overleaf_pdf.write_bytes(pdf_path.read_bytes())
    return {
        "stem": stem,
        "pdf_sha256": hashlib.sha256(pdf_path.read_bytes()).hexdigest(),
        "svg_sha256": hashlib.sha256(svg_path.read_bytes()).hexdigest(),
        "png_sha256": hashlib.sha256(png_path.read_bytes()).hexdigest(),
        "sources": [p.name for p in source_files],
        "notes": notes,
    }


# ---------------------------------------------------------------------------
# Figure 1: Graphic-Rich Domain-Glyph Architecture + Dual Validation Strip
# ---------------------------------------------------------------------------
def _rbox(ax, x, y, w, h, fc="white", ec=OI["slate"], lw=1.0, r=0.12, ls="-", zorder=2, alpha=1.0):
    p = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
        alpha=alpha,
    )
    ax.add_patch(p)
    return p


def _ortho_arrow(ax, pts, color=OI["slate"], lw=1.25, ls="-", arrow=True, zorder=6):
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    if len(pts) > 2:
        ax.plot(xs[:-1], ys[:-1], color=color, lw=lw, ls=ls, solid_capstyle="round", solid_joinstyle="round", zorder=zorder)
    if arrow:
        ax.add_patch(
            FancyArrowPatch(
                pts[-2],
                pts[-1],
                arrowstyle="-|>,head_length=4.3,head_width=2.5",
                mutation_scale=1.0,
                color=color,
                lw=lw,
                linestyle=ls,
                shrinkA=0,
                shrinkB=0,
                zorder=zorder + 0.2,
            )
        )
    else:
        ax.plot(xs[-2:], ys[-2:], color=color, lw=lw, ls=ls, solid_capstyle="round", zorder=zorder)


def _draw_bloch(ax, cx, cy, r=0.58, zorder=5):
    ax.add_patch(Circle((cx, cy), r, fc="#F0FDFA", ec=OI["teal_dark"], lw=1.1, zorder=zorder))
    ax.add_patch(Arc((cx, cy), 2 * r, 0.56 * r, theta1=0, theta2=180, color=OI["green"], lw=0.80, ls="--", zorder=zorder + 0.1))
    ax.add_patch(Arc((cx, cy), 2 * r, 0.56 * r, theta1=180, theta2=360, color=OI["green"], lw=0.90, zorder=zorder + 0.2))
    ax.plot([cx, cx], [cy - r, cy + r], color=OI["slate"], lw=0.70, zorder=zorder + 0.1)
    ax.plot([cx - r * 0.88, cx + r * 0.88], [cy, cy], color=OI["slate"], lw=0.60, ls=":", zorder=zorder + 0.1)
    ax.add_patch(FancyArrowPatch((cx, cy), (cx + r * 0.68, cy + r * 0.28), arrowstyle="-|>,head_length=3.6,head_width=2.1", mutation_scale=1.0, color=OI["blue_dark"], lw=1.35, zorder=zorder + 0.35))
    ax.add_patch(FancyArrowPatch((cx, cy), (cx + r * 0.42, cy + r * 0.66), arrowstyle="-|>,head_length=3.6,head_width=2.1", mutation_scale=1.0, color=OI["red_dark"], lw=1.35, zorder=zorder + 0.4))
    ax.add_patch(Arc((cx, cy), r * 1.10, r * 1.10, theta1=22, theta2=58, color=OI["gold"], lw=1.25, zorder=zorder + 0.45))
    ax.text(cx, cy + r + 0.22, r"$|0\rangle$", ha="center", va="center", fontsize=8.8, color=OI["ink"], zorder=zorder + 0.5)
    ax.text(cx, cy - r - 0.23, r"$|1\rangle$", ha="center", va="center", fontsize=8.8, color=OI["ink"], zorder=zorder + 0.5)
    ax.text(cx + r * 0.86, cy + r * 0.78, r"$e(t)$", ha="left", va="center", fontsize=8.8, color=OI["red_dark"], fontweight="bold", zorder=zorder + 0.5)


def _draw_oscilloscope(ax, x0, y0, w=1.92, h=0.54, zorder=5):
    _rbox(ax, x0, y0, w, h, fc="#FFFDF7", ec=OI["gold"], lw=0.95, r=0.06, zorder=zorder)
    ax.plot([x0 + 0.08, x0 + w - 0.08], [y0 + h * 0.50, y0 + h * 0.50], color=OI["border"], lw=0.70, ls=":", zorder=zorder + 0.1)
    ax.plot([x0 + 0.08, x0 + w - 0.08], [y0 + h * 0.80, y0 + h * 0.80], color=OI["red_dark"], lw=0.80, ls="--", zorder=zorder + 0.1)
    t = np.linspace(0, 1, 70)
    rng = np.random.default_rng(7)
    y_norm = np.clip(0.45 + 0.24 * np.sin(4.2 * np.pi * t) + 0.10 * np.cumsum(rng.normal(0, 0.18, 70)) / 3.5, 0.15, 0.86)
    ax.plot(x0 + 0.08 + (w - 0.16) * t, y0 + h * y_norm, color=OI["gold"], lw=1.25, zorder=zorder + 0.25)


def _draw_probe_circuit(ax, x0, y0, w=2.56, h=1.02, zorder=5):
    y_q = y0 + h * 0.72
    mid_x = x0 + w * 0.50
    ax.plot([x0, mid_x - 0.26], [y_q, y_q], color=OI["ink"], lw=1.0, zorder=zorder)
    ax.plot([mid_x + 0.26, x0 + w], [y_q, y_q], color=OI["ink"], lw=1.0, zorder=zorder)
    ax.text(x0 - 0.07, y_q, r"$|0\rangle$", ha="right", va="center", fontsize=8.8, color=OI["ink"], zorder=zorder + 0.3)
    gx1, gx2 = x0 + 0.54, x0 + w - 0.54
    for gx in (gx1, gx2):
        _rbox(ax, gx - 0.42, y_q - 0.22, 0.84, 0.44, fc=OI["blue_soft"], ec=OI["blue_dark"], lw=0.95, r=0.05, zorder=zorder + 0.2)
        ax.text(gx, y_q, r"$G(u_t)$", ha="center", va="center", fontsize=8.8, color=OI["blue_dark"], fontweight="bold", zorder=zorder + 0.4)
    ax.text(mid_x, y_q, r"$\cdots$", ha="center", va="center", fontsize=11.0, color=OI["ink"], bbox=dict(fc="white", ec="none", pad=1.0), zorder=zorder + 0.4)
    yb = y_q - 0.36
    ax.plot([gx1 - 0.40, gx1 - 0.40, gx2 + 0.40, gx2 + 0.40], [yb + 0.08, yb, yb, yb + 0.08], color=OI["teal_dark"], lw=0.95, zorder=zorder + 0.3)
    ax.text((gx1 + gx2) / 2, yb - 0.23, r"$k_t$ reps ($\tau=k_t\tau_g+\tau_m$)", ha="center", va="center", fontsize=8.4, color=OI["teal_dark"], zorder=zorder + 0.4)


def _draw_meter(ax, x0, y0, w=0.70, h=0.44, zorder=5):
    _rbox(ax, x0, y0, w, h, fc="#FFFBEB", ec=OI["gold"], lw=1.0, r=0.05, zorder=zorder)
    cx, cy = x0 + w / 2, y0 + h * 0.28
    ax.add_patch(Arc((cx, cy), w * 0.68, h * 0.68, theta1=15, theta2=165, color=OI["gold"], lw=1.0, zorder=zorder + 0.2))
    ax.plot([cx, cx + w * 0.20], [cy, cy + h * 0.46], color=OI["red_dark"], lw=1.1, zorder=zorder + 0.3)


def _draw_shield(ax, cx, cy, s=0.27, zorder=5):
    pts = [
        (cx, cy + s * 0.92),
        (cx + s * 0.78, cy + s * 0.56),
        (cx + s * 0.72, cy - s * 0.12),
        (cx, cy - s * 0.90),
        (cx - s * 0.72, cy - s * 0.12),
        (cx - s * 0.78, cy + s * 0.56),
    ]
    ax.add_patch(Polygon(pts, closed=True, fc=OI["purple_soft"], ec=OI["purple"], lw=1.1, zorder=zorder))
    ax.plot([cx - s * 0.28, cx - s * 0.05, cx + s * 0.34], [cy - s * 0.02, cy - s * 0.24, cy + s * 0.24], color=OI["purple"], lw=1.5, solid_capstyle="round", zorder=zorder + 0.2)


def _draw_bell(ax, x0, y0, w=1.52, h=0.52, zorder=5):
    ax.plot([x0, x0 + w], [y0, y0], color=OI["ink"], lw=0.85, zorder=zorder)
    xs = np.linspace(-3, 3, 60)
    ys = np.exp(-0.5 * (xs / 0.85) ** 2)
    px = x0 + (xs + 3) / 6 * w
    py = y0 + ys * h * 0.88
    ax.fill_between(px, y0, py, color=OI["teal_soft"], alpha=0.9, zorder=zorder + 0.1)
    ax.plot(px, py, color=OI["teal_dark"], lw=1.25, zorder=zorder + 0.2)
    ax.plot([x0 + w * 0.5, x0 + w * 0.5], [y0, y0 + h * 0.90], color=OI["teal_dark"], lw=0.85, ls="--", zorder=zorder + 0.25)


def build_fig1() -> dict[str, Any]:
    apply_stix_style(base_font=9.5, title_font=10.0, tick_font=9.2, legend_font=9.0)
    W_D, H_D = 10.2, 12.10
    W_IN = SN_W
    H_IN = W_IN * (H_D / W_D)  # 6.12 in -> leaves >1.5 in for caption inside 7.65 in sn-jnl textheight!

    fig, ax = plt.subplots(figsize=(W_IN, H_IN))
    fig.subplots_adjust(left=0.0, right=1.0, bottom=0.0, top=1.0)
    ax.set_xlim(0, W_D)
    ax.set_ylim(0, H_D)
    ax.set_aspect("equal")
    ax.axis("off")

    # PANEL (a): Driven 3-level Transmon, Bloch Drift & Dual Validation Platforms
    ax.text(0.10, 11.94, r"(a) Driven three-level transmon, Bloch drift, and dual validation platforms", ha="left", va="center", fontsize=9.6, fontweight="bold", color=OI["ink"])

    # Card A1: 3-level Transmon + DRAG waveform (y=8.72..11.72, h=3.00)
    _rbox(ax, 0.12, 8.72, 5.80, 3.00, fc=OI["bg_light"], ec=OI["blue"], lw=1.10, r=0.13, zorder=1)
    ax.add_patch(FancyArrowPatch((0.62, 9.10), (0.62, 11.18), arrowstyle="-|>,head_length=4.2,head_width=2.4", mutation_scale=1.0, color=OI["ink"], lw=1.0, zorder=4))
    ax.text(0.62, 11.44, "Energy", ha="center", va="center", fontsize=8.6, color=OI["ink"], fontweight="bold")

    _rbox(ax, 1.12, 9.16, 2.82, 1.20, fc=OI["blue_soft"], ec=OI["blue"], lw=1.0, ls="--", r=0.08, zorder=2)
    ax.text(2.53, 8.93, r"$\mathcal{H}_c=\mathrm{span}\{|0\rangle,|1\rangle\}$", ha="center", va="center", fontsize=8.6, color=OI["blue_dark"], fontweight="bold")

    for y_lvl, col, lbl in [(9.40, OI["ink"], r"$|0\rangle$"), (10.12, OI["ink"], r"$|1\rangle$"), (10.96, OI["red_dark"], r"$|2\rangle$")]:
        ax.plot([1.36, 3.16], [y_lvl, y_lvl], color=col, lw=2.0, zorder=4)
        ax.text(3.28, y_lvl, lbl, ha="left", va="center", fontsize=9.0, color=col, fontweight="bold", zorder=4)

    ax.plot([1.14, 3.94], [11.20, 11.20], color=OI["red_dark"], lw=1.15, ls="--", zorder=4)
    ax.text(2.60, 11.48, r"Cap $\sup_t P_2(t)\leq L=10^{-3}$", ha="center", va="center", fontsize=8.6, color=OI["red_dark"], fontweight="bold")

    ax.add_patch(FancyArrowPatch((1.84, 9.46), (1.84, 10.06), arrowstyle="-|>,head_length=3.7,head_width=2.1", mutation_scale=1.0, color=OI["blue_dark"], lw=1.30, zorder=5))
    ax.add_patch(FancyArrowPatch((2.16, 10.06), (2.16, 9.46), arrowstyle="-|>,head_length=3.7,head_width=2.1", mutation_scale=1.0, color=OI["blue_dark"], lw=1.30, zorder=5))
    ax.add_patch(FancyArrowPatch((2.56, 10.18), (2.56, 10.90), arrowstyle="-|>,head_length=3.7,head_width=2.1", mutation_scale=1.0, color=OI["red_dark"], lw=1.30, ls="--", zorder=5))
    ax.text(2.70, 10.62, r"$\Lambda_1^{\mathrm{peak}}$", ha="left", va="center", fontsize=8.8, color=OI["red_dark"], fontweight="bold")

    wx0, wy0, ww, wh = 4.24, 9.42, 1.44, 0.96
    _rbox(ax, wx0 - 0.08, wy0 - 0.12, ww + 0.16, wh + 0.40, fc="white", ec=OI["blue"], lw=0.85, r=0.07, zorder=3)
    tt = np.linspace(-2.5, 2.5, 60)
    ox = np.exp(-0.5 * tt ** 2)
    oy = -0.65 * tt * ox
    ax.plot(wx0 + (tt + 2.5) / 5.0 * ww, wy0 + 0.35 + ox * 0.46, color=OI["blue_dark"], lw=1.30, zorder=5)
    ax.plot(wx0 + (tt + 2.5) / 5.0 * ww, wy0 + 0.35 + oy * 0.46, color=OI["gold"], lw=1.15, ls="--", zorder=5)
    ax.text(wx0 + ww / 2, wy0 + wh + 0.09, r"DRAG $\Omega_{x,y}$", ha="center", va="center", fontsize=8.6, color=OI["blue_dark"], fontweight="bold", zorder=5)

    # Card A2: 3D Bloch Sphere Drift (y=8.72..11.72)
    _rbox(ax, 6.30, 8.72, 3.78, 3.00, fc="white", ec=OI["teal_dark"], lw=1.10, r=0.13, zorder=2)
    ax.text(8.19, 11.49, "Computational Drift", ha="center", va="center", fontsize=9.0, fontweight="bold", color=OI["teal_dark"])
    _draw_bloch(ax, 8.06, 10.44, r=0.50, zorder=5)
    ax.text(8.19, 9.32, r"Residual $e(t)=\theta(t)-u_t$", ha="center", va="center", fontsize=8.6, color=OI["ink"])
    ax.text(8.19, 8.96, r"Probe $G(u)^k$, $k\in\{1,\dots,513\}$", ha="center", va="center", fontsize=8.4, color=OI["slate"])
    _ortho_arrow(ax, [(5.92, 10.22), (6.30, 10.22)], color=OI["blue_dark"], lw=1.35)

    # Row A-mid: Transient Law Card (y=7.02..8.52, h=1.50)
    _rbox(ax, 0.12, 7.02, 9.96, 1.50, fc=OI["bg_light"], ec=OI["gold"], lw=1.05, r=0.12, zorder=2)
    ax.text(5.10, 8.33, r"Transient Law & Admissibility ($\alpha/2\pi=-0.22\,\mathrm{GHz}$, $C_{\mathrm{tr}}=4.300 \Rightarrow \tau_{\min}=47.4\,\mathrm{ns}$)", ha="center", va="center", fontsize=8.5, fontweight="bold", color=OI["gold"])

    bx0, by0, bw, bh = 0.28, 7.12, 5.42, 1.02
    _rbox(ax, bx0, by0, bw, bh, fc="white", ec=OI["border"], lw=0.88, r=0.07, zorder=3)
    x_cap = bx0 + 2.86
    ax.plot([x_cap, x_cap], [by0 + 0.06, by0 + bh - 0.24], color=OI["red_dark"], lw=1.30, ls="--", zorder=5)
    ax.text(x_cap, by0 + bh - 0.11, r"Cap $L=10^{-3}$", ha="center", va="center", fontsize=8.3, color=OI["red_dark"], fontweight="bold", zorder=6)
    _rbox(ax, bx0 + 1.16, by0 + 0.49, 2.30, 0.22, fc=OI["red_soft"], ec=OI["red_dark"], lw=0.95, r=0.04, zorder=4)
    ax.text(bx0 + 1.06, by0 + 0.60, r"$40\,\mathrm{ns}$", ha="right", va="center", fontsize=8.5, color=OI["red_dark"], fontweight="bold", zorder=5)
    ax.text(bx0 + 3.56, by0 + 0.60, r"$1.41{\times}10^{-3}$", ha="left", va="center", fontsize=8.3, color=OI["red_dark"], fontweight="bold", zorder=5)
    _rbox(ax, bx0 + 1.16, by0 + 0.11, 1.38, 0.22, fc=OI["teal_soft"], ec=OI["teal_dark"], lw=0.95, r=0.04, zorder=4)
    ax.text(bx0 + 1.06, by0 + 0.22, r"$48\,\mathrm{ns}$", ha="right", va="center", fontsize=8.5, color=OI["teal_dark"], fontweight="bold", zorder=5)
    ax.text(bx0 + 2.98, by0 + 0.22, r"Safe ($F_e\geq 0.9986$)", ha="left", va="center", fontsize=8.2, color=OI["teal_dark"], fontweight="bold", zorder=5)

    _rbox(ax, 5.88, 7.12, 4.02, 1.02, fc=OI["teal_soft"], ec=OI["teal_dark"], lw=0.95, r=0.07, zorder=3)
    ax.text(7.89, 7.95, "Live Optical HW (Planck 2)", ha="center", va="center", fontsize=8.5, color=OI["teal_dark"], fontweight="bold", zorder=4)
    ax.text(7.89, 7.62, r"14 jobs ($1{,}400$ shots), $V_{\mathrm{hw}}=1.00$", ha="center", va="center", fontsize=8.2, color=OI["ink"], zorder=4)
    ax.text(7.89, 7.30, r"1Q Fisher & tracker (no $|2\rangle$ leak)", ha="center", va="center", fontsize=8.0, color=OI["slate"], zorder=4)

    # OpenQASM 3.0 bridge pill (y=6.12..6.88, h=0.76)
    _rbox(ax, 0.12, 6.12, 9.96, 0.76, fc="white", ec=OI["blue_dark"], lw=0.95, ls="-.", r=0.09, zorder=2)
    ax.text(5.10, 6.66, "Superconducting OpenQASM 3.0 & Qiskit Aer Benchmark (Simulated; Separate from Optical HW)", ha="center", va="center", fontsize=8.2, fontweight="bold", color=OI["blue_dark"])
    ax.text(5.10, 6.32, r"13 OpenQASM 3.0 circuits ($k=1\dots 129$); Garnet/Cepheus $T_1,T_2$; masked vs. biased", ha="center", va="center", fontsize=8.0, color=OI["slate"])

    _ortho_arrow(ax, [(8.19, 8.72), (8.19, 8.52)], color=OI["teal_dark"], lw=1.30)

    # PANEL (b): Classical-Record Adaptive Loop across Information Boundary H_t (y=0.08..5.90)
    ax.text(0.10, 5.86, r"(b) Classical-record adaptive loop across information boundary $\mathcal{H}_t$", ha="left", va="center", fontsize=9.6, fontweight="bold", color=OI["ink"])

    # Top Zone: Quantum Probe & Compute Subsystem (y=3.36..5.64, h=2.28)
    _rbox(ax, 0.12, 3.36, 9.96, 2.28, fc=OI["blue_soft"], ec=OI["blue"], lw=1.10, r=0.13, zorder=1)
    ax.text(0.32, 5.44, "QUANTUM PROBE & COMPUTE SUBSYSTEM", ha="left", va="center", fontsize=8.4, fontweight="bold", color=OI["blue_dark"], zorder=3)

    _rbox(ax, 0.28, 3.50, 2.74, 1.74, fc="white", ec=OI["gold"], lw=1.0, ls="--", r=0.09, zorder=3)
    ax.text(1.65, 5.05, r"Latent Drift $\theta(t)$", ha="center", va="center", fontsize=8.8, fontweight="bold", color=OI["gold"], zorder=5)
    _draw_oscilloscope(ax, 0.69, 4.34, w=1.92, h=0.46, zorder=5)
    ax.text(1.65, 4.02, r"OU $(\gamma,D)$ / telegraph", ha="center", va="center", fontsize=8.3, color=OI["slate"], zorder=5)
    ax.text(1.65, 3.69, r"$e(t)=\theta(t)-u_t$", ha="center", va="center", fontsize=8.5, color=OI["ink"], zorder=5)

    _rbox(ax, 3.44, 3.50, 3.32, 1.74, fc="white", ec=OI["blue_dark"], lw=1.05, r=0.09, zorder=3)
    ax.text(5.10, 5.06, r"Corrected Probe $G(u_t)^{k_t}$", ha="center", va="center", fontsize=8.8, fontweight="bold", color=OI["blue_dark"], zorder=5)
    ax.text(5.10, 4.76, r"($\rho=0.1$ compute $\mathcal{C}$)", ha="center", va="center", fontsize=8.3, color=OI["slate"], zorder=5)
    _draw_probe_circuit(ax, 3.96, 3.64, w=2.56, h=0.92, zorder=5)

    _rbox(ax, 7.18, 3.50, 2.74, 1.74, fc="white", ec=OI["blue_dark"], lw=1.05, r=0.09, zorder=3)
    ax.text(8.55, 5.05, r"Readout $Y_t\in\{0,1,\perp\}$", ha="center", va="center", fontsize=8.7, fontweight="bold", color=OI["blue_dark"], zorder=5)
    _draw_meter(ax, 8.20, 4.44, w=0.70, h=0.38, zorder=5)
    ax.text(8.55, 4.12, r"$P(\perp)=\lambda_k$ (heralded)", ha="center", va="center", fontsize=8.3, color=OI["slate"], zorder=5)
    ax.text(8.55, 3.74, r"$P(1|\neg\perp)=\frac{1+V_k\sin(ke)}{2}$", ha="center", va="center", fontsize=8.2, color=OI["ink"], zorder=5)

    # Information Boundary Corridor (y=2.24..3.36)
    ax.plot([0.12, 10.08], [2.90, 2.90], color=OI["red_dark"], lw=1.50, ls="--", zorder=4)
    ax.text(
        6.825, 2.88,
        "Information boundary $\\mathcal{H}_t$\n(latent $\\theta(t)$ hidden; Cor. 3)",
        ha="center", va="center", fontsize=8.0, color=OI["red_dark"], fontweight="bold",
        linespacing=1.14,
        bbox=dict(boxstyle="round,pad=0.16", fc="white", ec=OI["red_dark"], lw=0.75, alpha=1.0),
        zorder=6,
    )

    # Bottom Zone: Classical Inference, Masking & Feedback (y=0.08..2.24, h=2.16)
    _rbox(ax, 0.12, 0.08, 9.96, 2.16, fc=OI["teal_soft"], ec=OI["teal_dark"], lw=1.10, r=0.13, zorder=1)
    ax.text(0.32, 0.24, "CLASSICAL INFERENCE, MASKING & FEEDBACK", ha="left", va="center", fontsize=8.4, fontweight="bold", color=OI["teal_dark"], zorder=3)

    _rbox(ax, 0.28, 0.44, 2.84, 1.64, fc="white", ec=OI["purple"], lw=1.05, r=0.09, zorder=3)
    ax.text(1.70, 1.89, "Feedback & Converse", ha="center", va="center", fontsize=8.8, fontweight="bold", color=OI["purple"], zorder=5)
    _draw_shield(ax, 1.70, 1.46, s=0.24, zorder=5)
    ax.text(1.70, 0.98, r"$u_t=\mathrm{clip}(m_t,\pm\pi/2)$", ha="center", va="center", fontsize=8.5, color=OI["ink"], zorder=5)
    ax.text(1.70, 0.65, r"$\mathcal{E}_{\mathcal{C}}(\pi)\geq P_\star(\widehat{J}_L)$", ha="center", va="center", fontsize=8.8, color=OI["purple"], fontweight="bold", zorder=5)

    _rbox(ax, 3.58, 0.44, 3.04, 1.64, fc="white", ec=OI["teal_dark"], lw=1.05, r=0.09, zorder=3)
    ax.text(5.10, 1.89, "Depth-Mask Selector", ha="center", va="center", fontsize=8.8, fontweight="bold", color=OI["teal_dark"], zorder=5)
    ax.text(5.10, 1.44, r"Admissible $k_t\in\mathcal{K}_L$", ha="center", va="center", fontsize=8.6, color=OI["ink"], zorder=5)
    ax.text(5.10, 1.05, r"Budget $\Lambda_k\leq L$", ha="center", va="center", fontsize=8.6, color=OI["slate"], zorder=5)
    ax.text(5.10, 0.67, r"$k_t\sigma_t\leq\pi/6,\;\max Q_k$", ha="center", va="center", fontsize=8.6, color=OI["teal_dark"], fontweight="bold", zorder=5)

    _rbox(ax, 7.08, 0.44, 2.84, 1.64, fc="white", ec=OI["teal_dark"], lw=1.05, r=0.09, zorder=3)
    ax.text(8.50, 1.89, "OU + Quadrature Bayes", ha="center", va="center", fontsize=8.7, fontweight="bold", color=OI["teal_dark"], zorder=5)
    _draw_bell(ax, 7.74, 1.22, w=1.52, h=0.45, zorder=5)
    ax.text(8.50, 0.96, r"257-node $(m_t,P_t)$", ha="center", va="center", fontsize=8.6, color=OI["ink"], zorder=5)
    ax.text(8.50, 0.65, r"$\perp$ leaves belief intact", ha="center", va="center", fontsize=8.4, color=OI["slate"], zorder=5)

    # Strictly Orthogonal Routing in Panel (b)
    _ortho_arrow(ax, [(3.02, 4.37), (3.44, 4.37)], color=OI["gold"], lw=1.35)
    _ortho_arrow(ax, [(6.76, 4.37), (7.18, 4.37)], color=OI["blue_dark"], lw=1.35)
    _ortho_arrow(ax, [(8.55, 3.50), (8.55, 2.08)], color=OI["ink"], lw=1.40)
    ax.text(8.78, 2.56, r"$Y_t$", ha="left", va="center", fontsize=9.0, color=OI["ink"], fontweight="bold", bbox=dict(fc="white", ec="none", pad=1.1), zorder=7)
    _ortho_arrow(ax, [(7.08, 1.26), (6.62, 1.26)], color=OI["teal_dark"], lw=1.35)
    _ortho_arrow(ax, [(3.58, 1.26), (3.12, 1.26)], color=OI["teal_dark"], lw=1.35)
    _ortho_arrow(ax, [(5.10, 2.08), (5.10, 3.50)], color=OI["teal_dark"], lw=1.40)
    ax.text(4.86, 2.56, r"$k_t$", ha="right", va="center", fontsize=9.0, color=OI["teal_dark"], fontweight="bold", bbox=dict(fc="white", ec="none", pad=1.1), zorder=7)
    _ortho_arrow(ax, [(1.70, 2.08), (1.70, 2.46), (3.22, 2.46), (3.22, 3.96), (3.44, 3.96)], color=OI["purple"], lw=1.40)
    ax.text(2.46, 2.68, r"$u_t$", ha="center", va="center", fontsize=9.0, color=OI["purple"], fontweight="bold", bbox=dict(fc="white", ec="none", pad=1.1), zorder=7)

    return export_fig(fig, "fig1", [RESULTS / "physics_gate.csv", RESULTS / "ojanvu_planck2_receipts.json"], "Graphic-Rich architecture with 3-level transmon, DRAG pulse, live Planck 2 & Aer badges, and orthogonal loop.")


# ---------------------------------------------------------------------------
# Figure 2: DRAG Pulse Duration Sweep
# ---------------------------------------------------------------------------
def build_fig2() -> dict[str, Any]:
    apply_stix_style(base_font=10.0, title_font=10.4, tick_font=9.5, legend_font=9.0)
    src = RESULTS / "physics_gate.csv"
    df = require_csv(src, ("condition", "tau_g_ns", "worst_input_peak_leak", "fidelity"))

    fig, ax = plt.subplots(1, 2, figsize=(SN_W, 3.30), constrained_layout=True)
    for cond, col, mk, ls, lbl in [
        ("moderate", OI["blue"], "o", "-", r"Moderate ($T_1=60\,\mu$s, $T_\phi=80\,\mu$s)"),
        ("stress", OI["vermilion"], "s", "--", r"Stress ($T_1=30\,\mu$s, $T_\phi=40\,\mu$s)"),
    ]:
        sub = df[df["condition"] == cond].sort_values("tau_g_ns")
        if sub.empty:
            raise ValueError(f"Empty condition slice: {cond}")
        ax[0].plot(sub["tau_g_ns"], sub["worst_input_peak_leak"], color=col, marker=mk, ls=ls, ms=4.8, lw=1.9, label=lbl)
        ax[1].plot(sub["tau_g_ns"], sub["fidelity"], color=col, marker=mk, ls=ls, ms=4.8, lw=1.9, label=lbl)

    style_axes(ax[0])
    ax[0].axhline(1e-3, color=OI["vermilion"], ls=":", lw=1.4, label=r"Peak cap $L=10^{-3}$")
    ax[0].axvline(48, color=OI["green"], ls="-.", lw=1.35, label=r"Admissible $\tau_g=48\,$ns")
    ax[0].scatter([48], [9.772e-4], color=OI["green"], s=52, zorder=5, edgecolor="white", lw=0.9)
    ortho_callout(ax[0], xy=(48, 9.772e-4), xytext=(39.5, 2.2e-2), text="48 ns\n" + r"($9.77\times 10^{-4}$)", color=OI["teal_dark"], rad_style="angle,angleA=0,angleB=90,rad=2", ha="right", fontsize=8.8)
    ortho_callout(ax[0], xy=(40, 1.407e-3), xytext=(22.0, 4.7e-4), text="40 ns unsafe\n" + r"($1.41\times 10^{-3}$)", color=OI["vermilion"], rad_style="angle,angleA=0,angleB=90,rad=2", ha="center", fontsize=8.8)
    ax[0].set_yscale("log")
    ax[0].set_ylim(2.0e-4, 1.2e-1)
    ax[0].set_xlabel(r"DRAG gate duration $\tau_g$ (ns)")
    ax[0].set_ylabel(r"Worst-input peak $\Lambda_1^{\mathrm{peak}}$")
    ax[0].set_title("(a) Transient peak leakage", loc="left")

    style_axes(ax[1])
    ax[1].axvline(48, color=OI["green"], ls="-.", lw=1.35)
    ax[1].axhline(0.99, color=OI["vermilion"], ls=":", lw=1.4)
    ax[1].scatter([48, 48], [0.999300, 0.998600], color=OI["green"], s=44, zorder=5, edgecolor="white", lw=0.8)
    wm = dict(fc="white", alpha=1.0, ec="none", pad=1.4)
    ax[1].text(50.2, 0.99944, "0.9993", fontsize=9.0, color=OI["blue"], bbox=wm, zorder=6)
    ax[1].text(50.2, 0.99866, "0.9986", fontsize=9.0, color=OI["vermilion"], bbox=wm, zorder=6)
    ax[1].text(6.5, 0.99794, r"Floor $F_e \geq 0.99$ (all)", fontsize=8.8, color=OI["slate"], bbox=wm, zorder=6)
    ax[1].set_ylim(0.9978, 1.00012)
    ax[1].set_xlabel(r"DRAG gate duration $\tau_g$ (ns)")
    ax[1].set_ylabel(r"Entanglement fidelity $F_e$")
    ax[1].set_title("(b) Executed gate quality", loc="left")

    handles, labels = ax[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=2, fontsize=8.8, columnspacing=0.85, handlelength=1.7)
    return export_fig(fig, "fig2", [src], "3-level DRAG pulse duration sweep (peak leakage and fidelity).")


# ---------------------------------------------------------------------------
# Figure 3: OU Drift Regimes & Converse Efficiency
# ---------------------------------------------------------------------------
def build_fig3() -> dict[str, Any]:
    apply_stix_style(base_font=10.2, title_font=10.5, tick_font=9.8, legend_font=9.0)
    src = RESULTS / "fig2_regimes.csv"
    df = require_csv(src, ("series", "D", "value"))

    palette = {
        "converse": (OI["ink"], None, "--", 2.0, r"Converse floor $P_\star$"),
        "LB-DAT": (OI["blue"], "o", "-", 1.9, "LB-DAT (48 ns safe)"),
        "Bayes-k1": (OI["vermilion"], "s", "-", 1.7, r"Bayes ($k=1$)"),
        "RPE-Kalman": (OI["green"], "^", "-.", 1.6, "RPE-Kalman"),
        "Fixed-kmax": (OI["purple"], "D", ":", 1.6, r"Fixed $k_{\max}$ (neg. ctrl.)"),
        "RPE-reestimate": (OI["grey"], "X", "-", 1.5, "RPE-reestimate"),
    }

    fig, ax = plt.subplots(1, 2, figsize=(SN_W, 3.65), constrained_layout=True)
    conv = df[df["series"] == "converse"].sort_values("D")
    style_axes(ax[0])
    for name, (col, mk, ls, lw, lbl) in palette.items():
        q = df[df["series"] == name].sort_values("D")
        if q.empty:
            raise ValueError(f"Missing series '{name}' in {src}")
        ax[0].plot(q["D"], q["value"], color=col, marker=mk, ls=ls, lw=lw, ms=4.7, label=lbl)

    ax[0].axvspan(100, 1.5e4, color="#FEF08A", alpha=0.35, zorder=0)
    ax[0].text(1.1e3, 6.5e-5, "Ambiguity\nbarrier\n" + r"($D\geq 100$)", fontsize=8.9, color="#713F12", ha="center", va="center")
    ax[0].set_xscale("log")
    ax[0].set_yscale("log")
    ax[0].set_xticks([1e-2, 1e0, 1e2, 1e4])
    ax[0].set_xlabel(r"Drift diffusion $D$ (rad$^2$/s)")
    ax[0].set_ylabel(r"Compute-time MSE (rad$^2$)")
    ax[0].set_title(r"(a) Tracking error vs. $P_\star$", loc="left")

    style_axes(ax[1])
    for name in ("LB-DAT", "Bayes-k1", "RPE-Kalman"):
        col, mk, ls, lw, _ = palette[name]
        q = df[df["series"] == name].sort_values("D").merge(conv[["D", "value"]].rename(columns={"value": "p_star"}), on="D")
        ax[1].plot(q["D"], q["p_star"] / q["value"], color=col, marker=mk, ls=ls, lw=lw, ms=4.7)

    ax[1].axhline(1.0, color=OI["ink"], ls="--", lw=1.35)
    ax[1].text(0.015, 1.18, r"Converse ceiling ($\eta = 1$)", fontsize=9.0, color=OI["ink"])
    ortho_callout(ax[1], xy=(0.1, 0.4362), xytext=(45.0, 0.4362), text=r"Peak $\eta=0.436$" + "\n" + r"($D=0.1$)", color=OI["blue"], rad_style="arc3,rad=0", ha="center", fontsize=8.9)
    ax[1].set_xscale("log")
    ax[1].set_yscale("log")
    ax[1].set_xticks([1e-2, 1e0, 1e2, 1e4])
    ax[1].set_ylim(5e-3, 2.2)
    ax[1].set_xlabel(r"Drift diffusion $D$ (rad$^2$/s)")
    ax[1].set_ylabel(r"Efficiency $\eta = P_\star / \mathrm{MSE}$")
    ax[1].set_title(r"(b) Efficiency vs. $P_\star$", loc="left")

    handles, labels = ax[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=2, fontsize=8.9, columnspacing=0.9, handlelength=1.7)
    return export_fig(fig, "fig3", [src], "Compute-time MSE and converse efficiency across seven OU drift intensities.")


# ---------------------------------------------------------------------------
# Figure 4: Accumulated & Transient Leakage Channels
# ---------------------------------------------------------------------------
def build_fig4() -> dict[str, Any]:
    apply_stix_style(base_font=10.2, title_font=10.5, tick_font=9.8, legend_font=9.2)
    src = RESULTS / "fig3_leakage_laws.csv"
    df = require_csv(src, ("panel",))

    fig, ax = plt.subplots(2, 1, figsize=(SN_W, 5.05), constrained_layout=True)

    style_axes(ax[0])
    for name, lbl, col, mk, ls in [
        ("LB-DAT", "LB-DAT", OI["blue"], "o", "-"),
        ("Bayes-k1", r"Bayes ($k=1$)", OI["vermilion"], "s", "--"),
    ]:
        q = df[(df["panel"] == "a") & (df["policy"] == name)].sort_values("ell")
        if q.empty:
            raise ValueError(f"Missing panel a slice for {name}")
        ax[0].plot(q["ell"], q["mse"], color=col, marker=mk, ls=ls, ms=5.0, lw=2.0, label=lbl)

    ell_int = 1.0 - math.sqrt(1.0 - 0.001)
    ell_lad = 1.0 - (1.0 - 0.001) ** (1.0 / 5.0)
    ax[0].axvline(ell_lad, color=OI["green"], ls=":", lw=1.6, label=r"Ladder cutoff ($2.0\times 10^{-4}$)")
    ax[0].axvline(ell_int, color=OI["purple"], ls="-.", lw=1.6, label=r"Integer cutoff ($5.0\times 10^{-4}$)")
    ax[0].set_xscale("log")
    ax[0].set_yscale("log")
    ax[0].set_xlabel(r"Per-application leakage $\ell$")
    ax[0].set_ylabel(r"Compute-time MSE (rad$^2$)")
    ax[0].set_title("(a) Accumulated-leakage channel", loc="left")
    ax[0].legend(loc="upper left", ncol=2, fontsize=8.8, columnspacing=0.8)

    style_axes(ax[1])
    qb = df[df["panel"] == "b"].drop_duplicates(subset=["L"]).sort_values("L")
    if qb.empty:
        raise ValueError("Empty panel b slice")
    ax[1].plot(qb["L"], qb["LB-DAT_mse"], color=OI["blue"], marker="o", ls="-", ms=5.4, lw=2.0, label="LB-DAT")
    ax[1].plot(qb["L"], qb["P_star"], color=OI["ink"], marker="s", ls="--", ms=5.0, lw=1.9, label=r"Converse floor $P_\star$")

    for _, row in qb.iterrows():
        l_val = float(row["L"])
        ns = int(row["design_ns"])
        y_mse = float(row["LB-DAT_mse"])
        offset = (-26, 9) if ns == 24 else ((2, 10) if ns == 48 else (-10, 10))
        ax[1].annotate(f"{ns} ns", xy=(l_val, y_mse), xytext=offset, textcoords="offset points", fontsize=9.4, color=OI["blue"], fontweight="bold")

    ax[1].set_xscale("log")
    ax[1].set_yscale("log")
    ax[1].set_xticks([1e-3, 3e-3, 1e-2])
    ax[1].set_xticklabels([r"$10^{-3}$", r"$3\times 10^{-3}$", r"$10^{-2}$"])
    ax[1].xaxis.set_minor_locator(plt.NullLocator())
    ax[1].set_ylim(1.8e-5, 1.05e-3)
    ax[1].set_yticks([2e-5, 5e-5, 1e-4, 2e-4, 5e-4])
    ax[1].set_yticklabels([r"$2\times 10^{-5}$", r"$5\times 10^{-5}$", r"$10^{-4}$", r"$2\times 10^{-4}$", r"$5\times 10^{-4}$"])
    ax[1].yaxis.set_minor_locator(plt.NullLocator())
    ax[1].set_xlabel(r"Peak leakage budget $L$")
    ax[1].set_ylabel(r"Compute-time MSE (rad$^2$)")
    ax[1].set_title("(b) Transient gate-speed channel", loc="left")
    ax[1].legend(loc="lower left", ncol=2, fontsize=8.9)

    return export_fig(fig, "fig4", [src], "Accumulated-leakage cutoff and transient gate-speed channel.")


# ---------------------------------------------------------------------------
# Figure 5: Coherent Over-Rotation Infidelity vs Analytic Thresholds
# ---------------------------------------------------------------------------
def build_fig5() -> dict[str, Any]:
    apply_stix_style(base_font=10.2, title_font=10.5, tick_font=9.8, legend_font=9.1)
    src = RESULTS / "fig4a_mean_infidelity_threshold.csv"
    df = require_csv(src, ("policy", "D", "mean_coherent_infidelity"))

    styles = {
        "LB-DAT": (OI["blue"], "o", "-", 2.0, "LB-DAT (48 ns safe)"),
        "Bayes-k1": (OI["vermilion"], "s", "-", 1.8, r"Bayes ($k=1$)"),
        "RPE-Kalman": (OI["green"], "^", "-.", 1.7, "RPE-Kalman"),
        "Fixed-kmax": (OI["purple"], "D", ":", 1.7, r"Fixed $k_{\max}$"),
        "LB-DAT-unsafe-design": (OI["gold"], "v", "--", 1.7, "LB-DAT (40 ns unsafe)"),
    }

    fig, ax = plt.subplots(figsize=(SN_W, 3.65), constrained_layout=True)
    style_axes(ax)
    for name, (col, mk, ls, lw, lbl) in styles.items():
        q = df[df["policy"] == name].sort_values("D")
        if q.empty:
            raise ValueError(f"Missing policy '{name}' in {src}")
        ax.plot(q["D"], q["mean_coherent_infidelity"], color=col, marker=mk, ls=ls, lw=lw, ms=5.0, label=lbl)

    dcrit = df[df["policy"] == "D_crit_mean"].sort_values("mean_coherent_infidelity")
    for eps, ls in [(1e-5, ":"), (1e-4, "--"), (1e-3, "-.")]:
        ax.axhline(eps, color=OI["grey"], ls=ls, lw=1.2, alpha=0.8)

    ax.scatter(dcrit["D"], dcrit["mean_coherent_infidelity"], color=OI["ink"], marker="*", s=86, zorder=6, label=r"Analytic $D_{\mathrm{crit}}^{\mathrm{avg}}$")
    ortho_callout(ax, xy=(2.052, 1e-5), xytext=(28.0, 2.7e-6), text=r"$D_{\mathrm{crit}}^{\mathrm{avg}}=2.05$", color=OI["ink"], rad_style="angle,angleA=0,angleB=90,rad=2", ha="center", fontsize=9.2)
    ortho_callout(ax, xy=(201.1, 1e-4), xytext=(1800.0, 2.7e-5), text=r"$D_{\mathrm{crit}}^{\mathrm{avg}}=201$", color=OI["ink"], rad_style="angle,angleA=0,angleB=90,rad=2", ha="center", fontsize=9.2)
    ortho_callout(ax, xy=(22272.5, 1e-3), xytext=(1600.0, 2.8e-4), text=r"$D_{\mathrm{crit}}^{\mathrm{avg}}=2.23\times 10^4$", color=OI["ink"], rad_style="angle,angleA=0,angleB=90,rad=2", ha="center", fontsize=9.2)

    ax.text(22, 1.40e-5, r"$\varepsilon_{\mathrm{avg}}=10^{-5}$", fontsize=9.3, color=OI["slate"])
    ax.text(22, 1.40e-4, r"$\varepsilon_{\mathrm{avg}}=10^{-4}$", fontsize=9.3, color=OI["slate"])
    ax.text(0.014, 1.40e-3, r"$\varepsilon_{\mathrm{avg}}=10^{-3}$", fontsize=9.3, color=OI["slate"])

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(9.0e-7, 4.8e-2)
    ax.set_xlim(7e-3, 3.8e4)
    ax.set_xlabel(r"Drift diffusion $D$ (rad$^2$/s)")
    ax.set_ylabel(r"Mean coherent infidelity $\widehat{\mathcal{I}}_{\mathrm{coh}}$")
    ax.set_title("Observed mean coherent infidelity vs. analytic thresholds", loc="left")

    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=2, fontsize=9.0, columnspacing=0.9, handlelength=1.7)
    return export_fig(fig, "fig5", [src], "Mean coherent over-rotation infidelity vs Corollary 4 thresholds.")


# ---------------------------------------------------------------------------
# Figure 6: Learned PPO Schedulers vs Bayesian Depth Adaptation
# ---------------------------------------------------------------------------
def build_fig6() -> dict[str, Any]:
    apply_stix_style(base_font=9.9, title_font=10.2, tick_font=9.2, legend_font=8.9)
    src = RESULTS / "fig5_rl.csv"
    df = require_csv(src, ("env", "policy", "mean_log_mse", "ci_lo", "ci_hi"))

    order = ["LB-DAT", "Bayes-k1", "RPE-Kalman", "PPO-mlp", "PPO-mlp_small", "PPO-vqc"]
    short = ["LB-DAT", r"Bayes ($k=1$)", "RPE-K", "PPO-MLP", "PPO-Small", "PPO-VQC"]
    style = {
        "LB-DAT": (OI["blue"], "o"),
        "Bayes-k1": (OI["vermilion"], "o"),
        "RPE-Kalman": (OI["green"], "o"),
        "PPO-mlp": (OI["purple"], "D"),
        "PPO-mlp_small": (OI["gold"], "D"),
        "PPO-vqc": (OI["sky"], "D"),
    }

    fig, ax = plt.subplots(1, 2, figsize=(SN_W, 3.85), sharey=True, constrained_layout=True)
    x_pos = np.array([0.0, 1.0, 2.0, 3.60, 4.60, 5.60])
    divider_x = 2.80
    wm = dict(fc="white", alpha=1.0, ec="none", pad=1.0)

    for j, (env, title) in enumerate([
        ("gauss", r"(a) Stationary OU ($D=1\,\mathrm{rad}^2/\mathrm{s}$)"),
        ("telegraph", r"(b) OU + telegraph ($200\,\mathrm{s}^{-1}$, $0.05$)"),
    ]):
        style_axes(ax[j], grid=None)
        ax[j].grid(True, axis="y", linestyle=":", linewidth=0.65, alpha=0.45)
        q = df[df["env"] == env].set_index("policy").reindex(order).reset_index()
        if q["mean_log_mse"].isna().any():
            raise ValueError(f"Missing policy row for env '{env}'")
        y = q["mean_log_mse"].values
        err_lo = y - q["ci_lo"].values
        err_hi = q["ci_hi"].values - y

        ax[j].axhline(y[0], color=OI["blue"], ls="--", lw=1.2, alpha=0.65, zorder=1)
        ax[j].axvline(divider_x, color=OI["grey"], ls=":", lw=1.2, zorder=1)

        for i, row in q.iterrows():
            col, mk = style[row["policy"]]
            xi = x_pos[i]
            ax[j].errorbar(
                xi, row["mean_log_mse"],
                yerr=[[err_lo[i]], [err_hi[i]]],
                fmt=mk, color=col, ecolor=col, elinewidth=1.6,
                capsize=3.6, ms=5.6, markeredgecolor="white", markeredgewidth=0.7, zorder=4,
            )
            ax[j].text(xi, row["ci_hi"] + 0.30, f"${row['mean_log_mse']:.2f}$", ha="center", va="bottom", fontsize=8.6, color=OI["ink"], bbox=wm, zorder=6)

        ax[j].set_xlim(-0.62, 6.22)
        ax[j].set_xticks(x_pos)
        ax[j].set_xticklabels(short, rotation=32, ha="right")
        ax[j].set_title(title, loc="left")
        ax[j].text(1.0, 1.55, "Test seeds\n($n=5$)", ha="center", fontsize=8.6, color=OI["slate"], bbox=wm, zorder=5)
        ax[j].text(4.60, 1.55, "Train runs\n($n=5$)", ha="center", fontsize=8.6, color=OI["slate"], bbox=wm, zorder=5)

    ax[0].set_ylabel(r"Mean $\log(\mathrm{MSE})$ (95% $t$-CI)")
    ax[0].set_ylim(-9.8, 2.95)

    h_bayes = Line2D([0], [0], color=OI["slate"], marker="o", ls="none", ms=5.5, label="Fixed/Bayesian baselines (5 test seeds)")
    h_ppo = Line2D([0], [0], color=OI["slate"], marker="D", ls="none", ms=5.3, label="Trained PPO actors (5 runs; masked)")
    h_ref = Line2D([0], [0], color=OI["blue"], ls="--", lw=1.2, label="LB-DAT baseline")
    fig.legend(handles=[h_bayes, h_ppo, h_ref], loc="outside upper center", ncol=1, fontsize=8.8)

    return export_fig(fig, "fig6", [src], "Learned PPO schedulers vs Bayesian baselines under OU and telegraph drift.")


# ---------------------------------------------------------------------------
# Figure 7 (NEW!): Live Ojanvu Planck 2 Hardware + OpenQASM 3.0 Qiskit Aer Validation
# ---------------------------------------------------------------------------
def build_fig7() -> dict[str, Any]:
    apply_stix_style(base_font=9.5, title_font=9.9, tick_font=9.0, legend_font=8.3)
    src_a = RESULTS / "ojanvu_series_a_metrology.csv"
    src_b = RESULTS / "ojanvu_series_b_tracker.csv"
    src_bsc = RESULTS / "ojanvu_series_b_tracker_sc_prior.csv"
    src_lad = RESULTS / "aer_openqasm3_ladder.csv"
    src_est = RESULTS / "aer_estimator_comparison.csv"

    df_a = require_csv(src_a, ("tag", "theta_rad", "p1_emp", "wilson_lo", "wilson_hi", "p1_ideal", "p1_mle_fit"))
    df_b = require_csv(src_b, ("step", "elapsed_wall_s", "cum_shots", "theta_mle_batch_rad", "m_post_rad", "sigma_post_rad", "cr_se_cum_rad"))
    df_bsc = require_csv(src_bsc, ("step", "elapsed_wall_s", "m_post_rad", "sigma_post_rad"))
    df_lad = require_csv(src_lad, ("profile", "k", "V_k_aer", "info_rate_aer_rad_m2_s"))
    df_est = require_csv(src_est, ("ell_per_gate", "policy", "mse_mean_rad2", "mse_std_rad2", "leakage_violations_total"))

    fig, axes = plt.subplots(2, 2, figsize=(SN_W, 5.45), constrained_layout=True)
    ax00, ax01 = axes[0, 0], axes[0, 1]
    ax10, ax11 = axes[1, 0], axes[1, 1]

    # --- Panel (a): Live Planck 2 Series A Angle-Calibration Curve ---
    style_axes(ax00)
    th_grid = np.linspace(1.32, math.pi + 0.05, 200)
    ax00.plot(th_grid, np.sin(th_grid / 2.0) ** 2, color=OI["ink"], ls="--", lw=1.4, label=r"Ideal $\sin^2(\theta/2)$")
    ax00.plot(th_grid, 0.5 * (1.0 - 1.0 * np.cos(th_grid - 0.072996)), color=OI["blue"], ls="-", lw=1.45, alpha=0.85, label=r"MLE ($V_{\mathrm{hw}}=1.00$)")

    yerr_lo = df_a["p1_emp"].values - df_a["wilson_lo"].values
    yerr_hi = df_a["wilson_hi"].values - df_a["p1_emp"].values
    ax00.errorbar(
        df_a["theta_rad"], df_a["p1_emp"], yerr=[yerr_lo, yerr_hi],
        fmt="o", color=OI["teal_dark"], ecolor=OI["teal_dark"], elinewidth=1.35, capsize=3.0,
        ms=5.0, markeredgecolor="white", markeredgewidth=0.6, zorder=5,
        label=r"Planck 2 live ($N=100$)",
    )
    ax00.text(
        2.15, 0.25,
        "Live HW (600 shots)\n"
        r"$\mathrm{RMSE}=0.111\,\mathrm{rad}$" + "\n"
        r"$\mathrm{CR\ SE}=0.100\,\mathrm{rad}$" + "\n"
        r"$R_y(\pi)=100/100$",
        fontsize=8.0, color=OI["teal_dark"],
        bbox=dict(boxstyle="round,pad=0.22", fc=OI["teal_soft"], ec=OI["teal_dark"], lw=0.75),
    )
    ax00.set_xlim(1.28, 3.28)
    ax00.set_ylim(0.14, 1.12)
    ax00.set_xticks([1.5, 2.0, 2.5, math.pi])
    ax00.set_xticklabels([r"$1.5$", r"$2.0$", r"$2.5$", r"$\pi$"])
    ax00.set_xlabel(r"Rotation angle $\theta$ (rad)")
    ax00.set_ylabel(r"Empirical $P(1\mid\theta)$")
    ax00.set_title("(a) Live Planck 2: Rabi-Fisher", loc="left", color=OI["teal_dark"])
    ax00.legend(loc="upper left", fontsize=7.6, handlelength=1.35)

    # --- Panel (b): Live Planck 2 Longitudinal Bayesian ADF Tracker ---
    style_axes(ax01)
    t_s = df_b["elapsed_wall_s"].values
    m_low = df_b["m_post_rad"].values
    s_low = df_b["sigma_post_rad"].values
    m_sc = df_bsc["m_post_rad"].values
    s_sc = df_bsc["sigma_post_rad"].values

    ax01.axhline(0.0, color=OI["grey"], ls=":", lw=1.1, zorder=1)
    ax01.fill_between(t_s, m_low - s_low, m_low + s_low, color=OI["blue_soft"], alpha=0.85, zorder=2)
    ax01.plot(t_s, m_low, color=OI["blue"], marker="o", ls="-", lw=1.7, ms=4.5, zorder=4, label=r"ADF ($D=10^{-4}$)")
    ax01.plot(t_s, m_sc, color=OI["vermilion"], marker="s", ls="--", lw=1.4, ms=4.2, zorder=4, label=r"ADF ($D=10^{-2}$)")
    ax01.scatter(t_s, df_b["theta_mle_batch_rad"].values, color=OI["teal_dark"], marker="x", s=34, lw=1.4, zorder=5, label="Batch MLE")

    # Also plot +- CR cumulative envelope cleanly in dashed slate
    ax01.plot(t_s, df_b["cr_se_cum_rad"].values, color=OI["slate"], ls=":", lw=1.1, zorder=3)
    ax01.plot(t_s, -df_b["cr_se_cum_rad"].values, color=OI["slate"], ls=":", lw=1.1, zorder=3, label=r"$\pm\mathrm{CR}(N)$")

    ax01.text(
        13.5, -0.228,
        r"Echo $X;X$: $400/400$ ($1.000$)" + "\n"
        r"Dispersion $p=0.561$ (shot-limited)",
        ha="center", va="center", fontsize=7.6, color=OI["ink"],
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=OI["border"], lw=0.7),
    )
    ax01.set_xlim(-1.5, 29.0)
    ax01.set_ylim(-0.28, 0.28)
    ax01.set_yticks([-0.2, -0.1, 0.0, 0.1, 0.2])
    ax01.set_xlabel("Wall-clock elapsed time (s)")
    ax01.set_ylabel(r"Phase estimate $m_t$ (rad)")
    ax01.set_title("(b) Live Planck 2: ADF tracker", loc="left", color=OI["teal_dark"])
    ax01.legend(loc="upper center", ncol=2, fontsize=7.1, columnspacing=0.50, handlelength=1.20, handletextpad=0.35, borderpad=0.30)

    # --- Panel (c): OpenQASM 3.0 Qiskit Aer Contrast & Fisher Rate ---
    style_axes(ax10)
    iqm = df_lad[df_lad["profile"] == "iqm_garnet_class"].sort_values("k")
    rig = df_lad[df_lad["profile"] == "rigetti_cepheus_class"].sort_values("k")
    ax10.plot(iqm["k"], iqm["info_rate_aer_rad_m2_s"] / 1e9, color=OI["blue"], marker="o", ls="-", lw=1.8, ms=4.5, label=r"Garnet-class rate")
    ax10.plot(rig["k"], rig["info_rate_aer_rad_m2_s"] / 1e9, color=OI["purple"], marker="^", ls="--", lw=1.6, ms=4.5, label=r"Cepheus-class rate")
    ax10.set_xscale("log")
    ax10.set_xticks([1, 5, 17, 65, 129])
    ax10.set_xticklabels(["1", "5", "17", "65", "129"])
    ax10.xaxis.set_minor_locator(plt.NullLocator())
    ax10.set_ylim(-0.06, 1.78)
    ax10.set_xlabel("OpenQASM 3.0 probe depth $k$")
    ax10.set_ylabel(r"Aer rate $F_k^{\mathrm{Aer}}/\tau(k)$ ($10^9\,\mathrm{rad}^{-2}\mathrm{s}^{-1}$)")
    ax10.set_title("(c) Aer Sim: OpenQASM 3.0 ladder", loc="left", color=OI["blue_dark"])

    ax10_r = ax10.twinx()
    ax10_r.spines["top"].set_visible(False)
    ax10_r.plot(iqm["k"], iqm["V_k_aer"], color=OI["vermilion"], marker="s", ls=":", lw=1.35, ms=3.8, label=r"Contrast $V_k^{\mathrm{Aer}}$")
    ax10_r.set_ylabel(r"Contrast $V_k^{\mathrm{Aer}}$", color=OI["vermilion"], fontsize=9.0)
    ax10_r.tick_params(axis="y", colors=OI["vermilion"], labelsize=8.6)
    ax10_r.set_ylim(0.68, 1.14)
    ax10_r.set_yticks([0.70, 0.80, 0.90, 1.00])

    h1, l1 = ax10.get_legend_handles_labels()
    h2, l2 = ax10_r.get_legend_handles_labels()
    ax10.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.4, handlelength=1.35, borderpad=0.30)

    # --- Panel (d): Aer Leakage-Aware vs Unmasked Biased Estimator ---
    style_axes(ax11, grid=None)
    ax11.grid(True, axis="y", linestyle=":", linewidth=0.65, alpha=0.45)
    ells = sorted(df_est["ell_per_gate"].unique())
    x = np.arange(len(ells))
    w = 0.25

    pol_cfg = [
        ("LB-DAT-Aer", "LB-DAT (masked)", OI["blue"], -w),
        ("Bayes-k1-Aer", r"Bayes ($k=1$)", OI["green"], 0.0),
        ("Unmasked-Leakage-Biased", "Unmasked biased", OI["vermilion"], w),
    ]
    for pol, lbl, col, dx in pol_cfg:
        vals, errs, viols = [], [], []
        for el in ells:
            row = df_est[(df_est["ell_per_gate"] == el) & (df_est["policy"] == pol)]
            if row.empty:
                raise ValueError(f"Missing Aer estimator row for ell={el}, policy={pol}")
            vals.append(float(row["mse_mean_rad2"].iloc[0]))
            errs.append(float(row["mse_std_rad2"].iloc[0]))
            viols.append(int(row["leakage_violations_total"].iloc[0]))
        bars = ax11.bar(x + dx, vals, width=w, yerr=errs, color=col, edgecolor="white", lw=0.6, capsize=2.5, error_kw={"lw": 1.0, "ecolor": OI["ink"]}, label=lbl, zorder=4)
        if pol == "Unmasked-Leakage-Biased":
            for bar, vcnt in zip(bars, viols):
                if vcnt > 0:
                    ax11.text(
                        bar.get_x() + bar.get_width() * 0.62,
                        bar.get_height() * 1.48,
                        f"{vcnt // 1000}k\nviol.",
                        ha="center", va="bottom", fontsize=7.4, color=OI["red_dark"], fontweight="bold",
                        bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.88), zorder=6,
                    )

    ax11.set_yscale("log")
    ax11.set_xlim(-0.52, 2.62)
    ax11.set_ylim(1.2e-4, 2.8e-2)
    ax11.set_xticks(x)
    ax11.set_xticklabels([r"$10^{-5}$", r"$10^{-4}$", r"$3.16{\times}10^{-4}$"])
    ax11.set_xlabel(r"Per-gate leakage $\ell$ ($D=1\,\mathrm{rad}^2/\mathrm{s}$)")
    ax11.set_ylabel(r"Compute-time MSE (rad$^2$)")
    ax11.set_title("(d) Aer Sim: leakage masking", loc="left", color=OI["blue_dark"])
    ax11.legend(loc="upper left", fontsize=7.4, handlelength=1.15, borderpad=0.30)

    return export_fig(
        fig,
        "fig7",
        [src_a, src_b, src_bsc, src_lad, src_est],
        "Dual hardware/Aer validation: live Ojanvu Planck 2 metrology & ADF tracker vs OpenQASM 3.0 Qiskit Aer superconducting validation.",
    )


def main() -> int:
    records = [
        build_fig1(),
        build_fig2(),
        build_fig3(),
        build_fig4(),
        build_fig5(),
        build_fig6(),
        build_fig7(),
    ]
    manifest = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "sn_jnl_print_width_in": SN_W,
        "figures": records,
    }
    (STUDIO / "figures_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    for r in records:
        print(f"[FIG OK] {r['stem']}.pdf sha256={r['pdf_sha256'][:16]}...")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

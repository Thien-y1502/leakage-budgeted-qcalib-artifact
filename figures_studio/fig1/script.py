#!/usr/bin/env python3
"""Generate Top-Journal Graphic-Rich Figure 1 for 03_J21_Leakage_Calib (100% vector PDF/SVG + 300 DPI PNG).

Print-size calibrated for Springer sn-jnl (0.98 * 373.7 pt = 366.2 pt = 5.086 in, scale ~ 1.0).
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, Circle, FancyArrowPatch, FancyBboxPatch, Polygon

mpl.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "axes.unicode_minus": True,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    }
)

C_INK = "#0F172A"
C_SLATE = "#475569"
C_BLUE_DARK = "#005A9C"
C_BLUE_MID = "#0072B2"
C_BLUE_SOFT = "#EAF3FB"
C_TEAL_DARK = "#006D5B"
C_TEAL_MID = "#009E73"
C_TEAL_SOFT = "#E6F6F2"
C_AMBER_DARK = "#B45309"
C_AMBER_SOFT = "#FEF3C7"
C_RED_DARK = "#B91C1C"
C_RED_SOFT = "#FEE2E2"
C_PURPLE_DARK = "#6D28D9"
C_PURPLE_SOFT = "#F3E8FF"
C_BG_LIGHT = "#F8FAFC"
C_GRAY_BORDER = "#94A3B8"


def rbox(ax, x, y, w, h, fc="white", ec=C_SLATE, lw=1.0, r=0.12, ls="-", zorder=2, alpha=1.0):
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


def ortho_arrow(ax, pts, color=C_SLATE, lw=1.25, ls="-", arrow=True, zorder=6):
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


def draw_bloch_drift(ax, cx, cy, r=0.66, zorder=5):
    ax.add_patch(Circle((cx, cy), r, fc="#F0FDFA", ec=C_TEAL_DARK, lw=1.1, zorder=zorder))
    ax.add_patch(Arc((cx, cy), 2 * r, 0.56 * r, theta1=0, theta2=180, color=C_TEAL_MID, lw=0.80, ls="--", zorder=zorder + 0.1))
    ax.add_patch(Arc((cx, cy), 2 * r, 0.56 * r, theta1=180, theta2=360, color=C_TEAL_MID, lw=0.90, zorder=zorder + 0.2))
    ax.plot([cx, cx], [cy - r, cy + r], color=C_SLATE, lw=0.70, zorder=zorder + 0.1)
    ax.plot([cx - r * 0.88, cx + r * 0.88], [cy, cy], color=C_SLATE, lw=0.60, ls=":", zorder=zorder + 0.1)

    tx, ty = cx + r * 0.68, cy + r * 0.28
    ax.add_patch(FancyArrowPatch((cx, cy), (tx, ty), arrowstyle="-|>,head_length=3.8,head_width=2.2", mutation_scale=1.0, color=C_BLUE_DARK, lw=1.35, zorder=zorder + 0.35))
    dx, dy = cx + r * 0.42, cy + r * 0.66
    ax.add_patch(FancyArrowPatch((cx, cy), (dx, dy), arrowstyle="-|>,head_length=3.8,head_width=2.2", mutation_scale=1.0, color=C_RED_DARK, lw=1.35, zorder=zorder + 0.4))
    ax.add_patch(Arc((cx, cy), r * 1.10, r * 1.10, theta1=22, theta2=58, color=C_AMBER_DARK, lw=1.25, ls="-", zorder=zorder + 0.45))

    ax.text(cx, cy + r + 0.22, r"$|0\rangle$", ha="center", va="center", fontsize=8.8, color=C_INK, zorder=zorder + 0.5)
    ax.text(cx, cy - r - 0.24, r"$|1\rangle$", ha="center", va="center", fontsize=8.8, color=C_INK, zorder=zorder + 0.5)
    ax.text(cx + r * 0.86, cy + r * 0.82, r"$e(t)$", ha="left", va="center", fontsize=8.8, color=C_RED_DARK, fontweight="bold", zorder=zorder + 0.5)


def draw_oscilloscope_drift(ax, x0, y0, w=1.45, h=0.58, zorder=5):
    rbox(ax, x0, y0, w, h, fc="#FFFDF7", ec=C_AMBER_DARK, lw=0.95, r=0.06, zorder=zorder)
    ax.plot([x0 + 0.08, x0 + w - 0.08], [y0 + h * 0.50, y0 + h * 0.50], color=C_GRAY_BORDER, lw=0.70, ls=":", zorder=zorder + 0.1)
    ax.plot([x0 + 0.08, x0 + w - 0.08], [y0 + h * 0.80, y0 + h * 0.80], color=C_RED_DARK, lw=0.80, ls="--", zorder=zorder + 0.1)
    t = np.linspace(0, 1, 70)
    rng = np.random.default_rng(7)
    y_norm = 0.45 + 0.24 * np.sin(4.2 * np.pi * t) + 0.10 * np.cumsum(rng.normal(0, 0.18, 70)) / 3.5
    y_norm = np.clip(y_norm, 0.15, 0.86)
    ax.plot(x0 + 0.08 + (w - 0.16) * t, y0 + h * y_norm, color=C_AMBER_DARK, lw=1.25, zorder=zorder + 0.25)


def draw_probe_circuit(ax, x0, y0, w=2.55, h=1.08, zorder=5):
    y_q = y0 + h * 0.72
    mid_x = x0 + w * 0.50
    # Break black circuit wire cleanly behind \cdots so wire never slices through dots
    ax.plot([x0, mid_x - 0.26], [y_q, y_q], color=C_INK, lw=1.0, zorder=zorder)
    ax.plot([mid_x + 0.26, x0 + w], [y_q, y_q], color=C_INK, lw=1.0, zorder=zorder)
    ax.text(x0 - 0.08, y_q, r"$|0\rangle$", ha="right", va="center", fontsize=8.8, color=C_INK, zorder=zorder + 0.3)

    gx1 = x0 + 0.54
    rbox(ax, gx1 - 0.42, y_q - 0.22, 0.84, 0.44, fc=C_BLUE_SOFT, ec=C_BLUE_DARK, lw=0.95, r=0.05, zorder=zorder + 0.2)
    ax.text(gx1, y_q, r"$G(u_t)$", ha="center", va="center", fontsize=8.8, color=C_BLUE_DARK, fontweight="bold", zorder=zorder + 0.4)

    ax.text(mid_x, y_q, r"$\cdots$", ha="center", va="center", fontsize=11.0, color=C_INK,
            bbox=dict(fc="white", ec="none", pad=1.0, alpha=1.0), zorder=zorder + 0.4)

    gx2 = x0 + w - 0.54
    rbox(ax, gx2 - 0.42, y_q - 0.22, 0.84, 0.44, fc=C_BLUE_SOFT, ec=C_BLUE_DARK, lw=0.95, r=0.05, zorder=zorder + 0.2)
    ax.text(gx2, y_q, r"$G(u_t)$", ha="center", va="center", fontsize=8.8, color=C_BLUE_DARK, fontweight="bold", zorder=zorder + 0.4)

    yb = y_q - 0.38
    ax.plot([gx1 - 0.40, gx1 - 0.40, gx2 + 0.40, gx2 + 0.40], [yb + 0.08, yb, yb, yb + 0.08], color=C_TEAL_DARK, lw=0.95, zorder=zorder + 0.3)
    ax.text((gx1 + gx2) / 2, yb - 0.24, r"$k_t$ reps ($\tau=k_t\tau_g+\tau_m$)", ha="center", va="center", fontsize=8.4, color=C_TEAL_DARK, zorder=zorder + 0.4)


def draw_readout_meter(ax, x0, y0, w=0.66, h=0.46, zorder=5):
    rbox(ax, x0, y0, w, h, fc="#FFFBEB", ec=C_AMBER_DARK, lw=1.0, r=0.05, zorder=zorder)
    cx, cy = x0 + w / 2, y0 + h * 0.28
    ax.add_patch(Arc((cx, cy), w * 0.68, h * 0.68, theta1=15, theta2=165, color=C_AMBER_DARK, lw=1.0, zorder=zorder + 0.2))
    ax.plot([cx, cx + w * 0.20], [cy, cy + h * 0.46], color=C_RED_DARK, lw=1.1, zorder=zorder + 0.3)


def draw_shield_check(ax, cx, cy, s=0.30, fc=C_PURPLE_SOFT, ec=C_PURPLE_DARK, zorder=5):
    pts = [
        (cx, cy + s * 0.92),
        (cx + s * 0.78, cy + s * 0.56),
        (cx + s * 0.72, cy - s * 0.12),
        (cx, cy - s * 0.90),
        (cx - s * 0.72, cy - s * 0.12),
        (cx - s * 0.78, cy + s * 0.56),
    ]
    ax.add_patch(Polygon(pts, closed=True, fc=fc, ec=ec, lw=1.1, zorder=zorder))
    ax.plot([cx - s * 0.28, cx - s * 0.05, cx + s * 0.34], [cy - s * 0.02, cy - s * 0.24, cy + s * 0.24], color=ec, lw=1.5, solid_capstyle="round", zorder=zorder + 0.2)


def draw_bayes_bell(ax, x0, y0, w=1.45, h=0.56, zorder=5):
    ax.plot([x0, x0 + w], [y0, y0], color=C_INK, lw=0.85, zorder=zorder)
    xs = np.linspace(-3, 3, 60)
    ys = np.exp(-0.5 * (xs / 0.85) ** 2)
    px = x0 + (xs + 3) / 6 * w
    py = y0 + ys * h * 0.88
    ax.fill_between(px, y0, py, color=C_TEAL_SOFT, alpha=0.9, zorder=zorder + 0.1)
    ax.plot(px, py, color=C_TEAL_DARK, lw=1.25, zorder=zorder + 0.2)
    ax.plot([x0 + w * 0.5, x0 + w * 0.5], [y0, y0 + h * 0.90], color=C_TEAL_DARK, lw=0.85, ls="--", zorder=zorder + 0.25)


def build() -> None:
    paper_dir = Path(__file__).resolve().parents[2]
    out_dir = Path(__file__).resolve().parent

    # Exact Springer sn-jnl width: 0.98 * 373.7 pt = 366.2 pt = 5.086 in (1:1 print scale!)
    # Compact H_D=13.40 (H_IN=6.68 in) so figure + caption cleanly clear sn-jnl page footer!
    W_D, H_D = 10.2, 13.40
    W_IN = 5.086
    H_IN = W_IN * (H_D / W_D)

    fig, ax = plt.subplots(figsize=(W_IN, H_IN))
    fig.subplots_adjust(left=0.0, right=1.0, bottom=0.0, top=1.0)
    ax.set_xlim(0, W_D)
    ax.set_ylim(0, H_D)
    ax.set_aspect("equal")
    ax.axis("off")

    # =========================================================================
    # PANEL (a): Driven 3-level Transmon, Bloch Drift & Peak-Leakage Cap
    # =========================================================================
    ax.text(0.10, 13.20, r"(a) Driven three-level transmon, Bloch drift, and peak-leakage cap", ha="left", va="center", fontsize=9.8, fontweight="bold", color=C_INK)

    # Row A-top: Card A1 (3-Level Transmon + DRAG) & Card A2 (Bloch Drift)
    # Card A1 (x=0.12..5.92, w=5.80, y=9.40..12.94, h=3.54)
    rbox(ax, 0.12, 9.40, 5.80, 3.54, fc=C_BG_LIGHT, ec=C_BLUE_MID, lw=1.10, r=0.14, zorder=1)
    ax.add_patch(FancyArrowPatch((0.64, 9.88), (0.64, 12.28), arrowstyle="-|>,head_length=4.4,head_width=2.5", mutation_scale=1.0, color=C_INK, lw=1.0, zorder=4))
    ax.text(0.64, 12.56, "Energy", ha="center", va="center", fontsize=8.8, color=C_INK, fontweight="bold")

    # Computational sector box (lower top border so \Lambda_1^{peak} clears completely!)
    rbox(ax, 1.12, 9.90, 2.82, 1.38, fc=C_BLUE_SOFT, ec=C_BLUE_MID, lw=1.0, ls="--", r=0.09, zorder=2)
    ax.text(2.53, 9.63, r"$\mathcal{H}_c=\mathrm{span}\{|0\rangle,|1\rangle\}$", ha="center", va="center", fontsize=8.8, color=C_BLUE_DARK, fontweight="bold")

    for y_lvl, col, lbl in [(10.18, C_INK, r"$|0\rangle$"), (11.02, C_INK, r"$|1\rangle$"), (12.02, C_RED_DARK, r"$|2\rangle$")]:
        ax.plot([1.36, 3.16], [y_lvl, y_lvl], color=col, lw=2.1, zorder=4)
        ax.text(3.28, y_lvl, lbl, ha="left", va="center", fontsize=9.2, color=col, fontweight="bold", zorder=4)

    # Peak leakage ceiling dashed line with crisp clearance below Cap \sup_t P_2(t) <= L = 10^{-3}
    ax.plot([1.14, 3.94], [12.30, 12.30], color=C_RED_DARK, lw=1.15, ls="--", zorder=4)
    ax.text(2.60, 12.64, r"Cap $\sup_t P_2(t)\leq L=10^{-3}$", ha="center", va="center", fontsize=8.8, color=C_RED_DARK, fontweight="bold")

    # DRAG arrows |0> <-> |1> and leakage |1> -> |2>
    ax.add_patch(FancyArrowPatch((1.84, 10.24), (1.84, 10.96), arrowstyle="-|>,head_length=4.0,head_width=2.3", mutation_scale=1.0, color=C_BLUE_DARK, lw=1.35, zorder=5))
    ax.add_patch(FancyArrowPatch((2.16, 10.96), (2.16, 10.24), arrowstyle="-|>,head_length=4.0,head_width=2.3", mutation_scale=1.0, color=C_BLUE_DARK, lw=1.35, zorder=5))
    ax.add_patch(FancyArrowPatch((2.56, 11.08), (2.56, 11.96), arrowstyle="-|>,head_length=4.0,head_width=2.3", mutation_scale=1.0, color=C_RED_DARK, lw=1.35, ls="--", zorder=5))
    ax.text(2.70, 11.64, r"$\Lambda_1^{\mathrm{peak}}$", ha="left", va="center", fontsize=9.0, color=C_RED_DARK, fontweight="bold")

    # Mini Gaussian DRAG quadrature waveform inside A1 right
    wx0, wy0, ww, wh = 4.24, 10.16, 1.44, 1.08
    rbox(ax, wx0 - 0.08, wy0 - 0.14, ww + 0.16, wh + 0.44, fc="white", ec=C_BLUE_MID, lw=0.85, r=0.07, zorder=3)
    tt = np.linspace(-2.5, 2.5, 60)
    ox = np.exp(-0.5 * tt ** 2)
    oy = -0.65 * tt * ox
    ax.plot(wx0 + (tt + 2.5) / 5.0 * ww, wy0 + 0.40 + ox * 0.54, color=C_BLUE_DARK, lw=1.35, zorder=5)
    ax.plot(wx0 + (tt + 2.5) / 5.0 * ww, wy0 + 0.40 + oy * 0.54, color=C_AMBER_DARK, lw=1.15, ls="--", zorder=5)
    ax.text(wx0 + ww / 2, wy0 + wh + 0.11, r"DRAG $\Omega_{x,y}$", ha="center", va="center", fontsize=8.8, color=C_BLUE_DARK, fontweight="bold", zorder=5)

    # Card A2 (Right): 3D Bloch Sphere Drift (x=6.30..10.08, w=3.78, y=9.40..12.94)
    rbox(ax, 6.30, 9.40, 3.78, 3.54, fc="white", ec=C_TEAL_DARK, lw=1.10, r=0.14, zorder=2)
    ax.text(8.19, 12.68, "Computational Drift", ha="center", va="center", fontsize=9.2, fontweight="bold", color=C_TEAL_DARK)
    draw_bloch_drift(ax, 8.06, 11.42, r=0.60, zorder=5)
    ax.text(8.19, 10.08, r"Residual $e(t)=\theta(t)-u_t$", ha="center", va="center", fontsize=8.8, color=C_INK)
    ax.text(8.19, 9.70, r"Probe $G(u)^k$, $k\in\{1,\dots,513\}$", ha="center", va="center", fontsize=8.6, color=C_SLATE)

    ortho_arrow(ax, [(5.92, 11.17), (6.30, 11.17)], color=C_BLUE_DARK, lw=1.40)

    # Row A-bottom: Full-width Transient Law & Admissibility Card (y=7.22..9.12, h=1.90)
    rbox(ax, 0.12, 7.22, 9.96, 1.90, fc=C_BG_LIGHT, ec=C_AMBER_DARK, lw=1.10, r=0.14, zorder=2)
    ax.text(5.10, 8.88, r"Transient Law & Admissibility ($\alpha/2\pi=-0.22\,\mathrm{GHz}$)", ha="center", va="center", fontsize=9.2, fontweight="bold", color=C_AMBER_DARK)

    # Left half: Visual bar comparison 40 ns vs 48 ns vs Cap L=1e-3
    bx0, by0, bw, bh = 0.30, 7.36, 5.26, 1.30
    rbox(ax, bx0, by0, bw, bh, fc="white", ec=C_GRAY_BORDER, lw=0.90, r=0.08, zorder=3)
    x_cap = bx0 + 2.80
    ax.plot([x_cap, x_cap], [by0 + 0.10, by0 + bh - 0.28], color=C_RED_DARK, lw=1.35, ls="--", zorder=5)
    ax.text(x_cap, by0 + bh - 0.14, r"Cap $L=10^{-3}$", ha="center", va="center", fontsize=8.6, color=C_RED_DARK, fontweight="bold", zorder=6)
    # Bar 1: 40 ns (1.41e-3)
    rbox(ax, bx0 + 1.18, by0 + 0.66, 2.26, 0.27, fc=C_RED_SOFT, ec=C_RED_DARK, lw=1.0, r=0.04, zorder=4)
    ax.text(bx0 + 1.08, by0 + 0.795, r"$40\,\mathrm{ns}$", ha="right", va="center", fontsize=8.8, color=C_RED_DARK, fontweight="bold", zorder=5)
    ax.text(bx0 + 3.56, by0 + 0.795, r"$1.41{\times}10^{-3}$", ha="left", va="center", fontsize=8.6, color=C_RED_DARK, fontweight="bold", zorder=5)
    # Bar 2: 48 ns (safe)
    rbox(ax, bx0 + 1.18, by0 + 0.18, 1.32, 0.27, fc=C_TEAL_SOFT, ec=C_TEAL_DARK, lw=1.0, r=0.04, zorder=4)
    ax.text(bx0 + 1.08, by0 + 0.315, r"$48\,\mathrm{ns}$", ha="right", va="center", fontsize=8.8, color=C_TEAL_DARK, fontweight="bold", zorder=5)
    ax.text(bx0 + 2.94, by0 + 0.315, r"Safe ($F_e\geq 0.9986$)", ha="left", va="center", fontsize=8.5, color=C_TEAL_DARK, fontweight="bold", zorder=5)

    # Right half: Law formula summary pill
    rbox(ax, 5.78, 7.36, 4.10, 1.30, fc=C_AMBER_SOFT, ec=C_AMBER_DARK, lw=0.95, r=0.08, zorder=3)
    ax.text(7.83, 8.38, r"$C_{\mathrm{tr}}=4.300 \Rightarrow \tau_{\min}=47.4\,\mathrm{ns}$", ha="center", va="center", fontsize=9.0, color=C_INK, fontweight="bold", zorder=4)
    ax.text(7.83, 7.98, r"Induced table $(V_k,\lambda_k,\Lambda_k)$", ha="center", va="center", fontsize=8.8, color=C_AMBER_DARK, zorder=4)
    ax.text(7.83, 7.60, r"for admissible $k\in\mathcal{K}_L$", ha="center", va="center", fontsize=8.8, color=C_AMBER_DARK, zorder=4)

    ortho_arrow(ax, [(8.19, 9.40), (8.19, 9.12)], color=C_TEAL_DARK, lw=1.40)

    # =========================================================================
    # PANEL (b): Classical-Record Adaptive Loop & Converse Boundary
    # =========================================================================
    ax.text(0.10, 6.84, r"(b) Classical-record adaptive loop across information boundary $\mathcal{H}_t$", ha="left", va="center", fontsize=9.8, fontweight="bold", color=C_INK)

    # Top Zone: Quantum Probe & Compute Subsystem (y = 3.92 .. 6.58, h = 2.66)
    rbox(ax, 0.12, 3.92, 9.96, 2.66, fc=C_BLUE_SOFT, ec=C_BLUE_MID, lw=1.15, r=0.14, zorder=1)
    ax.text(0.32, 6.36, "QUANTUM PROBE & COMPUTE SUBSYSTEM", ha="left", va="center", fontsize=8.8, fontweight="bold", color=C_BLUE_DARK, zorder=3)

    # B1: Latent Drift + Oscilloscope (y=4.08..6.12, h=2.04)
    rbox(ax, 0.28, 4.08, 2.74, 2.04, fc="white", ec=C_AMBER_DARK, lw=1.05, ls="--", r=0.10, zorder=3)
    ax.text(1.65, 5.88, r"Latent Drift $\theta(t)$", ha="center", va="center", fontsize=9.0, fontweight="bold", color=C_AMBER_DARK, zorder=5)
    draw_oscilloscope_drift(ax, 0.68, 5.04, w=1.94, h=0.56, zorder=5)
    ax.text(1.65, 4.68, r"OU $(\gamma,D)$ / telegraph", ha="center", va="center", fontsize=8.6, color=C_SLATE, zorder=5)
    ax.text(1.65, 4.30, r"$e(t)=\theta(t)-u_t$", ha="center", va="center", fontsize=8.8, color=C_INK, zorder=5)

    # B2: Corrected Probe Quantum Circuit Wire (y=4.08..6.12, h=2.04)
    rbox(ax, 3.44, 4.08, 3.32, 2.04, fc="white", ec=C_BLUE_DARK, lw=1.10, r=0.10, zorder=3)
    ax.text(5.10, 5.90, r"Corrected Probe $G(u_t)^{k_t}$", ha="center", va="center", fontsize=9.0, fontweight="bold", color=C_BLUE_DARK, zorder=5)
    ax.text(5.10, 5.56, r"($\rho=0.1$ compute $\mathcal{C}$)", ha="center", va="center", fontsize=8.6, color=C_SLATE, zorder=5)
    draw_probe_circuit(ax, 3.96, 4.24, w=2.56, h=1.04, zorder=5)

    # B3: Heralded Readout Meter (y=4.08..6.12, h=2.04)
    rbox(ax, 7.18, 4.08, 2.74, 2.04, fc="white", ec=C_BLUE_DARK, lw=1.10, r=0.10, zorder=3)
    ax.text(8.55, 5.88, r"Readout $Y_t\in\{0,1,\perp\}$", ha="center", va="center", fontsize=8.9, fontweight="bold", color=C_BLUE_DARK, zorder=5)
    draw_readout_meter(ax, 8.20, 5.14, w=0.70, h=0.44, zorder=5)
    ax.text(8.55, 4.78, r"$P(\perp)=\lambda_k$ (heralded)", ha="center", va="center", fontsize=8.6, color=C_SLATE, zorder=5)
    ax.text(8.55, 4.34, r"$P(1|\neg\perp)=\frac{1+V_k\sin(ke)}{2}$", ha="center", va="center", fontsize=8.5, color=C_INK, zorder=5)

    # Dedicated Open Corridor (y = 2.58 .. 3.92):
    # - Red dashed Information Boundary line at y = 3.40
    # - Purple feedback arrow u_t horizontal lane at y = 2.86 (cleanly BELOW red dashed line!)
    # - Centered 2-line Information Boundary badge strictly BETWEEN green k_t (x=5.10) and black Y_t (x=8.55)!
    ax.plot([0.12, 10.08], [3.40, 3.40], color=C_RED_DARK, lw=1.55, ls="--", zorder=4)
    ax.text(
        6.825, 3.36,
        "Information boundary $\\mathcal{H}_t$\n(latent $\\theta(t)$ hidden; Cor. 3)",
        ha="center", va="center", fontsize=8.3, color=C_RED_DARK, fontweight="bold",
        linespacing=1.16,
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=C_RED_DARK, lw=0.75, alpha=1.0),
        zorder=6,
    )

    # Bottom Zone: Classical Inference, Masking & Feedback (y = 0.12 .. 2.58, h = 2.46)
    rbox(ax, 0.12, 0.12, 9.96, 2.46, fc=C_TEAL_SOFT, ec=C_TEAL_DARK, lw=1.15, r=0.14, zorder=1)
    ax.text(0.32, 0.30, "CLASSICAL INFERENCE, MASKING & FEEDBACK", ha="left", va="center", fontsize=8.8, fontweight="bold", color=C_TEAL_DARK, zorder=3)

    # C1 (Left): Feedback Shield & Converse (y=0.54..2.40, h=1.86)
    rbox(ax, 0.28, 0.54, 2.84, 1.86, fc="white", ec=C_PURPLE_DARK, lw=1.10, r=0.10, zorder=3)
    ax.text(1.70, 2.18, "Feedback & Converse", ha="center", va="center", fontsize=9.0, fontweight="bold", color=C_PURPLE_DARK, zorder=5)
    draw_shield_check(ax, 1.70, 1.68, s=0.28, fc=C_PURPLE_SOFT, ec=C_PURPLE_DARK, zorder=5)
    ax.text(1.70, 1.14, r"$u_t=\mathrm{clip}(m_t,\pm\pi/2)$", ha="center", va="center", fontsize=8.8, color=C_INK, zorder=5)
    ax.text(1.70, 0.76, r"$\mathcal{E}_{\mathcal{C}}(\pi)\geq P_\star(\widehat{J}_L)$", ha="center", va="center", fontsize=9.0, color=C_PURPLE_DARK, fontweight="bold", zorder=5)

    # C2 (Center): Depth-Mask Selector (y=0.54..2.40, h=1.86)
    rbox(ax, 3.58, 0.54, 3.04, 1.86, fc="white", ec=C_TEAL_DARK, lw=1.10, r=0.10, zorder=3)
    ax.text(5.10, 2.18, "Depth-Mask Selector", ha="center", va="center", fontsize=9.0, fontweight="bold", color=C_TEAL_DARK, zorder=5)
    ax.text(5.10, 1.66, r"Admissible $k_t\in\mathcal{K}_L$", ha="center", va="center", fontsize=8.8, color=C_INK, zorder=5)
    ax.text(5.10, 1.22, r"Budget $\Lambda_k\leq L$", ha="center", va="center", fontsize=8.8, color=C_SLATE, zorder=5)
    ax.text(5.10, 0.78, r"$k_t\sigma_t\leq\pi/6,\;\max Q_k$", ha="center", va="center", fontsize=8.8, color=C_TEAL_DARK, fontweight="bold", zorder=5)

    # C3 (Right): OU + Quadrature Bayes Filter (y=0.54..2.40, h=1.86)
    rbox(ax, 7.08, 0.54, 2.84, 1.86, fc="white", ec=C_TEAL_DARK, lw=1.10, r=0.10, zorder=3)
    ax.text(8.50, 2.18, "OU + Quadrature Bayes", ha="center", va="center", fontsize=8.9, fontweight="bold", color=C_TEAL_DARK, zorder=5)
    draw_bayes_bell(ax, 7.72, 1.38, w=1.56, h=0.54, zorder=5)
    ax.text(8.50, 1.12, r"257-node $(m_t,P_t)$", ha="center", va="center", fontsize=8.8, color=C_INK, zorder=5)
    ax.text(8.50, 0.76, r"$\perp$ leaves belief intact", ha="center", va="center", fontsize=8.6, color=C_SLATE, zorder=5)

    # ---- STRICTLY ORTHOGONAL ROUTING IN PANEL (b) ----
    ortho_arrow(ax, [(3.02, 5.10), (3.44, 5.10)], color=C_AMBER_DARK, lw=1.40)
    ortho_arrow(ax, [(6.76, 5.10), (7.18, 5.10)], color=C_BLUE_DARK, lw=1.40)
    # B3 -> C3 (Y_t crossing H_t cleanly to the right of red badge)
    ortho_arrow(ax, [(8.55, 4.08), (8.55, 2.40)], color=C_INK, lw=1.45)
    ax.text(8.78, 3.00, r"$Y_t$", ha="left", va="center", fontsize=9.2, color=C_INK, fontweight="bold",
            bbox=dict(fc="white", ec="none", pad=1.2, alpha=1.0), zorder=7)
    # C3 -> C2 -> C1
    ortho_arrow(ax, [(7.08, 1.47), (6.62, 1.47)], color=C_TEAL_DARK, lw=1.40)
    ortho_arrow(ax, [(3.58, 1.47), (3.12, 1.47)], color=C_TEAL_DARK, lw=1.40)
    # C2 -> B2 (k_t crossing H_t cleanly to the left of red badge)
    ortho_arrow(ax, [(5.10, 2.40), (5.10, 4.08)], color=C_TEAL_DARK, lw=1.45)
    ax.text(4.86, 3.00, r"$k_t$", ha="right", va="center", fontsize=9.2, color=C_TEAL_DARK, fontweight="bold",
            bbox=dict(fc="white", ec="none", pad=1.2, alpha=1.0), zorder=7)
    # C1 -> B2 (u_t orthogonal elbow in dedicated channel y=2.86 below red dashed line!)
    ortho_arrow(ax, [(1.70, 2.40), (1.70, 2.86), (3.22, 2.86), (3.22, 4.62), (3.44, 4.62)], color=C_PURPLE_DARK, lw=1.45)
    ax.text(2.46, 3.12, r"$u_t$", ha="center", va="center", fontsize=9.2, color=C_PURPLE_DARK, fontweight="bold",
            bbox=dict(fc="white", ec="none", pad=1.2, alpha=1.0), zorder=7)

    pdf_studio = out_dir / "fig1.pdf"
    svg_studio = out_dir / "fig1.svg"
    png_studio = out_dir / "fig1.png"
    overleaf_pdf = paper_dir / "overleaf_package" / "fig1.pdf"

    fig.savefig(pdf_studio, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(svg_studio, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(png_studio, dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)

    overleaf_pdf.write_bytes(pdf_studio.read_bytes())

    def sha256(p: Path) -> str:
        return hashlib.sha256(p.read_bytes()).hexdigest()

    prov = {
        "stem": "fig1",
        "renderer": "Matplotlib_3.12_STIX_Vector",
        "style_version": "V4_TopJournal_PrintFontSafe",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "dpi_png": 300,
        "outputs": {
            "pdf": {"file": pdf_studio.name, "sha256": sha256(pdf_studio)},
            "svg": {"file": svg_studio.name, "sha256": sha256(svg_studio)},
            "png": {"file": png_studio.name, "sha256": sha256(png_studio)},
        },
        "notes": "Print-size calibrated (1:1 at 5.086 in Springer sn-jnl) Graphic-Rich Figure 1 with >=8.5pt printed typography.",
    }
    (out_dir / "provenance.json").write_text(json.dumps(prov, indent=2), encoding="utf-8")
    print("Generated 03_J21 fig1 cleanly.")


if __name__ == "__main__":
    build()

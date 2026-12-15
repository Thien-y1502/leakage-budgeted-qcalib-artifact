#!/usr/bin/env python3
"""Figure Redesign Engineer F3 — Publication-Grade Pure-Vector Generator for 5 Quantum Papers.

Targets inside D:\\AI_WORK\\Fix_paper\\MORNING_HANDOFF_23_FIRM_Q1\\01_OVERLEAF_FLAT_FOLDERS\\:
  1. 09_Structured_Bilinear_Quantum_Operator_Learning/fig1_sbqo_architecture.pdf (5.20 x 4.90 in)
  2. 06_Leakage-budgeted_calibration_P_2/fig1.pdf                                (5.20 x 4.65 in)
  3. 03_Observable_Lower_Bounds_and_CPTP/fig1.pdf                                (7.16 x 3.55 in)
  4. 10_Selective_quantum_state-space_network/fig3_dynamic_noise.pdf             (5.95 x 5.90 in, imgs=0)
  5. 11_Logical_certification_from_syndrome_data/figure_05.pdf                   (6.55 x 7.30 in, imgs=0)
     11_Logical_certification_from_syndrome_data/figure_07.pdf                   (6.95 x 7.42 in, imgs=0)
     11_Logical_certification_from_syndrome_data/figure_08.pdf                   (6.35 x 6.50 in, imgs=0)

Standards enforced:
  - Clean Scientific Process-Flow & Time-Evolution Standard (0 AI mini-icons, 0 noisy pill badges)
  - 100% pure vector PDF (imgs = 0 on every figure; vector Rectangle tiles & vector colorbars)
  - Exact 1.0x print width, Type-42 TrueType fonts, orthogonal routing, colorblind-safe palette
  - Fail-closed data loading directly from verified frozen CSV/JSON files (zero silent defaults)
  - Strict IP firewall on #09 (Bilinear Quantum) and #10 (Q-S3N): zero private internal class/module names
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

FLAT_ROOT = Path(r"D:\AI_WORK\Fix_paper\MORNING_HANDOFF_23_FIRM_Q1\01_OVERLEAF_FLAT_FOLDERS")

# Approved Clean Pilot Palette (from build_pilot_figures.py)
C = {
    "ink": "#1A1F2B",
    "slate": "#475569",
    "muted": "#94A3B8",
    "grid": "#E2E8F0",
    "navy": "#1D4E89",
    "navy_lt": "#EDF4FA",
    "teal": "#1B7A68",
    "teal_lt": "#ECF7F4",
    "brick": "#B84336",
    "brick_lt": "#FCEFEC",
    "amber": "#B4690E",
    "amber_lt": "#FEF6EB",
    "gray_bg": "#F8FAFC",
}


def set_serif_pilot_rc() -> None:
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 9.5,
        "axes.titlesize": 9.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.edgecolor": "#334155",
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def box(ax, x: float, y: float, w: float, h: float, fc: str = "white", ec: str = C["ink"],
        lw: float = 0.85, ls: str = "-", r: float = 0.04, z: int = 3):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z,
    )
    ax.add_patch(p)
    return p


def arrow(ax, p1: tuple[float, float], p2: tuple[float, float], color: str = C["ink"],
          lw: float = 1.0, ls: str = "-", z: int = 5, both: bool = False):
    style = "<|-|>,head_length=4.5,head_width=2.4" if both else "-|>,head_length=4.5,head_width=2.4"
    a = FancyArrowPatch(
        p1, p2, arrowstyle=style,
        color=color, lw=lw, linestyle=ls, shrinkA=0, shrinkB=0,
        mutation_scale=1.0, zorder=z,
    )
    ax.add_patch(a)
    return a


def ortho(ax, pts: list[tuple[float, float]], color: str = C["ink"], lw: float = 1.0, ls: str = "-", z: int = 5):
    if len(pts) > 2:
        ax.plot([p[0] for p in pts[:-1]], [p[1] for p in pts[:-1]], color=color, lw=lw, ls=ls, zorder=z)
    arrow(ax, pts[-2], pts[-1], color=color, lw=lw, ls=ls, z=z)


def draw_vector_colorbar_h(cax, cmap, norm, vmin: float, vmax: float, ticks: list[float],
                           n_steps: int = 200, tick_pos: str = "bottom",
                           tick_fs: float = 8.8, tick_pad: float = 2.0,
                           label: str | None = None, label_fs: float = 9.4, label_pad: float = 2.5):
    """Draw a 100% pure-vector glass-smooth horizontal colorbar using overlapping Rectangle patches (imgs = 0)."""
    xs = np.linspace(vmin, vmax, n_steps + 1)
    dx = (vmax - vmin) / n_steps
    for k in range(n_steps):
        mid = 0.5 * (xs[k] + xs[k + 1])
        col = cmap(norm(mid))
        w_patch = dx * 1.18 if k < n_steps - 1 else dx
        cax.add_patch(Rectangle(
            (xs[k], 0.0), w_patch, 1.0,
            facecolor=col, edgecolor="none", linewidth=0.0, zorder=1,
        ))
    cax.set_xlim(vmin, vmax)
    cax.set_ylim(0.0, 1.0)
    cax.set_yticks([])
    cax.set_xticks(ticks)
    cax.xaxis.set_ticks_position(tick_pos)
    cax.tick_params(axis="x", labelsize=tick_fs, length=2.5, width=0.75, pad=tick_pad)
    for sp in cax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.75)
        sp.set_edgecolor("#1E293B")
    if label:
        cax.set_xlabel(label, fontsize=label_fs, labelpad=label_pad)


# =============================================================================
# 1. PAPER #09 (SBQO): fig1_sbqo_architecture.pdf (5.20 x 4.90 in, sn-jnl)
#    ZERO AI badges, ZERO clipart mini-icons, ZERO private class names
# =============================================================================
def build_09_fig1() -> Path:
    set_serif_pilot_rc()
    W, H = 5.20, 4.90
    fig = plt.figure(figsize=(W, H), facecolor="white")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    # ---- TOP BAND: Mode A (y = 2.60 .. 4.84) ----
    box(ax, 0.06, 2.60, 5.08, 2.24, fc=C["navy_lt"], ec=C["navy"], lw=0.95, r=0.05, z=1)
    ax.text(0.16, 4.71, "(a) Mode A: Quantum-Native Multi-Copy Operator Learning (A1–A5)",
            ha="left", va="center", fontsize=8.6, fontweight="bold", color=C["navy"])

    # Row 1: 3-stage left-to-right flow (y = 3.74 .. 4.56)
    y1, h1 = 3.74, 0.82
    # Stage 1: Paired Copies
    box(ax, 0.16, y1, 1.38, h1, fc="white", ec=C["navy"], lw=0.85, r=0.04)
    ax.text(0.85, y1 + 0.66, "1. Paired Copies", ha="center", va="center",
            fontsize=8.0, fontweight="bold", color=C["ink"])
    ax.text(0.85, y1 + 0.30,
            r"$(\rho \otimes \sigma)^{\otimes N_{\mathrm{shots}}}$" + "\n"
            + r"ancilla $|0\rangle_c$ (A4)",
            ha="center", va="center", fontsize=7.4, color=C["slate"], linespacing=1.28)

    # Stage 2: Poly(n)-DLA Unitaries
    box(ax, 1.72, y1, 1.50, h1, fc="white", ec=C["navy"], lw=0.85, r=0.04)
    ax.text(2.47, y1 + 0.66, "2. Poly(n)-DLA Unitaries", ha="center", va="center",
            fontsize=7.9, fontweight="bold", color=C["ink"])
    ax.text(2.47, y1 + 0.30,
            r"$U_\theta, V_\phi \in \mathcal{M}_\Theta \subseteq e^{\mathfrak{g}}$" + "\n"
            + r"identity $I \in \mathcal{M}_\Theta$ (A1–A2)",
            ha="center", va="center", fontsize=7.3, color=C["slate"], linespacing=1.28)

    # Stage 3: Hadamard + CSWAP Readout
    box(ax, 3.40, y1, 1.64, h1, fc="white", ec=C["navy"], lw=0.85, r=0.04)
    ax.text(4.22, y1 + 0.66, "3. Hadamard–CSWAP", ha="center", va="center",
            fontsize=8.0, fontweight="bold", color=C["ink"])
    ax.text(4.22, y1 + 0.30,
            r"$(2n{+}1)$-q; 0 post-selection" + "\n"
            + r"$J{=}\mathrm{Tr}(O\,\rho_\theta{\circ}\sigma_\phi),\; L{=}\mathrm{Tr}(O\,\rho_\theta{\diamond}\sigma_\phi)$",
            ha="center", va="center", fontsize=7.0, color=C["ink"], linespacing=1.30)

    arrow(ax, (1.54, y1 + 0.41), (1.72, y1 + 0.41), color=C["navy"], lw=1.05)
    arrow(ax, (3.22, y1 + 0.41), (3.40, y1 + 0.41), color=C["navy"], lw=1.05)

    # Row 2 inside Mode A: Left = clean trainability scaling inset; Right = Step 4 output & limits
    # White card enclosing the trainability inset cleanly (x=0.16..2.50, y=2.68..3.58)
    box(ax, 0.16, 2.68, 2.34, 0.90, fc="white", ec="#CBD5E1", lw=0.8, r=0.04, z=2)
    ax.text(1.33, 3.50, "Gradient Scaling Schematic (A1–A3)", ha="center", va="center",
            fontsize=7.2, fontweight="bold", color=C["ink"], zorder=4)

    ax_in = fig.add_axes([0.52 / W, 2.95 / H, 1.90 / W, 0.46 / H])
    ax_in.set_facecolor("white")
    ns = np.linspace(2, 12, 80)
    v_poly = 0.25 * (ns / 2.0) ** (-3.0)
    v_haar = 0.25 * (4.0 ** (-(ns - 2.0)))
    ax_in.semilogy(ns, v_poly, color=C["teal"], lw=1.35, label=r"$\mathrm{Poly}(n)$: $\Omega(n^{-3})$")
    ax_in.semilogy(ns, v_haar, color=C["brick"], lw=1.25, ls="--", label=r"Haar: $O(4^{-n})$")
    ax_in.set_xlim(2, 12)
    ax_in.set_ylim(1e-7, 1.0)
    ax_in.set_xticks([2, 6, 10])
    ax_in.set_yticks([1e-6, 1e-3, 1e0])
    ax_in.tick_params(labelsize=6.5, pad=1.0, length=2.0)
    ax_in.set_xlabel("Qubits $n$", fontsize=6.6, labelpad=0.6)
    ax_in.set_ylabel(r"$\mathrm{Var}[\partial_\theta]$", fontsize=6.6, labelpad=0.8)
    ax_in.grid(True, linestyle=":", color=C["grid"], lw=0.5)
    ax_in.legend(loc="lower left", frameon=True, facecolor="white", edgecolor="#E2E8F0",
                 fontsize=6.2, handlelength=1.3, handletextpad=0.32, labelspacing=0.20, borderpad=0.20)

    # Dashed orthogonal link from Stage 2 (DLA) down to trainability card
    ortho(ax, [(2.12, y1), (2.12, 3.58)], color=C["slate"], lw=0.85, ls="--", z=4)

    # Right box: Step 4 Output & Noise Limits (x=2.66..5.04, y=2.68..3.58)
    box(ax, 2.66, 2.68, 2.38, 0.90, fc="white", ec=C["navy"], lw=0.85, r=0.04, z=3)
    ax.text(3.85, 3.45, "4. Finite-Shot Separation & Hardware", ha="center", va="center",
            fontsize=7.7, fontweight="bold", color=C["navy"])
    ax.text(3.85, 3.04,
            r"$f = \alpha J + \beta L$ ($O(1/\epsilon^2)$ vs. $\mathrm{TV} \leq \epsilon/2^{n-1}$)" + "\n"
            + r"Depol. limit (A5): $\gamma_c(n) \propto n^{-\alpha}$" + "\n"
            + r"Tuna-9 (214 circ.) & Garnet (22 circ., 42 CZ)",
            ha="center", va="center", fontsize=6.9, color=C["ink"], linespacing=1.28)

    # Clean vertical arrow from Stage 3 down into Step 4
    arrow(ax, (4.22, y1), (4.22, 3.58), color=C["navy"], lw=1.05)

    # ---- CROSS-MODE PARITY BRIDGE (y = 2.26 .. 2.60) ----
    arrow(ax, (1.16, 2.60), (1.16, 2.26), color=C["ink"], lw=1.05, both=True)
    ax.text(1.30, 2.43, r"Exact Cross-Mode Parity ($< 10^{-14}$ vs. dense / Mode A)",
            ha="left", va="center", fontsize=7.6, fontweight="bold", color=C["ink"])

    # ---- BOTTOM BAND: Mode B (y = 0.06 .. 2.26) ----
    box(ax, 0.06, 0.06, 5.08, 2.20, fc=C["teal_lt"], ec=C["teal"], lw=0.95, r=0.05, z=1)
    ax.text(0.16, 2.13, "(b) Mode B: O(poly(n, r)) Algebraic Lift & Domain Boundaries (A6–A8)",
            ha="left", va="center", fontsize=8.5, fontweight="bold", color=C["teal"])

    # Row 1 inside Mode B (y = 0.78 .. 1.98)
    # Col 1: Inputs (x = 0.16 .. 1.38)
    box(ax, 0.16, 0.78, 1.22, 1.20, fc="white", ec=C["teal"], lw=0.85, r=0.04)
    ax.text(0.77, 1.82, "1. Algebraic /", ha="center", va="center",
            fontsize=7.7, fontweight="bold", color=C["ink"])
    ax.text(0.77, 1.66, "Vector Inputs", ha="center", va="center",
            fontsize=7.7, fontweight="bold", color=C["ink"])
    ax.text(0.77, 1.18,
            r"$(\mathbf{e}_\rho, \mathbf{e}_\sigma)$, $(\Gamma_1, \Gamma_2)$," + "\n"
            + r"or classical $(x, y)$" + "\n"
            + r"Tied $E_1{=}E_2$: $J{+}L$",
            ha="center", va="center", fontsize=6.9, color=C["slate"], linespacing=1.28)

    # Col 2: Case (i) Wedderburn & Case (ii) Gaussian-Cayley (x = 1.58 .. 3.46)
    box(ax, 1.58, 1.42, 1.88, 0.56, fc="white", ec=C["teal"], lw=0.85, r=0.04)
    ax.text(2.52, 1.83, r"Case (i): Closed $\ast$-Subalgebra (A6)", ha="center", va="center",
            fontsize=7.4, fontweight="bold", color=C["teal"])
    ax.text(2.52, 1.57, r"Wedderburn $O(L n^4)$ / Adjoint ($q \leq 64$)", ha="center", va="center",
            fontsize=7.0, color=C["ink"])

    box(ax, 1.58, 0.78, 1.88, 0.56, fc="white", ec=C["navy"], lw=0.85, r=0.04)
    ax.text(2.52, 1.19, r"Case (ii): Non-Closed $\mathfrak{so}(2n)$ (A7)", ha="center", va="center",
            fontsize=7.4, fontweight="bold", color=C["navy"])
    ax.text(2.52, 0.93, r"Gaussian–Cayley $O(n^3)$ + Filtration $\mathcal{V}_k$", ha="center", va="center",
            fontsize=6.9, color=C["ink"])

    # Orthogonal split from Col 1 into Case (i) and Case (ii)
    ortho(ax, [(1.38, 1.38), (1.48, 1.38), (1.48, 1.70), (1.58, 1.70)], color=C["teal"], lw=1.0)
    ortho(ax, [(1.48, 1.38), (1.48, 1.06), (1.58, 1.06)], color=C["navy"], lw=1.0)

    # Col 3: Abelian & Hirota Lift (x = 3.66 .. 5.04)
    box(ax, 3.66, 0.78, 1.38, 1.20, fc="white", ec=C["teal"], lw=0.85, r=0.04)
    ax.text(4.35, 1.82, "3. Abelian &", ha="center", va="center",
            fontsize=7.7, fontweight="bold", color=C["teal"])
    ax.text(4.35, 1.66, "Hirota Lift (A8)", ha="center", va="center",
            fontsize=7.7, fontweight="bold", color=C["teal"])
    ax.text(4.35, 1.18,
            r"$\mathcal{A}_{\mathrm{diag}} \to u^\top W v$" + "\n"
            + r"Hirota $D$-op ($M{\succeq}\delta I$)" + "\n"
            + r"KdV RMSE $0.0001$",
            ha="center", va="center", fontsize=6.9, color=C["ink"], linespacing=1.28)

    # Orthogonal merge from Case (i) and Case (ii) into Col 3
    ax.plot([3.46, 3.55, 3.55], [1.70, 1.70, 1.38], color=C["teal"], lw=1.0, zorder=5)
    ax.plot([3.46, 3.55, 3.55], [1.06, 1.06, 1.38], color=C["navy"], lw=1.0, zorder=5)
    arrow(ax, (3.55, 1.38), (3.66, 1.38), color=C["teal"], lw=1.0)

    # Row 2 inside Mode B: Scaling & Honest Negative Scope (y = 0.14 .. 0.66)
    box(ax, 0.16, 0.14, 2.38, 0.52, fc=C["amber_lt"], ec=C["amber"], lw=0.85, ls="--", r=0.04)
    ax.text(1.35, 0.52, "Explicit Scope Boundaries", ha="center", va="center",
            fontsize=7.4, fontweight="bold", color=C["amber"])
    ax.text(1.35, 0.28, "1D chaos conceded to MPS/MPO (no A1); no PDE speedup", ha="center", va="center",
            fontsize=6.6, color=C["ink"])

    box(ax, 2.66, 0.14, 2.38, 0.52, fc="white", ec="#94A3B8", lw=0.8, r=0.04)
    ax.text(3.85, 0.52, "Classical Scaling Beyond Dense Cap", ha="center", va="center",
            fontsize=7.4, fontweight="bold", color=C["teal"])
    ax.text(3.85, 0.28, r"$q{=}64$ in $0.31$–$0.53\,$s (bypasses $2^{2n}$); err. $<10^{-14}$",
            ha="center", va="center", fontsize=6.7, color=C["ink"])

    out = FLAT_ROOT / "09_Structured_Bilinear_Quantum_Operator_Learning" / "fig1_sbqo_architecture.pdf"
    fig.savefig(out, format="pdf", facecolor="white")
    plt.close(fig)
    return out


# =============================================================================
# 2. PAPER #06 (Leakage Calibration): fig1.pdf (5.20 x 4.65 in, sn-jnl)
#    Clean 2-panel: (a) 3-level transmon + calibration loop; (b) measured contrast
# =============================================================================
def build_06_fig1() -> Path:
    set_serif_pilot_rc()

    # Load verified data fail-closed
    p_phys = Path(r"D:\AI_WORK\Fix_paper\UPGRADE_FIRM_Q1_202612\06_Leakage_Calibration\results\fig1_physics.csv")
    p_trk = Path(r"D:\AI_WORK\Fix_paper\UPGRADE_FIRM_Q1_202612\06_Leakage_Calibration\results\ojanvu_series_b_tracker.csv")
    if not p_phys.is_file() or not p_trk.is_file():
        raise FileNotFoundError(f"Missing verified CSVs for paper 06: {p_phys}, {p_trk}")

    phys_rows = [r for r in csv.DictReader(p_phys.open(encoding="utf-8"))
                 if r["panel"] == "a" and r["condition"] == "moderate"]
    leak_by_tau = {int(r["tau_g_ns"]): float(r["worst_input_peak_leak"]) for r in phys_rows}
    for req_t in (32, 40, 48, 56):
        if req_t not in leak_by_tau:
            raise KeyError(f"Missing tau_g={req_t} ns in fig1_physics.csv")

    trk_rows = list(csv.DictReader(p_trk.open(encoding="utf-8")))
    if len(trk_rows) != 5:
        raise ValueError(f"Expected 5 tracker steps in ojanvu_series_b_tracker.csv, got {len(trk_rows)}")
    steps = [0] + [int(r["step"]) for r in trk_rows]
    sig_post = [0.300] + [float(r["sigma_post_rad"]) for r in trk_rows]
    cr_cum = [float(r["cr_se_cum_rad"]) for r in trk_rows]
    cr_steps = [int(r["step"]) for r in trk_rows]

    W, H = 5.20, 4.65
    fig = plt.figure(figsize=(W, H), facecolor="white")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    # ---- PANEL (a): Driven 3-Level Transmon + Classical-Record Adaptive Loop (y = 2.16 .. 4.60) ----
    ax.text(0.08, 4.52, "(a) Driven Three-Level Transmon Physics and Classical-Record Calibration Loop",
            ha="left", va="center", fontsize=8.5, fontweight="bold", color=C["ink"])

    # Left Block: 3-Level Transmon + DRAG Envelope (x = 0.08 .. 2.04, y = 2.24 .. 4.38)
    box(ax, 0.08, 2.24, 1.96, 2.14, fc=C["gray_bg"], ec=C["navy"], lw=0.9, r=0.05, z=1)
    ax.text(1.06, 4.25, "Three-Level Transmon & DRAG", ha="center", va="center",
            fontsize=7.8, fontweight="bold", color=C["navy"])

    # Energy levels on left sub-region (x = 0.18 .. 1.04)
    # Computational subspace dashed frame
    box(ax, 0.20, 2.66, 0.80, 0.88, fc=C["navy_lt"], ec=C["navy"], lw=0.75, ls="--", r=0.03, z=2)
    ax.plot([0.28, 0.78], [2.80, 2.80], color=C["ink"], lw=1.6, zorder=4)
    ax.text(0.83, 2.80, r"$|0\rangle$", ha="left", va="center", fontsize=7.6, color=C["ink"], zorder=4)
    ax.plot([0.28, 0.78], [3.38, 3.38], color=C["ink"], lw=1.6, zorder=4)
    ax.text(0.83, 3.38, r"$|1\rangle$", ha="left", va="center", fontsize=7.6, color=C["ink"], zorder=4)
    ax.text(0.60, 2.55, r"$\mathcal{H}_c = \mathrm{span}\{|0\rangle,|1\rangle\}$", ha="center", va="center",
            fontsize=6.7, color=C["navy"])

    # Drive arrow |0> <-> |1>
    arrow(ax, (0.50, 2.85), (0.50, 3.33), color=C["navy"], lw=0.95, both=True)

    # Leakage level |2> and cap line
    ax.plot([0.28, 0.78], [3.88, 3.88], color=C["brick"], lw=1.6, zorder=4)
    ax.text(0.83, 3.88, r"$|2\rangle$", ha="left", va="center", fontsize=7.6, fontweight="bold", color=C["brick"])
    ax.plot([0.20, 1.02], [4.04, 4.04], color=C["brick"], lw=0.9, ls="--", zorder=3)
    ax.text(0.61, 4.11, r"Cap $L = 10^{-3}$", ha="center", va="center",
            fontsize=6.7, fontweight="bold", color=C["brick"])
    arrow(ax, (0.50, 3.42), (0.50, 3.84), color=C["brick"], lw=0.95, ls="--")
    ax.text(0.55, 3.64, r"$\Lambda_1^{\mathrm{peak}}$", ha="left", va="center",
            fontsize=7.2, fontweight="bold", color=C["brick"])

    # Real Gaussian DRAG envelope inset (x = 1.12 .. 1.96, y = 2.74 .. 3.96)
    ax_dr = fig.add_axes([1.14 / W, 2.94 / H, 0.80 / W, 0.90 / H])
    ax_dr.set_facecolor("white")
    ts_d = np.linspace(0.0, 1.0, 120)
    g_env = np.exp(-((ts_d - 0.5) ** 2) / (2.0 * (0.25 ** 2))) - np.exp(-2.0)
    g_env = g_env / np.max(g_env)
    dg_env = -(ts_d - 0.5) / (0.25 ** 2) * np.exp(-((ts_d - 0.5) ** 2) / (2.0 * (0.25 ** 2)))
    dg_env = 0.52 * dg_env / np.max(np.abs(dg_env))
    ax_dr.plot(ts_d, g_env, color=C["navy"], lw=1.3)
    ax_dr.plot(ts_d, dg_env, color=C["amber"], lw=1.15, ls="--")
    ax_dr.axhline(0.0, color=C["grid"], lw=0.6)
    ax_dr.set_xlim(0, 1)
    ax_dr.set_ylim(-0.78, 1.22)
    ax_dr.set_xticks([])
    ax_dr.set_yticks([])
    ax_dr.set_title("DRAG Pulse", fontsize=7.0, pad=2.5, color=C["ink"])
    ax_dr.text(0.74, 0.92, r"$\Omega_x$", fontsize=6.8, fontweight="bold", color=C["navy"], ha="left", va="center")
    ax_dr.text(0.10, -0.58, r"$\Omega_y$", fontsize=6.8, fontweight="bold", color=C["amber"], ha="left", va="center")

    ax.text(1.54, 2.77, r"$\alpha/2\pi{=}{-}0.22\,$GHz", ha="center", va="center", fontsize=6.6, color=C["slate"])
    ax.text(1.06, 2.35, r"Transient floor: $\tau_{\min}(10^{-3}) = 47.4\,$ns", ha="center", va="center",
            fontsize=6.9, fontweight="bold", color=C["ink"])

    # Right Block: Clean 2-step closed calibration loop across H_t (x = 2.22 .. 5.12, y = 2.24 .. 4.38)
    box(ax, 2.22, 3.62, 2.90, 0.76, fc=C["navy_lt"], ec=C["navy"], lw=0.9, r=0.05, z=2)
    ax.text(3.67, 4.24, r"1. Quantum Probe $G(u_t)^{k_t}$ & Readout", ha="center", va="center",
            fontsize=7.8, fontweight="bold", color=C["navy"])
    ax.text(3.67, 3.87,
            r"Latent OU/telegraph drift $e(t) = \theta(t) - u_t$ ($\rho=0.1$)" + "\n"
            + r"Outcome $Y_t \in \{0,1,\perp\}$; $P(1\mid\neg\perp)=\frac{1+V_k\sin(k e)}{2}$",
            ha="center", va="center", fontsize=6.9, color=C["ink"], linespacing=1.28)

    # Horizontal dashed Information Boundary H_t — centered text sits strictly BETWEEN arrows at x=2.48 and x=4.84
    ax.plot([2.22, 5.12], [3.39, 3.39], color=C["brick"], lw=1.0, ls="--", zorder=3)
    ax.text(3.66, 3.39, r"Boundary $\mathcal{H}_t$ ($\theta(t)$ hidden)",
            ha="center", va="center", fontsize=6.7, fontweight="bold", color=C["brick"],
            bbox=dict(boxstyle="square,pad=0.16", fc="white", ec="none"), zorder=4)

    # Step 2a: 257-Node Bayesian Filter (Bottom-Right, x = 3.74 .. 5.12, y = 2.48 .. 3.16)
    box(ax, 3.74, 2.48, 1.38, 0.68, fc=C["teal_lt"], ec=C["teal"], lw=0.85, r=0.04, z=2)
    ax.text(4.43, 3.03, "2a. 257-Node Filter", ha="center", va="center",
            fontsize=7.4, fontweight="bold", color=C["teal"])
    ax.text(4.43, 2.71,
            r"OU pred. + update $(m_t, P_t)$" + "\n" + r"$\perp$ leaves belief intact",
            ha="center", va="center", fontsize=6.6, color=C["ink"], linespacing=1.24)

    # Step 2b: Admissible Depth-Mask Selector (Bottom-Left, x = 2.22 .. 3.58, y = 2.48 .. 3.16)
    box(ax, 2.22, 2.48, 1.36, 0.68, fc=C["teal_lt"], ec=C["teal"], lw=0.85, r=0.04, z=2)
    ax.text(2.90, 3.03, "2b. Mask & Feedback", ha="center", va="center",
            fontsize=7.4, fontweight="bold", color=C["teal"])
    ax.text(2.90, 2.71,
            r"$k_t \in \mathcal{K}_L,\; k_t\sigma_t \leq \pi/6$" + "\n" + r"$\max Q_k;\; u_t{=}\mathrm{clip}(m_t)$",
            ha="center", va="center", fontsize=6.6, color=C["ink"], linespacing=1.24)

    # Converse banner cleanly under Step 2a/2b
    ax.text(3.67, 2.32, r"Policy converse: $\mathcal{E}_{\mathcal{C}}(\pi) \geq P_\star(\widehat{J}_L)$ (Thm. 2, Cor. 3)",
            ha="center", va="center", fontsize=7.1, fontweight="bold", color=C["navy"])

    # Clean clockwise orthogonal arrows well clear of centered H_t label
    arrow(ax, (2.04, 4.00), (2.22, 4.00), color=C["navy"], lw=1.0)
    arrow(ax, (4.84, 3.62), (4.84, 3.16), color=C["ink"], lw=1.0)
    ax.text(4.92, 3.50, r"$Y_t$", ha="left", va="center", fontsize=7.2, fontweight="bold", color=C["ink"])
    arrow(ax, (3.74, 2.82), (3.58, 2.82), color=C["teal"], lw=1.0)
    arrow(ax, (2.50, 3.16), (2.50, 3.62), color=C["teal"], lw=1.0)
    ax.text(2.43, 3.50, r"$k_t, u_t$", ha="right", va="center", fontsize=7.0, fontweight="bold", color=C["teal"])

    # ---- PANEL (b): Measured Validation Contrast (y = 0.06 .. 2.08) ----
    ax.plot([0.08, 5.12], [2.11, 2.11], color=C["grid"], lw=0.9, zorder=1)
    ax.text(0.08, 1.98, "(b) Separated Validation Platforms: Simulated Transmon vs. Live Optical Hardware",
            ha="left", va="center", fontsize=8.5, fontweight="bold", color=C["ink"])

    # Left subplot: Simulated 3-Level DRAG Peak Leakage & OpenQASM 3.0 Admissibility
    ax_l = fig.add_axes([0.52 / W, 0.57 / H, 1.94 / W, 1.12 / H])
    taus = [32, 40, 48, 56]
    lvals = [leak_by_tau[t] * 1e3 for t in taus]  # in units of 10^-3
    cols_l = [C["brick"], C["brick"], C["teal"], C["navy"]]
    xpos = np.arange(len(taus))
    bars = ax_l.bar(xpos, lvals, width=0.56, color=cols_l, edgecolor=C["ink"], lw=0.6, zorder=3)
    ax_l.axhline(1.0, color=C["brick"], ls="--", lw=1.05, zorder=4)
    ax_l.text(3.42, 1.07, r"Cap $L{=}10^{-3}$", ha="right", va="bottom",
              fontsize=6.6, fontweight="bold", color=C["brick"])
    for b_i, lv, t_ns in zip(bars, lvals, taus):
        txt = f"{lv:.3f}" if lv < 1.0 else f"{lv:.2f}"
        ax_l.text(b_i.get_x() + b_i.get_width() / 2.0, lv + 0.06, txt,
                  ha="center", va="bottom", fontsize=6.6, fontweight="bold",
                  color=C["brick"] if lv > 1.0 else C["teal"] if t_ns == 48 else C["ink"])
    ax_l.set_xticks(xpos)
    ax_l.set_xticklabels(["32 ns", "40 ns", "48 ns\n(safe)", "56 ns"], fontsize=6.8)
    ax_l.set_ylim(0.0, 2.68)
    ax_l.set_ylabel(r"Peak $\Lambda_1^{\mathrm{peak}}$ ($\times 10^{-3}$)", fontsize=7.4, labelpad=2.0)
    ax_l.set_title("Sim. Transmon + 13 QASM3", fontsize=7.6, pad=4.0, color=C["navy"])
    ax_l.tick_params(axis="y", labelsize=7.0)
    ax_l.grid(axis="y", linestyle=":", color=C["grid"], zorder=0)
    ax_l.set_axisbelow(True)

    # Subtle vertical divider separating simulated superconducting from live optical hardware
    ax.plot([2.60, 2.60], [0.25, 1.82], color=C["muted"], lw=0.8, ls=":", zorder=2)

    # Right subplot: Live Ojanvu Planck 2 Hardware (14 jobs, 1,400 shots)
    ax_r = fig.add_axes([3.06 / W, 0.57 / H, 2.02 / W, 1.12 / H])
    ax_r.plot(steps, sig_post, color=C["teal"], marker="o", ms=3.6, lw=1.35, label=r"Live Bayes $\sigma_k$")
    ax_r.plot(cr_steps, cr_cum, color=C["slate"], marker="s", ms=2.8, lw=1.0, ls="--", label="Cum. CR floor")
    ax_r.set_xlim(-0.2, 5.25)
    ax_r.set_ylim(0.0, 0.34)
    ax_r.set_xticks([0, 1, 2, 3, 4, 5])
    ax_r.set_xticklabels(["0", "1", "2", "3", "4", "5"], fontsize=7.0)
    ax_r.set_xlabel("Live $R_y(\\pi/2)$ Batch (100 shots ea.)", fontsize=7.0, labelpad=1.5)
    ax_r.set_ylabel(r"Posterior $\sigma_k$ (rad)", fontsize=7.4, labelpad=2.0)
    ax_r.set_title("Live Ojanvu Planck 2 (1,400 shots)", fontsize=7.6, pad=4.0, color=C["teal"])
    ax_r.tick_params(axis="y", labelsize=7.0)
    ax_r.grid(True, linestyle=":", color=C["grid"], zorder=0)
    ax_r.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1",
                fontsize=6.4, handlelength=1.3, borderpad=0.22, labelspacing=0.22)
    ax_r.text(
        5.05, 0.145,
        "1Q RMSE: 0.111 rad\n(CR 0.100); 400/400 echo",
        ha="right", va="center", fontsize=6.3, color=C["ink"],
        bbox=dict(boxstyle="round,pad=0.16", fc=C["teal_lt"], ec=C["teal"], lw=0.6),
    )

    # Bottom transparent physical-separation note (fits comfortably within [0.12, 5.08])
    ax.text(2.60, 0.08,
            "Boundary: optical hardware tests 1Q Fisher/Bayes precision (no |2> leak); DRAG/Aer benchmarks are simulated.",
            ha="center", va="center", fontsize=6.4, style="italic", color=C["slate"])

    out = FLAT_ROOT / "06_Leakage-budgeted_calibration_P_2" / "fig1.pdf"
    fig.savefig(out, format="pdf", facecolor="white")
    plt.close(fig)
    return out


# =============================================================================
# 3. PAPER #03 (Observable Lower Bounds & CPTP): fig1.pdf (7.16 x 3.55 in, IEEE)
#    Remove loud colored LIVE QPU / STAGED pills; clean restrained academic style
# =============================================================================
def build_03_fig1() -> Path:
    set_serif_pilot_rc()

    p_paths = Path(r"D:\AI_WORK\Fix_paper\UPGRADE_FIRM_Q1_202612\03_Observable_Bounds_CPTP\results\matched_paths.csv")
    if not p_paths.is_file():
        raise FileNotFoundError(f"Missing verified CSV for paper 03: {p_paths}")
    rows = list(csv.DictReader(p_paths.open(encoding="utf-8")))
    t_arr = np.array([float(r["t"]) for r in rows])
    cp = np.array([float(r["c_plus"]) for r in rows])
    cm = np.array([float(r["c_minus"]) for r in rows])

    W, H = 7.16, 3.55
    fig = plt.figure(figsize=(W, H), facecolor="white")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    # ---- TOP ROW: 4-Stage Scientific Process Flow (y = 1.56 .. 3.47) ----
    yt, ht = 1.56, 1.91
    yc = yt + ht / 2.0

    # Stage 1: Matched Controls (x = 0.08, w = 1.62)
    box(ax, 0.08, yt, 1.62, ht, fc=C["gray_bg"], ec=C["navy"], lw=0.9, r=0.05, z=1)
    ax.text(0.89, yt + 1.75, "1. Matched Controls", ha="center", va="center",
            fontsize=8.4, fontweight="bold", color=C["navy"])
    ax.text(0.89, yt + 1.56, r"$u^+(t)$ vs. $u^-(t)$", ha="center", va="center",
            fontsize=7.6, color=C["ink"])

    ax_c = fig.add_axes([0.20 / W, (yt + 0.56) / H, 1.38 / W, 0.86 / H])
    ax_c.set_facecolor("white")
    ax_c.axhline(0.0, color=C["grid"], lw=0.7)
    ax_c.plot(t_arr, cp, color=C["navy"], lw=1.45, label=r"$c_+$")
    ax_c.plot(t_arr, cm, color=C["brick"], lw=1.35, ls="--", label=r"$c_-$")
    # Boundary kicks at t=0 and t=1
    ax_c.plot([0.0, 0.0], [0.0, cp[0]], color=C["navy"], lw=0.9, ls=":")
    ax_c.plot([1.0, 1.0], [0.0, cp[-1]], color=C["navy"], lw=0.9, ls=":")
    ax_c.plot([0.0, 0.0], [0.0, cm[0]], color=C["brick"], lw=0.9, ls=":")
    ax_c.plot([1.0, 1.0], [0.0, cm[-1]], color=C["brick"], lw=0.9, ls=":")
    ax_c.set_xlim(-0.06, 1.06)
    ax_c.set_ylim(-1.40, 1.08)
    ax_c.set_xticks([])
    ax_c.set_yticks([])
    for sp in ax_c.spines.values():
        sp.set_visible(True)
        sp.set_color("#CBD5E1")
        sp.set_linewidth(0.7)
    ax_c.text(0.06, 0.72, r"$c_+$", fontsize=7.6, fontweight="bold", color=C["navy"])
    ax_c.text(0.78, 0.72, r"$c_-$", fontsize=7.6, fontweight="bold", color=C["brick"])

    ax.text(0.89, yt + 0.36, r"Same $S_{\leq r}(z_+){=}S_{\leq r}(z_-)$", ha="center", va="center",
            fontsize=7.4, color=C["ink"])
    ax.text(0.89, yt + 0.16, "Opposite higher moment", ha="center", va="center",
            fontsize=7.0, color=C["slate"])

    # Stage 2: Signature Tower (x = 1.88, w = 1.66)
    box(ax, 1.88, yt, 1.66, ht, fc=C["gray_bg"], ec=C["amber"], lw=0.9, r=0.05, z=1)
    ax.text(2.71, yt + 1.75, "2. Signature Tower", ha="center", va="center",
            fontsize=8.4, fontweight="bold", color=C["amber"])

    box(ax, 1.98, yt + 1.24, 1.46, 0.32, fc="white", ec=C["slate"], lw=0.8, r=0.03)
    ax.text(2.04, yt + 1.40, r"$S^{(1)}$: net $\int dz$", ha="left", va="center", fontsize=7.2, color=C["ink"])
    ax.text(3.38, yt + 1.40, "MATCH", ha="right", va="center", fontsize=6.9, fontweight="bold", color=C["slate"])

    box(ax, 1.98, yt + 0.86, 1.46, 0.32, fc=C["navy_lt"], ec=C["navy"], lw=0.8, r=0.03)
    ax.text(2.04, yt + 1.02, r"$S^{(2)}$: area, $q$", ha="left", va="center", fontsize=7.2, color=C["ink"])
    ax.text(3.38, yt + 1.02, r"$\pm ab$ / MATCH", ha="right", va="center", fontsize=6.8, fontweight="bold", color=C["navy"])

    ax.plot([1.98, 3.44], [yt + 0.79, yt + 0.79], color=C["brick"], lw=1.0, ls="--", zorder=3)

    box(ax, 1.98, yt + 0.42, 1.46, 0.32, fc=C["brick_lt"], ec=C["brick"], lw=0.85, r=0.03)
    ax.text(2.04, yt + 0.58, r"$S^{(3)}$: $d = \pm d_0$", ha="left", va="center", fontsize=7.2, color=C["ink"])
    ax.text(3.38, yt + 0.58, "SIGN FLIP", ha="right", va="center", fontsize=6.8, fontweight="bold", color=C["brick"])

    ax.text(2.71, yt + 0.25, r"Predictor $F_r(S_{\leq r})$", ha="center", va="center",
            fontsize=7.3, fontweight="bold", color=C["ink"])
    ax.text(2.71, yt + 0.10, "blind past truncation wall", ha="center", va="center",
            fontsize=6.8, color=C["slate"])

    # Stage 3: Factorwise CPTP Chain (x = 3.72, w = 1.66)
    box(ax, 3.72, yt, 1.66, ht, fc=C["gray_bg"], ec=C["teal"], lw=0.9, r=0.05, z=1)
    ax.text(4.55, yt + 1.75, "3. Factorwise CPTP Chain", ha="center", va="center",
            fontsize=8.4, fontweight="bold", color=C["teal"])

    # Wire & 4 CPTP blocks
    yw = yt + 1.26
    ax.plot([3.82, 5.28], [yw, yw], color=C["ink"], lw=1.0, zorder=2)
    ax.text(3.84, yw + 0.22, r"$\rho_0$", ha="center", va="center", fontsize=7.7, color=C["ink"])
    blocks = [
        (3.94, r"$U_1$", C["amber_lt"], C["amber"]),
        (4.28, r"$\mathcal{E}_1$", C["navy_lt"], C["navy"]),
        (4.64, r"$\mathcal{E}_2$", C["navy_lt"], C["navy"]),
        (5.00, r"$U_4$", C["amber_lt"], C["amber"]),
    ]
    for bx, blbl, bfc, bec in blocks:
        box(ax, bx, yw - 0.16, 0.28, 0.32, fc=bfc, ec=bec, lw=0.85, r=0.03, z=4)
        ax.text(bx + 0.14, yw, blbl, ha="center", va="center", fontsize=7.6, fontweight="bold", color=bec, zorder=5)

    box(ax, 3.84, yt + 0.56, 1.42, 0.44, fc="white", ec=C["teal"], lw=0.8, r=0.04)
    ax.text(4.55, yt + 0.78, r"$\mathcal{U}(\varepsilon z_s)(\rho) = \sum_k K_k \rho K_k^\dagger$",
            ha="center", va="center", fontsize=7.5, color=C["ink"])

    ax.text(4.55, yt + 0.34, r"Factorwise CPTP: $J(\mathcal{U}) \succeq 0$", ha="center", va="center",
            fontsize=7.3, color=C["ink"])
    ax.text(4.55, yt + 0.15, "No single GKSL log required", ha="center", va="center",
            fontsize=6.9, color=C["slate"])

    # Stage 4: Bloch Commutator (x = 5.56, w = 1.52)
    box(ax, 5.56, yt, 1.52, ht, fc=C["gray_bg"], ec=C["slate"], lw=0.9, r=0.05, z=1)
    ax.text(6.32, yt + 1.75, "4. Bloch Commutator", ha="center", va="center",
            fontsize=8.4, fontweight="bold", color=C["ink"])

    # Clean geometric Bloch (r_y, r_z) cross-section
    cx, cy, rad = 6.32, yt + 1.04, 0.45
    ax.add_patch(Circle((cx, cy), rad, facecolor="white", edgecolor=C["ink"], lw=0.95, zorder=2))
    # Equatorial guide ellipse + orthogonal axes
    th_e = np.linspace(0, 2 * np.pi, 80)
    ax.plot(cx + rad * np.cos(th_e), cy + 0.14 * np.sin(th_e), color=C["muted"], lw=0.65, ls="--", zorder=2)
    ax.plot([cx - rad - 0.04, cx + rad + 0.04], [cy, cy], color=C["slate"], lw=0.7, zorder=2)
    ax.plot([cx, cx], [cy - rad - 0.04, cy + rad + 0.04], color=C["slate"], lw=0.7, zorder=2)
    ax.text(cx, cy + rad + 0.09, r"$|0\rangle$", ha="center", va="center", fontsize=7.1, color=C["ink"])
    ax.text(cx, cy - rad - 0.10, r"$|1\rangle$", ha="center", va="center", fontsize=7.1, color=C["ink"])

    # Diverging trajectories rho_+ and rho_- from +r_y
    ang_p = np.linspace(0.0, 0.92, 30)
    ang_m = np.linspace(0.0, -0.92, 30)
    r_arc = rad * 0.80
    ax.plot(cx + r_arc * np.cos(ang_p), cy + r_arc * np.sin(ang_p), color=C["navy"], lw=1.6, zorder=4)
    ax.plot(cx + r_arc * np.cos(ang_m), cy + r_arc * np.sin(ang_m), color=C["brick"], lw=1.5, ls="--", zorder=4)
    ax.scatter([cx + r_arc], [cy], s=14, color=C["ink"], zorder=5)
    ax.scatter([cx + r_arc * np.cos(0.92)], [cy + r_arc * np.sin(0.92)], s=18, color=C["navy"], zorder=5)
    ax.scatter([cx + r_arc * np.cos(-0.92)], [cy + r_arc * np.sin(-0.92)], s=18, color=C["brick"], zorder=5)
    ax.text(cx + rad + 0.06, cy + 0.24, r"$\rho_+$", ha="left", va="center", fontsize=7.6, fontweight="bold", color=C["navy"])
    ax.text(cx + rad + 0.06, cy - 0.24, r"$\rho_-$", ha="left", va="center", fontsize=7.6, fontweight="bold", color=C["brick"])

    ax.text(6.32, yt + 0.34, r"$\Delta R = \mathrm{Tr}[O(\rho_+{-}\rho_-)] \neq 0$", ha="center", va="center",
            fontsize=7.1, color=C["ink"])
    ax.text(6.32, yt + 0.15, r"Null if $[\mathcal{L}, \mathcal{A}] = 0$", ha="center", va="center",
            fontsize=6.9, color=C["slate"])

    # Horizontal arrows between stages
    arrow(ax, (1.70, yc), (1.88, yc), color=C["navy"], lw=1.1)
    arrow(ax, (3.54, yc), (3.72, yc), color=C["amber"], lw=1.1)
    arrow(ax, (5.38, yc), (5.56, yc), color=C["teal"], lw=1.1)

    # ---- ORTHOGONAL CONNECTORS TO 3 BOTTOM VERIFICATION PILLARS ----
    ortho(ax, [(2.71, yt), (2.71, 1.38), (1.19, 1.38), (1.19, 1.22)], color=C["slate"], lw=1.0)
    ortho(ax, [(4.55, yt), (4.55, 1.38), (3.58, 1.38), (3.58, 1.22)], color=C["teal"], lw=1.0)
    ortho(ax, [(6.32, yt), (6.32, 1.38), (5.97, 1.38), (5.97, 1.22)], color=C["amber"], lw=1.0, ls="--")

    # ---- BOTTOM ROW: 3 Verification Pillars (y = 0.08 .. 1.22, ZERO loud badges!) ----
    yb, hb = 0.08, 1.14

    # Pillar A: Formal Theory
    box(ax, 0.08, yb, 2.22, hb, fc=C["gray_bg"], ec=C["slate"], lw=0.9, r=0.05)
    ax.text(1.19, yb + 0.96, "A. Formal Theory (Theorems 1–4)", ha="center", va="center",
            fontsize=8.1, fontweight="bold", color=C["ink"])
    ax.plot([0.22, 2.16], [yb + 0.82, yb + 0.82], color=C["grid"], lw=0.8)
    ax.text(1.19, yb + 0.63, r"Deg.-2 bound: $\mathfrak{E}_2(\varepsilon) \geq \frac{1}{2} d_0 \eta \varepsilon^3$",
            ha="center", va="center", fontsize=7.8, color=C["navy"])
    ax.text(1.19, yb + 0.40, r"Deg.-3 match: $|\Delta R| = O(\varepsilon^4)$",
            ha="center", va="center", fontsize=7.6, color=C["ink"])
    ax.text(1.19, yb + 0.17, "1Q & 2Q GKSL exact numerical parity",
            ha="center", va="center", fontsize=7.1, color=C["slate"])

    # Pillar B: Ojanvu Planck 2 (Live Optical QPU) — clean serif header, ZERO loud badge
    box(ax, 2.46, yb, 2.24, hb, fc=C["teal_lt"], ec=C["teal"], lw=0.95, r=0.05)
    ax.text(3.58, yb + 0.96, "B. Ojanvu Planck 2 (Live Optical QPU)", ha="center", va="center",
            fontsize=8.1, fontweight="bold", color=C["teal"])
    ax.plot([2.60, 4.56], [yb + 0.82, yb + 0.82], color="#B7DDD4", lw=0.8)
    ax.text(3.58, yb + 0.63, r"14 jobs $\times$ 100 shots = 1,400 shots",
            ha="center", va="center", fontsize=7.7, fontweight="bold", color=C["ink"])
    ax.text(3.58, yb + 0.40, r"$|\Delta\langle Y\rangle|_{\mathrm{hw}} = 0.420 \to 1.420$ ($z \leq 14.44$)",
            ha="center", va="center", fontsize=7.5, color=C["ink"])
    ax.text(3.58, yb + 0.17, "Optical 1Q CPTP metrology + null control",
            ha="center", va="center", fontsize=7.1, color=C["slate"])

    # Pillar C: 2Q OpenQASM 3.0 (Simulated) — clean serif header, ZERO loud badge
    box(ax, 4.86, yb, 2.22, hb, fc=C["amber_lt"], ec=C["amber"], lw=0.9, ls="--", r=0.05)
    ax.text(5.97, yb + 0.96, "C. 2Q OpenQASM 3.0 (Simulated)", ha="center", va="center",
            fontsize=8.1, fontweight="bold", color=C["amber"])
    ax.plot([5.00, 6.94], [yb + 0.82, yb + 0.82], color="#EBD2B0", lw=0.8)
    ax.text(5.97, yb + 0.63, "10 CZ-native circuits (Garnet / Cepheus)",
            ha="center", va="center", fontsize=7.5, color=C["ink"])
    ax.text(5.97, yb + 0.40, "Exact Kraus vs. Qiskit Aer (4,096 shots)",
            ha="center", va="center", fontsize=7.5, color=C["ink"])
    ax.text(5.97, yb + 0.17, "Simulated only (noisy visibility 76.9%–88.6%)",
            ha="center", va="center", fontsize=7.0, color=C["slate"])

    out = FLAT_ROOT / "03_Observable_Lower_Bounds_and_CPTP" / "fig1.pdf"
    fig.savefig(out, format="pdf", facecolor="white")
    plt.close(fig)
    return out


# =============================================================================
# 4. PAPER #10 (Q-S3N): fig3_dynamic_noise.pdf (5.95 x 5.90 in, 100% VECTOR!)
#    Replaces imshow heatmap & raster colorbar with pure-vector Rectangle tiles
# =============================================================================
def build_10_fig3() -> Path:
    csv_dir = Path(r"D:\AI_WORK\Neuron\qs3n\results\csv")

    def read_csv_strict(name: str) -> pd.DataFrame:
        p = csv_dir / name
        if not p.is_file():
            raise FileNotFoundError(f"Missing required CSV: {p}")
        df = pd.read_csv(p)
        if df.empty:
            raise ValueError(f"Empty CSV: {p}")
        return df

    def boot_mean_ci(vals: np.ndarray, n_boot: int = 4000, seed: int = 20261204) -> tuple[float, float, float]:
        arr = np.asarray(vals, dtype=np.float64)
        if np.isnan(arr).any() or len(arr) == 0:
            raise ValueError("Empty or NaN input to boot_mean_ci (fail-closed)")
        m = float(arr.mean())
        if len(arr) == 1:
            return m, m, m
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
        bmeans = arr[idx].mean(axis=1)
        return m, float(np.percentile(bmeans, 2.5)), float(np.percentile(bmeans, 97.5))

    def clean_handle(label: str, color: str, marker: str | None = None, ls: str = "-",
                     lw: float = 1.6, ms: float = 4.6) -> Line2D:
        return Line2D([0], [0], color=color, marker=marker, linestyle=ls, lw=lw, markersize=ms, label=label)

    # Match exact sibling styling of Paper #10 (fig2, fig4, fig5)
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans", "Helvetica"],
        "mathtext.fontset": "dejavusans",
        "font.size": 10.0,
        "axes.titlesize": 10.6,
        "axes.titleweight": "normal",
        "axes.labelsize": 10.0,
        "xtick.labelsize": 9.4,
        "ytick.labelsize": 9.4,
        "legend.fontsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.85,
        "xtick.major.width": 0.75,
        "ytick.major.width": 0.75,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })

    C_QS3N = "#00796B"
    C_QS3N_ALT = "#D55E00"
    C_BLUE = "#1F618D"
    C_SLATE = "#5D6D7E"
    C_RED = "#A93226"

    df_grid = read_csv_strict("pillar2_noise_phase_diagram.csv")
    df_marg = read_csv_strict("pillar2_noise_marginal.csv")
    df_shot = read_csv_strict("pillar2_finite_shot_convergence.csv")

    fig, axes = plt.subplots(2, 2, figsize=(5.95, 5.90))
    fig.subplots_adjust(left=0.125, right=0.982, top=0.822, bottom=0.085, wspace=0.35, hspace=0.45)

    def ptitle(ax_p, letter: str, text: str, pad: float = 7.0, fs: float = 10.6):
        ax_p.set_title(rf"$\mathbf{{({letter})}}$  {text}", loc="left", pad=pad, fontsize=fs)

    # (a) 100% Pure-Vector 9x9 AUROC Heatmap using Rectangle patches (imgs = 0!)
    ax = axes[0, 0]
    sub_g = df_grid[df_grid["floor"] == "nominal_floor"].copy()
    dts = sorted(sub_g["dt_ff_over_t2"].unique())
    ems = sorted(sub_g["eps_meas"].unique())
    piv = sub_g.pivot(index="eps_meas", columns="dt_ff_over_t2", values="qs3n_cp_auroc_mean").loc[ems, dts]
    ret = sub_g.pivot(index="eps_meas", columns="dt_ff_over_t2", values="excess_retention").loc[ems, dts]

    mat = piv.to_numpy(dtype=float)
    if np.isnan(mat).any():
        raise ValueError("Unexpected NaN in nominal AUROC matrix")
    cmap_v = plt.get_cmap("viridis")
    norm_v = Normalize(vmin=0.50, vmax=1.00)
    nrows, ncols = mat.shape
    for i in range(nrows):
        for j in range(ncols):
            col = cmap_v(norm_v(mat[i, j]))
            ax.add_patch(Rectangle(
                (j - 0.5, i - 0.5), 1.015 if j < ncols - 1 else 1.0, 1.015 if i < nrows - 1 else 1.0,
                facecolor=col, edgecolor="none", linewidth=0.0, zorder=1,
            ))
    ax.set_xlim(-0.5, ncols - 0.5)
    ax.set_ylim(-0.5, nrows - 0.5)

    # Pure vector dashed white 80% excess-retention contour
    ax.contour(np.arange(ncols), np.arange(nrows), ret.to_numpy(dtype=float), levels=[0.80],
               colors="white", linestyles="--", linewidths=1.5, zorder=3)
    tick_idx = [0, 2, 4, 6, 8]
    ax.set_xticks(tick_idx)
    ax.set_xticklabels([f"{dts[i]:.2f}" for i in tick_idx])
    ax.set_yticks(tick_idx)
    ax.set_yticklabels([f"{ems[i]:.2f}" for i in tick_idx])
    ax.set_xlabel(r"Latency $\Delta t_{\mathrm{ff}}/T_2$")
    ax.set_ylabel(r"Readout $\epsilon_{\mathrm{meas}}$")

    # 100% Pure-Vector Horizontal Colorbar above Panel (a) (imgs = 0!)
    pos_a = ax.get_position()
    cax = fig.add_axes([pos_a.x0, pos_a.y1 + 0.032, pos_a.width, 0.024])
    draw_vector_colorbar_h(
        cax, cmap_v, norm_v, vmin=0.50, vmax=1.00,
        ticks=[0.5, 0.6, 0.7, 0.8, 0.9, 1.0], n_steps=140,
        tick_pos="top", tick_fs=8.8, tick_pad=2.0,
    )
    ptitle(ax, "a", r"Nominal AUROC ($9\times 9$)", pad=55.0)

    # (b) Single-parameter sweeps — identical verified data & outside-above legend
    ax = axes[0, 1]
    sub_m = df_marg[df_marg["floor"] == "nominal_floor"]
    h_b = []
    for idx_p, (pname, lbl, col, mk, ls) in enumerate([
        ("dt_ff_over_t2", r"Latency $\Delta t_{\mathrm{ff}}/T_2$", C_QS3N, "o", "-"),
        ("eps_meas", r"Readout $\epsilon_{\mathrm{meas}}$", C_BLUE, "s", "--"),
        ("eps_2q", r"Two-qubit $\epsilon_{2q}$", C_QS3N_ALT, "^", "-"),
        ("eps_reset", r"Reset $\epsilon_{\mathrm{reset}}$", C_SLATE, "d", "-."),
    ]):
        sp = sub_m[sub_m["swept_param"] == pname]
        if sp.empty:
            raise ValueError(f"Missing swept_param '{pname}' in pillar2_noise_marginal.csv")
        xs = sorted(sp["param_value"].unique())
        ms, lo_e, hi_e = [], [], []
        for xv in xs:
            m, lo, hi = boot_mean_ci(sp[sp["param_value"] == xv]["cp_auroc"].to_numpy(), seed=20261400 + idx_p * 20)
            ms.append(m)
            lo_e.append(m - lo)
            hi_e.append(hi - m)
        ax.errorbar(xs, ms, yerr=[lo_e, hi_e], color=col, marker=mk,
                    linestyle=ls, lw=1.55, ms=4.2, capsize=2.3)
        h_b.append(clean_handle(lbl, col, mk, ls))
    ax.axhline(0.51355, color=C_RED, ls=":", lw=1.35)
    h_b.append(clean_handle("Shadow+Mamba", C_RED, None, ":", lw=1.45))
    ax.set_ylim(0.46, 1.04)
    ax.set_xlabel("Swept error parameter")
    ax.set_ylabel("Change-point AUROC")
    ax.legend(handles=h_b, loc="lower center", bbox_to_anchor=(0.45, 1.03), ncol=2,
              columnspacing=0.98, handletextpad=0.34, handlelength=1.25, labelspacing=0.32,
              frameon=True, facecolor="white", framealpha=0.98, edgecolor="#CBD5E1", fontsize=8.1)
    ptitle(ax, "b", "Marginal sweeps (95% CI)", pad=55.0)

    # (c) Finite-shot AUROC convergence
    ax = axes[1, 0]
    ptitle(ax, "c", "Finite-shot AUROC")
    shots = sorted(df_shot["shots_per_eval"].unique())
    ms_a, lo_a, hi_a = [], [], []
    ex_a = float(df_shot["exact_cp_auroc"].mean())
    for sv in shots:
        m, lo, hi = boot_mean_ci(df_shot[df_shot["shots_per_eval"] == sv]["cp_auroc"].to_numpy(), seed=20261500 + int(sv))
        ms_a.append(m)
        lo_a.append(m - lo)
        hi_a.append(hi - m)
    ax.axhline(ex_a, color=C_SLATE, ls="--", lw=1.35)
    ax.errorbar(shots, ms_a, yerr=[lo_a, hi_a], color=C_QS3N, marker="o", lw=1.65, ms=4.5, capsize=2.6)
    ax.set_xscale("log", base=2)
    ax.set_xticks(shots)
    ax.set_ylim(0.50, 1.04)
    ax.set_xlabel("Shots per evaluation")
    ax.set_ylabel("Change-point AUROC")
    ax.legend(handles=[
        clean_handle("Exact ref.", C_SLATE, None, "--", lw=1.35),
        clean_handle("Finite-shot Q-S3N", C_QS3N, "o", "-", lw=1.65),
    ], loc="lower right", frameon=True, facecolor="white", framealpha=0.96,
              edgecolor="#CBD5E1", fontsize=8.6, labelspacing=0.45, handlelength=1.5)

    # (d) Finite-shot Phase RMSE
    ax = axes[1, 1]
    ptitle(ax, "d", "Phase error vs. shots")
    ms_r, lo_r, hi_r = [], [], []
    ex_r = float(df_shot["exact_phase_rmse"].mean())
    for sv in shots:
        m, lo, hi = boot_mean_ci(df_shot[df_shot["shots_per_eval"] == sv]["phase_rmse"].to_numpy(), seed=20261600 + int(sv))
        ms_r.append(m)
        lo_r.append(m - lo)
        hi_r.append(hi - m)
    ax.axhline(ex_r, color=C_SLATE, ls="--", lw=1.35)
    ax.errorbar(shots, ms_r, yerr=[lo_r, hi_r], color=C_QS3N, marker="o", lw=1.65, ms=4.5, capsize=2.6)
    ax.set_xscale("log", base=2)
    ax.set_xticks(shots)
    ax.set_ylim(0.20, 1.20)
    ax.set_xlabel("Shots per evaluation")
    ax.set_ylabel("Phase RMSE (rad)")
    ax.legend(handles=[
        clean_handle("Exact ref.", C_SLATE, None, "--", lw=1.35),
        clean_handle("Finite-shot Q-S3N", C_QS3N, "o", "-", lw=1.65),
    ], loc="upper right", frameon=True, facecolor="white", framealpha=0.96,
              edgecolor="#CBD5E1", fontsize=8.6, labelspacing=0.45, handlelength=1.5)

    out = FLAT_ROOT / "10_Selective_quantum_state-space_network" / "fig3_dynamic_noise.pdf"
    fig.savefig(out, format="pdf", facecolor="white")
    plt.close(fig)
    return out


# =============================================================================
# 5. PAPER #11 (Logical Certification): figure_05.pdf, figure_07.pdf, figure_08.pdf
#    100% Pure-Vector regeneration (imgs = 0) replacing imshow & raster colorbar
# =============================================================================
def build_11_figs_05_07_08() -> list[Path]:
    res_dir = Path(r"D:\AI_WORK\Certify_Quantum\results")
    out_dir = FLAT_ROOT / "11_Logical_certification_from_syndrome_data"

    P = {
        "blue": "#0072B2",
        "orange": "#E69F00",
        "green": "#009E73",
        "red": "#D55E00",
        "purple": "#CC79A7",
        "sky": "#56B4E9",
        "black": "#202B33",
        "gray": "#697780",
    }
    COL = [P[k] for k in ["blue", "orange", "green", "purple", "red", "sky", "gray"]]

    def set_rc_11(base: float = 10.6, title: float = 11.2, tick: float = 10.0, legend: float = 9.4):
        mpl.rcParams.update({
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans", "Helvetica"],
            "mathtext.fontset": "dejavusans",
            "font.size": base,
            "axes.labelsize": base,
            "axes.titlesize": title,
            "axes.titleweight": "normal",
            "xtick.labelsize": tick,
            "ytick.labelsize": tick,
            "legend.fontsize": legend,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "xtick.major.width": 0.75,
            "ytick.major.width": 0.75,
            "lines.linewidth": 1.6,
            "lines.markersize": 4.4,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        })

    def load_json(rel_path: str) -> dict:
        p = res_dir / rel_path
        if not p.is_file():
            raise FileNotFoundError(f"Missing required result file: {p}")
        return json.loads(p.read_text(encoding="utf-8"))

    def panel_lbl(ax, label: str, title: str, x: float = -0.15, y: float = 1.05, fs: float = 12.2, pad: float = 8.0):
        ax.text(x, y, label, transform=ax.transAxes, fontweight="bold", fontsize=fs,
                va="bottom", ha="left", color="#111827")
        ax.set_title(title, loc="left", pad=pad)
        ax.tick_params(length=3.2, pad=2.5)

    def ygrid(ax):
        ax.grid(axis="y", color="#DCE2E6", linewidth=0.55, zorder=0)

    def clean_leg(ax, **kw):
        opts = dict(frameon=False, handlelength=1.7, handletextpad=0.45, borderaxespad=0.25)
        opts.update(kw)
        return ax.legend(**opts)

    def draw_matrix_vector(ax, A, rows, cols, fmt: str = ".3f", kind: str = "rate",
                           cell_fs: float = 10.2, cell_font: str = "Arial Narrow"):
        """Pure-vector matrix heatmap using Rectangle patches (imgs = 0)."""
        A = np.asarray(A, dtype=float)
        if np.isnan(A).any():
            raise ValueError("Unexpected NaN in matrix values (fail-closed)")
        if kind == "rate":
            cm = LinearSegmentedColormap.from_list("rate", ["#FAF4EF", "#E1EDF3", "#66A5C3", "#0072B2"])
            norm = Normalize(vmin=0.0, vmax=1.0)
        else:
            cm = plt.get_cmap("YlGnBu")
            norm = LogNorm(vmin=max(float(np.min(A)), 0.005), vmax=float(np.max(A)))

        nrows, ncols = A.shape
        for i in range(nrows):
            for j in range(ncols):
                v = A[i, j]
                fc = cm(norm(v))
                ax.add_patch(Rectangle(
                    (j - 0.5, i - 0.5), 1.0, 1.0,
                    facecolor=fc, edgecolor="white", linewidth=1.2, zorder=1,
                ))
                s = format(v, fmt)
                tcol = "white" if (v > 0.73 if kind == "rate" else norm(v) > 0.70) else P["black"]
                ax.text(j, i, s, ha="center", va="center", fontsize=cell_fs,
                        fontname=cell_font, color=tcol, zorder=3)

        ax.set_xlim(-0.5, ncols - 0.5)
        ax.set_ylim(nrows - 0.5, -0.5)
        ax.set_yticks(range(len(rows)), rows)
        ax.set_xticks(range(len(cols)), cols)
        ax.tick_params(axis="both", length=0, pad=4.5)
        for sp in ax.spines.values():
            sp.set_visible(False)

    outputs: list[Path] = []

    # ---- figure_05.pdf (6.55 x 7.30 in) ----
    set_rc_11(base=10.6, title=11.2, tick=10.0, legend=9.4)
    d2 = load_json("exp2_pareto_and_coverage.json")
    d2c = load_json("exp2c_surface_2d_calibration.json")
    d6 = load_json("exp6_end_to_end_ablation.json")

    fig = plt.figure(figsize=(6.55, 7.30))
    gs = fig.add_gridspec(3, 2, height_ratios=[0.92, 1.18, 1.08],
                          left=0.195, right=0.985, top=0.955, bottom=0.072, wspace=0.38, hspace=0.72)

    for ip, pval in enumerate([0.10, 0.15]):
        ax = fig.add_subplot(gs[0, ip])
        rr = [r for r in d2["pareto_comparison"] if "RotatedSurface" in r["code"] and abs(r["p"] - pval) < 1e-9]
        if not rr:
            raise ValueError(f"Empty pareto_comparison for p={pval}")
        for j, (field, lab, mk) in enumerate([
            ("radius_proxy_cr", "CR proxy", "o"),
            ("radius_proxy_pareto", "SOCP / EB proxy", "s"),
            ("radius_hoeffding_split", "Minimax / Hoeffding", "^"),
        ]):
            ax.loglog([r["N_eval"] for r in rr], [r[field] for r in rr], color=COL[j], marker=mk, label=lab)
        ax.set(xlabel="Evaluation shots", ylabel="Radius or proxy")
        ax.set_ylim(0.019, 0.95)
        ax.set_yticks([0.03, 0.1, 0.3, 0.6])
        ax.set_yticklabels(["0.03", "0.10", "0.30", "0.60"])
        ax.yaxis.set_minor_formatter(mpl.ticker.NullFormatter())
        ygrid(ax)
        panel_lbl(ax, "ab"[ip], f"Surface d=3, p={pval:.2f}", x=-0.20)
        if ip == 0:
            clean_leg(
                ax, loc="upper right", bbox_to_anchor=(1.02, 1.02),
                fontsize=9.2, frameon=True, facecolor="white", edgecolor="none",
                framealpha=0.96, handlelength=1.4, labelspacing=0.28,
            )

    ax = fig.add_subplot(gs[1, :])
    cells = [("R" + str(i + 1), r, "rep") for i, r in enumerate(d2["coverage_study"])] + [
        ("S" + str(i + 1), r, "surf")
        for i, r in enumerate(d2c["cells"] + [d2c["kappa0_honest_parity_check"], d2c["finite_cal_plugin_check"]])
    ]
    fields = [
        ("Proposed\n(no false cert.)", "proposed_soundness_rate", "proposed_2d_soundness"),
        ("Pauli oracle", "pauli_oracle_p_coverage", "pauli_oracle_coverage"),
        ("Scaled\nmagnetization", "simple_scaled_magnetization_soundness", "simple_scaled_magnetization_coverage"),
        ("Plug-in Wald", "plugin_gauge_wald_coverage", "plugin_gauge_wald_coverage"),
        ("Raw", "raw_unmitigated_eb_coverage", "raw_unmitigated_eb_coverage"),
        ("Proposed\n(certify rate)", "certify_rate", "proposed_2d_certify_rate"),
    ]
    A = []
    for _, fr, fsurf in fields:
        row_vals = []
        for cid, r, typ in cells:
            key = fr if typ == "rep" else fsurf
            if key not in r:
                raise KeyError(f"Missing key '{key}' in cell {cid} ({typ})")
            row_vals.append(float(r[key]))
        A.append(row_vals)

    draw_matrix_vector(
        ax, A, [f[0] for f in fields], [c[0] for c in cells],
        fmt=".3f", kind="rate", cell_fs=10.3, cell_font="Arial Narrow",
    )
    ax.tick_params(axis="x", labelsize=9.8)
    ax.tick_params(axis="y", labelsize=9.8)
    panel_lbl(ax, "c", "Complete split-calibration checks (point estimates)", x=-0.16)
    ax.axvline(7.5, color="white", lw=3.8, zorder=4)
    ax.axhline(4.5, color="white", lw=3.8, zorder=4)
    ax.text(0.0, -0.20, "R1–R8: repetition (1,000 trials each)   S1–S6: surface (500 each)",
            transform=ax.transAxes, fontsize=9.8, color="#334155")
    ax.text(0.0, -0.31, "S5: Pauli-only control; S6: finite-calibration stress. Keys in source data.",
            transform=ax.transAxes, fontsize=9.8, color="#334155")

    rows = d6["ablation_rows"]
    labs = ["Complete", "No gauge", "No tail objective", "No calibration",
            "No sym. frame", "No betting CS", "No drift monitor"]
    a = fig.add_subplot(gs[2, 0])
    b = fig.add_subplot(gs[2, 1])
    yy = np.arange(len(rows))
    for i, r in enumerate(rows):
        v = float(r["anytime_soundness"])
        lo, hi = float(r["anytime_soundness_ci95"][0]), float(r["anytime_soundness_ci95"][1])
        a.errorbar(v, i, xerr=[[v - lo], [hi - v]], fmt="o",
                   color=P["blue"] if i == 0 else P["gray"], capsize=2.8, lw=1.4, ms=4.8)
        for j, (field, col, mk) in enumerate([
            ("mean_certified_half_width_pre_drift", P["blue"], "o"),
            ("mean_certified_half_width_final", P["orange"], "s"),
        ]):
            b.plot(float(r[field]), i + (j - 0.5) * 0.20, mk, color=col, ms=4.8)
    a.axvline(0.95, color=P["red"], ls="--", lw=1.1)
    a.set(yticks=yy, yticklabels=labs, xlim=(0.50, 1.02), xlabel="No false cert. fraction")
    a.invert_yaxis()
    panel_lbl(a, "d", "Ablation: soundness", x=-0.22, y=1.15, pad=22)
    ygrid(a)

    b.set(yticks=yy, yticklabels=[""] * len(rows), xlabel="Mean half-width", xlim=(0.0, 0.48))
    b.invert_yaxis()
    panel_lbl(b, "e", "Ablation: width", x=-0.16, y=1.15, pad=22)
    ygrid(b)
    clean_leg(
        b,
        handles=[
            Line2D([], [], marker="o", color=P["blue"], ls="", ms=5.0, label="Before change"),
            Line2D([], [], marker="s", color=P["orange"], ls="", ms=5.0, label="At stopping"),
        ],
        loc="lower left", bbox_to_anchor=(-0.05, 1.00), ncol=2,
        columnspacing=0.9, handletextpad=0.3, fontsize=9.3,
    )

    p5 = out_dir / "figure_05.pdf"
    fig.savefig(p5, format="pdf", facecolor="white")
    plt.close(fig)
    outputs.append(p5)

    # ---- figure_07.pdf (6.95 x 7.42 in, 4 pure-vector heatmaps) ----
    set_rc_11(base=10.6, title=11.4, tick=10.0, legend=9.6)
    d5 = load_json("exp5_ftqc_circuit_level.json")
    d7 = load_json("exp7_ibm_calibrated_inhomogeneous.json")

    fig = plt.figure(figsize=(6.95, 7.42))
    gs = fig.add_gridspec(4, 1, height_ratios=[1.02, 1.02, 1.02, 0.68],
                          left=0.175, right=0.985, top=0.966, bottom=0.146, hspace=1.32)

    rows_s = d5["surface_code_mwpm_results"] + d5["surface_code_equator_results"] + d5["qldpc_bposd_results"]
    scens = {
        "clean_no_leak": "clean",
        "moderate_leak": "leak",
        "high_noise_and_leak": "high",
        "neg_control_unmodeled_logical_rot": "rot.",
        "equator_coherent_residual": "equat.",
    }
    codes = [("L" if "qLDPC" in r["code"] else "S" + str(r["d"])) + " " + scens[r["scenario"]] for r in rows_s]
    methods = [("Raw", "raw"), ("Pauli", "pauli"), ("Passive", "tier1"), ("Witness", "tier2"), ("Trap model", "tier3")]

    for ip, (suffix, title, kind) in enumerate([
        ("coverage", "Surface and qLDPC tests: coverage", "rate"),
        ("radius_mean", "Surface and qLDPC tests: mean radius", "radius"),
    ]):
        ax = fig.add_subplot(gs[ip, 0])
        A_m = [[float(r[key + "_" + suffix]) for r in rows_s] for _, key in methods]
        draw_matrix_vector(ax, A_m, [x[0] for x in methods], codes, fmt=".3f", kind=kind,
                           cell_fs=10.8, cell_font="Arial Narrow")
        if kind == "radius":
            ax.text(0.995, 1.07, f"Log colors: {np.min(A_m):.3g}–{np.max(A_m):.3g}",
                    ha="right", va="bottom", transform=ax.transAxes, fontsize=10.0, color="#334155")
        ax.tick_params(axis="x", labelrotation=42, labelsize=9.8, pad=3.5)
        for lbl_t in ax.get_xticklabels():
            lbl_t.set_ha("right")
        ax.tick_params(axis="y", labelsize=10.2)
        panel_lbl(ax, "ab"[ip], title, x=-0.16, y=1.06, fs=12.8, pad=7.0)
        ax.axvline(9.5, color="white", lw=3.8, zorder=4)

    rows7, cols7 = [], []
    for backend in ["fake_fez", "fake_torino", "fake_sherbrooke"]:
        rr = (
            [r for r in d7["level1_exact_5qutrit_chains"] if r["backend"] == backend]
            + [r for r in d7["level2_inhomogeneous_stim_surface"] if r["backend"] == backend]
        )
        rows7 += rr
        pre = {"fake_fez": "F", "fake_torino": "T", "fake_sherbrooke": "E"}[backend]
        tier_map = {"best": "best", "median": "med.", "tail": "tail"}
        cols7 += [pre + " " + ("5q " + tier_map[r["chain_tier"].split("_")[0]] if "chain_tier" in r else "S" + str(r["d"]))
                  for r in rr]

    mm = [
        ("Proposed", "proposed_soundness", "proposed_uncapped_mean_radius"),
        ("Pauli", "pauli_solem_coverage", "pauli_solem_mean_radius"),
        ("Wald", "plugin_wald_coverage", "plugin_wald_mean_radius"),
    ]
    for ip, (idx, title, kind) in enumerate([
        (1, "IBM-calibrated simulation: soundness / coverage", "rate"),
        (2, "IBM-calibrated simulation: mean radius", "radius"),
    ]):
        ax = fig.add_subplot(gs[2 + ip, 0])
        A_m = [[float(r[item[idx]]) for r in rows7] for item in mm]
        if ip == 0:
            A_m.append([float(r["proposed_certify_rate"]) for r in rows7])
        row_labs = ["Prop.\n(no false)", "Pauli", "Wald", "Prop.\n(certify)"] if ip == 0 else ["Proposed", "Pauli", "Wald"]
        draw_matrix_vector(ax, A_m, row_labs, cols7, fmt=".3f", kind=kind, cell_fs=10.8, cell_font="Arial Narrow")
        if kind == "radius":
            ax.text(0.995, 1.09, f"Log colors: {np.min(A_m):.3g}–{np.max(A_m):.3g}",
                    ha="right", va="bottom", transform=ax.transAxes, fontsize=10.0, color="#334155")
        ax.tick_params(axis="x", labelrotation=42, labelsize=9.8, pad=3.5)
        for lbl_t in ax.get_xticklabels():
            lbl_t.set_ha("right")
        ax.tick_params(axis="y", labelsize=9.8)
        for lbl_y in ax.get_yticklabels():
            lbl_y.set_linespacing(0.88)
        panel_lbl(ax, "cd"[ip], title, x=-0.16, y=1.06, fs=12.8, pad=7.0)
        ax.axvline(4.5, color="white", lw=3.8, zorder=4)
        ax.axvline(9.5, color="white", lw=3.8, zorder=4)
        if ip == 0:
            ax.axhline(2.5, color="white", lw=3.8, zorder=4)

    fig.text(
        0.175, 0.010,
        "S: rotated surface code; L: HGP [[18,2,3]]. F/T/E: FakeFez / FakeTorino / FakeSherbrooke.\n"
        "All 30 configurations are simulations. Rate cells use 0–1; radius colors use a log scale.",
        fontsize=9.8, color="#334155", linespacing=1.28,
    )

    p7 = out_dir / "figure_07.pdf"
    fig.savefig(p7, format="pdf", facecolor="white")
    plt.close(fig)
    outputs.append(p7)

    # ---- figure_08.pdf (6.35 x 6.50 in, pure-vector colorbar in Panel a) ----
    set_rc_11(base=10.6, title=11.0, tick=10.0, legend=9.4)
    scout = load_json("qpu_raw/tuna17_full_chip_scout.json")
    exp8 = load_json("exp8_tuna17_real_qpu.json")

    C_BLUE = "#0072B2"
    C_BLUE_BG = "#E6F3FB"
    C_VERM = "#D55E00"
    C_VERM_BG = "#FDECE8"
    C_AMBER = "#E69F00"
    C_RED = "#C0292B"
    C_SLATE = "#5F6B7A"
    C_LIGHT_EDGE = "#CBD5E1"
    C_INK = "#1E293B"

    RAW_POS = {
        0: (0.0, 2.0), 1: (1.0, 3.0), 2: (1.0, 1.0), 3: (1.0, -1.0),
        4: (2.0, 2.0), 5: (2.0, 0.0), 6: (2.0, -2.0), 7: (3.0, 3.0),
        8: (3.0, 1.0), 9: (3.0, -1.0), 10: (4.0, 4.0), 11: (4.0, 2.0),
        12: (4.0, 0.0), 13: (5.0, 3.0), 14: (5.0, 1.0), 15: (5.0, -1.0),
        16: (6.0, 0.0),
    }
    TUNA17_EDGES = sorted({
        tuple(sorted(e))
        for e in [
            (0, 1), (0, 2), (1, 4), (2, 4), (4, 7), (4, 8),
            (2, 5), (3, 5), (5, 8), (5, 9), (3, 6), (6, 9),
            (7, 10), (10, 13), (7, 11), (8, 11), (11, 13), (11, 14),
            (8, 12), (9, 12), (12, 14), (12, 15), (14, 16), (15, 16),
        ]
    })
    SWEET_D3_EDGES = {tuple(sorted(e)) for e in [(2, 0), (2, 4)]}
    SWEET_D5_EXT = {tuple(sorted(e)) for e in [(4, 1), (4, 8)]}
    OFF_D3_EDGES = {tuple(sorted(e)) for e in [(5, 3), (5, 9)]}
    OFF_D5_EXT = {tuple(sorted(e)) for e in [(3, 6), (9, 12)]}
    SWEET_Q = {2, 0, 4, 1, 8}
    OFF_Q = {5, 3, 9, 6, 12}
    HUB_Q = {2, 5}

    p10_pct = np.array(scout["p1_given_0"], dtype=float) * 100.0
    p01_pct = np.array(scout["p0_given_1"], dtype=float) * 100.0
    max_ro_pct = np.maximum(p10_pct, p01_pct)
    ro_cmap = LinearSegmentedColormap.from_list(
        "scout_ro", ["#F8FAFC", "#DCEEFB", "#8EC5E8", "#F6C270", "#E87A3E", "#B91C1C"]
    )
    ro_norm = Normalize(vmin=0.0, vmax=17.5)

    fig = plt.figure(figsize=(6.35, 6.50))
    gs = GridSpec(
        3, 2, figure=fig,
        height_ratios=[1.26, 0.76, 0.78],
        width_ratios=[1.08, 1.0],
        left=0.115, right=0.98, top=0.955, bottom=0.082,
        hspace=0.76, wspace=0.44,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])
    ax_e = fig.add_subplot(gs[2, 0])
    ax_f = fig.add_subplot(gs[2, 1])

    # Panel a: Tuna-17 topology + 100% pure-vector colorbar
    ax_a.set_aspect("equal")
    ax_a.axis("off")
    ax_a.add_patch(Polygon(
        [(-0.44, 2.0), (1.0, 3.48), (2.28, 2.48), (3.44, 1.0), (1.98, 0.70), (0.96, 0.52)],
        closed=True, facecolor=C_BLUE_BG, edgecolor=C_BLUE, lw=0.85, ls=":", alpha=0.68, zorder=0,
    ))
    ax_a.add_patch(Polygon(
        [(0.52, -1.0), (1.96, 0.48), (4.48, 0.0), (3.16, -1.42), (2.0, -2.48)],
        closed=True, facecolor=C_VERM_BG, edgecolor=C_VERM, lw=0.85, ls=":", alpha=0.68, zorder=0,
    ))

    for u, v in TUNA17_EDGES:
        x0, y0 = RAW_POS[u]
        x1, y1 = RAW_POS[v]
        e = (u, v)
        if e in SWEET_D3_EDGES:
            ax_a.plot([x0, x1], [y0, y1], color=C_BLUE, lw=2.6, solid_capstyle="round", zorder=2)
        elif e in SWEET_D5_EXT:
            ax_a.plot([x0, x1], [y0, y1], color=C_BLUE, lw=2.1, ls=(0, (3.2, 1.8)), dash_capstyle="round", zorder=2)
        elif e in OFF_D3_EDGES:
            ax_a.plot([x0, x1], [y0, y1], color=C_VERM, lw=2.6, solid_capstyle="round", zorder=2)
        elif e == (3, 6):
            ax_a.plot([x0, x1], [y0, y1], color="#FECACA", lw=6.0, solid_capstyle="round", zorder=1.8)
            ax_a.plot([x0, x1], [y0, y1], color=C_RED, lw=2.4, ls=(0, (3.0, 1.5)), dash_capstyle="round", zorder=2.5)
        elif e in OFF_D5_EXT:
            ax_a.plot([x0, x1], [y0, y1], color=C_VERM, lw=2.1, ls=(0, (3.2, 1.8)), dash_capstyle="round", zorder=2)
        else:
            ax_a.plot([x0, x1], [y0, y1], color=C_LIGHT_EDGE, lw=1.0, zorder=1)

    node_r = 0.35
    for q, (x, y) in RAW_POS.items():
        err = max_ro_pct[q]
        fill = ro_cmap(ro_norm(err))
        if q in SWEET_Q:
            ec, elw = C_BLUE, (1.65 if q in HUB_Q else 1.25)
        elif q in OFF_Q:
            ec, elw = (C_RED if q == 6 else C_VERM), (1.75 if q in HUB_Q or q == 6 else 1.25)
        else:
            ec, elw = "#94A3B8", 0.9
        if q in HUB_Q:
            ax_a.add_patch(Circle((x, y), radius=node_r + 0.10, facecolor="none", edgecolor=ec, lw=1.0, zorder=3.5))
        ax_a.add_patch(Circle((x, y), radius=node_r, facecolor=fill, edgecolor=ec, lw=elw, zorder=4))
        txt_col = "#FFFFFF" if err >= 11.0 else C_INK
        ax_a.text(x, y, f"{q}", ha="center", va="center", fontsize=9.8, fontname="Arial Narrow",
                  fontweight="bold", color=txt_col, zorder=5)

    def topo_arrow(p0, p1, col, rad=0.0):
        arr = FancyArrowPatch(
            p0, p1,
            arrowstyle="-|>,head_length=4.5,head_width=2.6",
            connectionstyle=f"arc3,rad={rad}",
            color=col, lw=1.05, mutation_scale=1.0, shrinkA=0.0, shrinkB=0.0, zorder=6,
        )
        ax_a.add_patch(arr)

    ax_a.text(-2.85, 5.88, "Cleaner {2,0,4,1,8}\n0 SWAP (Hub Q2)",
              ha="left", va="top", fontsize=9.4, fontname="Arial Narrow", fontweight="bold", color=C_BLUE,
              bbox=dict(boxstyle="round,pad=0.22", fc="#F5FAFF", ec=C_BLUE, lw=0.75), zorder=6)
    ax_a.text(2.40, -4.18, "Degraded {5,3,9,6,12} | 0 SWAP (Hub Q5)",
              ha="center", va="bottom", fontsize=9.4, fontname="Arial Narrow", fontweight="bold", color=C_VERM,
              bbox=dict(boxstyle="round,pad=0.22", fc="#FFF7F3", ec=C_VERM, lw=0.75), zorder=6)
    ax_a.text(-2.85, -1.10, "Edge (3,6):\n+41.4%\nQ6: 16.4%",
              ha="left", va="center", fontsize=9.4, fontname="Arial Narrow", fontweight="bold", color=C_RED,
              bbox=dict(boxstyle="round,pad=0.20", fc="#FEF2F2", ec=C_RED, lw=0.75), zorder=6)
    topo_arrow((-0.40, -1.30), (1.35, -1.55), C_RED, rad=0.10)
    ax_a.text(3.78, -1.78, "Q9: 11.6%", ha="left", va="center", fontsize=9.4,
              fontname="Arial Narrow", fontweight="bold", color=C_SLATE, zorder=6)
    topo_arrow((3.74, -1.62), (3.34, -1.24), C_SLATE)

    ax_a.set_xlim(-3.05, 6.75)
    ax_a.set_ylim(-4.40, 6.08)
    ax_a.set_title("Tuna-17 topology & scout", loc="left", pad=6)

    # Pure-vector colorbar replacing plt.colorbar(sm, ...) (imgs = 0!)
    cax = inset_axes(ax_a, width="84%", height="5.2%", loc="lower center",
                     bbox_to_anchor=(0.0, -0.08, 1.0, 1.0), bbox_transform=ax_a.transAxes, borderpad=0)
    draw_vector_colorbar_h(
        cax, ro_cmap, ro_norm, vmin=0.0, vmax=17.5,
        ticks=[0, 4, 8, 12, 16], n_steps=140,
        tick_pos="bottom", tick_fs=9.6, tick_pad=1.5,
        label=r"Scout max($P(1|0),P(0|1)$) (%)", label_fs=9.6, label_pad=2.5,
    )

    leg_handles = [
        Line2D([0], [0], color=C_INK, lw=2.3, ls="-", label=r"$d_X=3$"),
        Line2D([0], [0], color=C_INK, lw=2.0, ls=(0, (3.2, 1.8)), label=r"$d_X=5$"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#FFFFFF", markeredgecolor=C_INK,
               ms=5.5, markeredgewidth=1.2, label="Hub"),
    ]
    ax_a.legend(handles=leg_handles, loc="upper center", bbox_to_anchor=(0.50, -0.255),
                ncol=3, frameon=False, fontsize=9.6, handlelength=1.4, columnspacing=0.8, handletextpad=0.35)

    # Panel b: Coverage & abstention
    labels_b, counts_b = [], []
    for region, rlab in [("off_sweet_spot", "Off"), ("sweet_spot", "Sweet")]:
        rr = [(cid, r) for cid, r in exp8[region]["per_circuit"].items()
              if "tier2_twirl" not in cid and "neg_control_phi" not in cid]
        for key, name in [("master_41", "Padding"), ("pareto_ours", "No pad."), ("pauli_solem", "Pauli"), ("raw", "Raw")]:
            cov, abst, uncov = 0, 0, 0
            for cid, r in rr:
                x = r[key]
                if "status" in x and x["status"] == "ABSTAIN":
                    abst += 1
                elif "covered" in x:
                    if x["covered"]:
                        cov += 1
                    else:
                        uncov += 1
                elif "sound" in x:
                    if x["sound"]:
                        cov += 1
                    else:
                        uncov += 1
                else:
                    raise KeyError(f"Missing coverage/soundness status in {region}/{cid}/{key}")
            labels_b.append(f"{rlab} / {name}")
            counts_b.append((cov, abst, uncov))

    y_b = np.arange(len(labels_b))
    for i, (cov, abst, uncov) in enumerate(counts_b):
        tot = cov + abst + uncov
        fc, fa, fu = cov / tot, abst / tot, uncov / tot
        if cov > 0:
            ax_b.barh(i, fc, height=0.68, color=C_BLUE, edgecolor="white", lw=0.6)
            ax_b.text(fc / 2, i, str(cov), ha="center", va="center", color="white", fontsize=9.8, fontweight="bold")
        if abst > 0:
            ax_b.barh(i, fa, left=fc, height=0.68, color=C_AMBER, edgecolor="white", lw=0.6)
            ax_b.text(fc + fa / 2, i, str(abst), ha="center", va="center", color=C_INK, fontsize=9.8, fontweight="bold")
        if uncov > 0:
            ax_b.barh(i, fu, left=fc + fa, height=0.68, color=C_VERM, edgecolor="white", lw=0.6)
            ax_b.text(fc + fa + fu / 2, i, str(uncov), ha="center", va="center", color="white", fontsize=9.8, fontweight="bold")
    ax_b.set_yticks(y_b)
    ax_b.set_yticklabels(labels_b, fontsize=9.8)
    ax_b.set_xlim(0.0, 1.0)
    ax_b.set_xlabel("Fraction of conditions")
    ax_b.set_title("Coverage & abstention (26)", loc="left", pad=6)
    ax_b.legend(
        handles=[
            mpatches.Patch(facecolor=C_BLUE, label="Covered"),
            mpatches.Patch(facecolor=C_AMBER, label="Abstain"),
            mpatches.Patch(facecolor=C_VERM, label="Uncov."),
        ],
        loc="upper center", bbox_to_anchor=(0.48, -0.22), ncol=3, frameon=False,
        fontsize=9.6, handlelength=1.1, columnspacing=0.75, handletextpad=0.35,
    )

    # Panel c: Sign-sensitive logical response
    sf_items = [
        ("Sweet / d3", exp8["sweet_spot"]["theorem1_sign_flip"]["d3_plus_iY"]),
        ("Sweet / d5", exp8["sweet_spot"]["theorem1_sign_flip"]["d5_plus_iY"]),
        ("Off / d3", exp8["off_sweet_spot"]["theorem1_sign_flip"]["d3_plus_iY"]),
        ("Off / d5", exp8["off_sweet_spot"]["theorem1_sign_flip"]["d5_plus_iY"]),
    ]
    x_c = np.arange(len(sf_items))
    ax_c.scatter(x_c - 0.16, [d["raw_split_gap"] for _, d in sf_items], s=32, color=C_SLATE, marker="o", label="Raw", zorder=3)
    ax_c.scatter(x_c, [d["pauli_split_gap"] for _, d in sf_items], s=32, color=C_AMBER, marker="s", label="Pauli", zorder=3)
    for i, (_, d) in enumerate(sf_items):
        val = d["pareto_split_gap"]
        if val is not None:
            ax_c.scatter(x_c[i] + 0.16, val, s=36, color=C_BLUE, marker="^", label="Gauge" if i == 0 else None, zorder=3)
    ax_c.text(3.40, 0.56, "Gauge: abstain", rotation=90, ha="center", va="center",
              fontsize=9.2, color=C_BLUE, fontweight="bold")
    ax_c.set_xticks(x_c)
    ax_c.set_xticklabels([k for k, _ in sf_items], rotation=22, ha="right", fontsize=9.8)
    ax_c.set_xlim(-0.5, 3.74)
    ax_c.set_ylim(-0.05, 1.18)
    ax_c.set_ylabel("Sign gap")
    ax_c.set_title("Sign-sensitive response", loc="left", pad=6)
    ygrid(ax_c)
    clean_leg(ax_c, loc="upper left", fontsize=9.6)

    # Panel d: Frame-setting test
    tw = exp8["sweet_spot"]["theorem3_tier2_twirl"]
    for i, (dk, col, mk) in enumerate([("d3", C_BLUE, "o"), ("d5", C_AMBER, "s")]):
        gap, se, zsc = float(tw[dk]["witness_gap"]), float(tw[dk]["witness_se"]), float(tw[dk]["witness_z_score"])
        ax_d.errorbar(i, gap, yerr=se, fmt=mk, color=col, ms=6.0, capsize=4.0, lw=1.5, zorder=3)
        ax_d.text(i, gap + se + 0.025, f"{zsc:.2f} SE", ha="center", va="bottom",
                  fontsize=9.8, color=C_INK, fontweight="bold")
    ax_d.set_xticks([0, 1])
    ax_d.set_xticklabels(["Rep. d=3", "Rep. d=5"], fontsize=9.8)
    ax_d.set_xlim(-0.5, 1.5)
    ax_d.set_ylim(0.0, 0.43)
    ax_d.set_ylabel("Frame diff.")
    ax_d.set_title("Frame test (0 added 2Q)", loc="left", pad=6)
    ygrid(ax_d)

    # Panel e: Logical-rotation control
    nc = exp8["sweet_spot"]["theorem3b_negative_controls"]
    ideal_s = float(nc["d3"]["ideal_shift"])
    ax_e.axhline(ideal_s, color=C_SLATE, ls="--", lw=1.1, zorder=1)
    ax_e.text(0.002, ideal_s + 0.014, r"Ideal: $\sin(0.24)$", fontsize=9.6, color=C_SLATE)
    ax_e.scatter(nc["d3"]["tv_syndrome_nc_vs_clean"], nc["d3"]["observed_pareto_shift"], s=44, color=C_BLUE, marker="o", zorder=3)
    ax_e.text(nc["d3"]["tv_syndrome_nc_vs_clean"] + 0.002, nc["d3"]["observed_pareto_shift"] + 0.006,
              "d=3", fontsize=9.8, color=C_INK, fontweight="bold")
    ax_e.scatter(nc["d5"]["tv_syndrome_nc_vs_clean"], nc["d5"]["observed_pareto_shift"], s=44, color=C_AMBER, marker="s", zorder=3)
    ax_e.text(nc["d5"]["tv_syndrome_nc_vs_clean"] + 0.002, nc["d5"]["observed_pareto_shift"] - 0.005,
              "d=5", fontsize=9.8, color=C_INK, fontweight="bold", va="center")
    ax_e.set_xlim(0.0, 0.05)
    ax_e.set_ylim(0.0, 0.34)
    ax_e.set_xlabel("Syndrome TV distance")
    ax_e.set_ylabel("Logical shift")
    ax_e.set_title(r"Rotation control ($\phi=0.12$)", loc="left", pad=6)
    ygrid(ax_e)

    # Panel f: Cross-patch replay
    dr = exp8["cross_region_flux_drift_test"]
    thr = float(dr["drift_threshold_log"])
    ax_f.axvline(dr["changepoint_t0"], color="#64748B", ls=":", lw=1.1, zorder=1)
    ax_f.axhline(thr, color=C_VERM, ls="--", lw=1.15, label=r"Thresh. $\log 100$", zorder=1)
    for idx_ctrl, (_, ctrl) in enumerate(exp8["sweet_spot"]["theorem4_temporal_drift"].items()):
        ax_f.plot(ctrl["check_times"], ctrl["log_E_trajectory"], color="#94A3B8", lw=1.05, alpha=0.85,
                  label="Controls (4)" if idx_ctrl == 0 else None, zorder=2)
    ax_f.plot(dr["check_times"], dr["log_E_trajectory"], color=C_BLUE, lw=2.0, label="Stitched", zorder=3)
    ax_f.scatter([dr["tau_drift"]], [thr], s=42, color=C_VERM, zorder=4)
    ax_f.text(
        -75, 108,
        f"Alarm: {dr['tau_drift']:,}\nDelay: {dr['detection_delay_shots']}",
        ha="left", va="top", fontsize=8.8, fontname="Arial Narrow", color=C_INK, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#CBD5E1", lw=0.75),
        zorder=6,
    )
    ax_f.set_xlim(-145, 3160)
    ax_f.set_ylim(-24, 116)
    ax_f.set_yticks([0, 40, 80])
    ax_f.set_xlabel("Replayed shot position")
    ax_f.set_ylabel(r"Drift, $\log E_t$")
    ax_f.set_title("Cross-patch replay", loc="left", pad=6)
    ygrid(ax_f)
    leg_f = ax_f.legend(
        loc="upper left", bbox_to_anchor=(0.375, 1.01), fontsize=8.5,
        handlelength=1.10, handletextpad=0.35, labelspacing=0.19, borderpad=0.22,
        frameon=True, facecolor="white", edgecolor="#CBD5E1", framealpha=1.0,
    )
    leg_f.get_frame().set_linewidth(0.75)
    leg_f.set_zorder(7)

    for ax_p, letter, dx_lbl, dy_lbl in [
        (ax_a, "a", -0.08, 1.12), (ax_b, "b", -0.36, 1.12),
        (ax_c, "c", -0.22, 1.18), (ax_d, "d", -0.22, 1.18),
        (ax_e, "e", -0.22, 1.18), (ax_f, "f", -0.22, 1.18),
    ]:
        ax_p.text(dx_lbl, dy_lbl, letter, transform=ax_p.transAxes,
                  fontsize=12.6, fontweight="bold", va="top", color="#0F172A")

    p8 = out_dir / "figure_08.pdf"
    fig.savefig(p8, format="pdf", facecolor="white")
    plt.close(fig)
    outputs.append(p8)
    return outputs


def main() -> None:
    generated = [
        build_09_fig1(),
        build_06_fig1(),
        build_03_fig1(),
        build_10_fig3(),
        *build_11_figs_05_07_08(),
    ]
    for p in generated:
        print(f"GENERATED: {p}")


if __name__ == "__main__":
    main()

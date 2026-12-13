from pathlib import Path
import sys
import pandas as pd
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
PAPER_DIR = HERE.parents[1]
STUDIO_V2 = PAPER_DIR.parent / "_SHARED_Q1_STUDIO_V2"
sys.path.insert(0, str(STUDIO_V2))

from q1_figure_kit import OI, apply_style, export_figure, add_clean_lateral_callout, place_top_legend, style_axes  # noqa: E402


def main() -> None:
    apply_style("springer_snjnl", base_font=10.0, title_font=10.4, tick_font=9.5, legend_font=9.0)
    csv_path = HERE / "plot_data.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing required plot_data.csv: {csv_path}")
    df = pd.read_csv(csv_path)
    for col in ("condition", "tau_g_ns", "worst_input_peak_leak", "fidelity"):
        if col not in df.columns or df[col].isna().any():
            raise ValueError(f"Missing or NaN column '{col}' in {csv_path}")

    # Calibrated for Springer sn-jnl (0.98 * 373.7 pt = 366.2 pt = 5.086 in -> scale ~ 0.98)
    fig, ax = plt.subplots(1, 2, figsize=(5.25, 3.25), constrained_layout=True)

    styles = [
        ("moderate", OI["blue"], "o", "-", r"Moderate ($T_1=60\,\mu$s, $T_\phi=80\,\mu$s)"),
        ("stress", OI["vermilion"], "s", "--", r"Stress ($T_1=30\,\mu$s, $T_\phi=40\,\mu$s)"),
    ]
    for cond, col, mk, ls, lbl in styles:
        sub = df[df["condition"] == cond].sort_values("tau_g_ns")
        if sub.empty:
            raise ValueError(f"Empty slice for condition '{cond}'")
        ax[0].plot(sub["tau_g_ns"], sub["worst_input_peak_leak"], color=col, marker=mk,
                   ls=ls, ms=4.8, lw=1.9, label=lbl)
        ax[1].plot(sub["tau_g_ns"], sub["fidelity"], color=col, marker=mk,
                   ls=ls, ms=4.8, lw=1.9, label=lbl)

    style_axes(ax[0])
    ax[0].axhline(1e-3, color=OI["vermilion"], ls=":", lw=1.4, label=r"Peak budget $L=10^{-3}$")
    ax[0].axvline(48, color=OI["green"], ls="-.", lw=1.35, label=r"Admissible $\tau_g=48\,$ns")
    ax[0].scatter([48], [9.772e-4], color=OI["green"], s=54, zorder=5, edgecolor="white", lw=0.9)
    # Place 48 ns callout cleanly to the LEFT of the vertical x=48 line in open upper-middle whitespace!
    add_clean_lateral_callout(
        ax[0], xy=(48, 9.772e-4), xytext=(44.2, 2.2e-2),
        text="48 ns\n" + r"($9.77\times 10^{-4}$)",
        color=OI["green"], side="left", ha="right", multialignment="center", shrinkB=5.5, fontsize=9.0,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=OI["green"], lw=0.85, alpha=1.0),
    )
    add_clean_lateral_callout(
        ax[0], xy=(40, 1.407e-3), xytext=(22.0, 4.8e-4),
        text="40 ns unsafe\n" + r"($1.41\times 10^{-3}$)",
        color=OI["vermilion"], side="left", ha="center", shrinkB=5.5, fontsize=9.0, bold=False,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=OI["vermilion"], lw=0.85, alpha=1.0),
    )
    ax[0].set_yscale("log")
    ax[0].set_ylim(2.0e-4, 1.2e-1)
    ax[0].set_xlabel(r"DRAG gate duration $\tau_g$ (ns)")
    ax[0].set_ylabel(r"Worst-input peak $\Lambda_1^{\mathrm{peak}}$")
    ax[0].set_title("(a) Transient peak leakage", loc="left")

    style_axes(ax[1])
    ax[1].axvline(48, color=OI["green"], ls="-.", lw=1.35)
    ax[1].axhline(0.99, color=OI["vermilion"], ls=":", lw=1.4)
    ax[1].scatter([48, 48], [0.999300, 0.998600], color=OI["green"], s=44, zorder=5, edgecolor="white", lw=0.8)
    white_mask = dict(fc="white", alpha=1.0, ec="none", pad=1.5)
    ax[1].text(50.6, 0.99940, "0.9993", fontsize=9.0, color=OI["blue"], bbox=white_mask, zorder=6)
    ax[1].text(50.6, 0.99866, "0.9986", fontsize=9.0, color=OI["vermilion"], bbox=white_mask, zorder=6)
    ax[1].text(5.8, 0.99795, r"Floor $F_e \geq 0.99$ (all)", fontsize=8.8, color=OI["slate"], bbox=white_mask, zorder=6)
    ax[1].set_ylim(0.9978, 1.00010)
    ax[1].set_xlabel(r"DRAG gate duration $\tau_g$ (ns)")
    ax[1].set_ylabel(r"Entanglement fidelity $F_e$")
    ax[1].set_title("(b) Executed gate quality", loc="left")

    place_top_legend(fig, ncol=2, fontsize=8.8, columnspacing=0.8, handlelength=1.6, handletextpad=0.35)

    export_figure(
        fig, HERE, "fig2",
        overleaf_pdf=PAPER_DIR / "overleaf_package" / "fig2.pdf",
        source_csvs=[HERE / "plot_data.csv"],
        preset="springer_snjnl",
        notes="V3 print-size calibrated (sn-jnl) DRAG pulse duration sweep for peak leakage and fidelity.",
    )


if __name__ == "__main__":
    main()

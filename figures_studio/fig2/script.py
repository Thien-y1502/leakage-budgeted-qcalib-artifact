from pathlib import Path
import sys
import pandas as pd
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
PAPER_DIR = HERE.parents[1]
STUDIO_V2 = PAPER_DIR.parent / "_SHARED_Q1_STUDIO_V2"
sys.path.insert(0, str(STUDIO_V2))

from q1_figure_kit import OI, apply_style, export_figure, ortho_callout, style_axes  # noqa: E402


def main() -> None:
    apply_style("springer_snjnl", base_font=9.8, title_font=10.3, tick_font=9.2, legend_font=9.0)
    df = pd.read_csv(HERE / "plot_data.csv")

    fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.95))
    fig.subplots_adjust(wspace=0.28, top=0.78, bottom=0.16, left=0.09, right=0.98)

    styles = [
        ("moderate", OI["blue"], "o", "-", r"Moderate noise ($T_1=60\,\mu$s, $T_\phi=80\,\mu$s)"),
        ("stress", OI["vermilion"], "s", "--", r"Stress noise ($T_1=30\,\mu$s, $T_\phi=40\,\mu$s)"),
    ]
    for cond, col, mk, ls, lbl in styles:
        sub = df[df["condition"] == cond].sort_values("tau_g_ns")
        ax[0].plot(sub["tau_g_ns"], sub["worst_input_peak_leak"], color=col, marker=mk,
                   ls=ls, ms=5.0, lw=2.0, label=lbl)
        ax[1].plot(sub["tau_g_ns"], sub["fidelity"], color=col, marker=mk,
                   ls=ls, ms=5.0, lw=2.0, label=lbl)

    style_axes(ax[0])
    ax[0].axhline(1e-3, color=OI["vermilion"], ls=":", lw=1.5, label=r"Peak budget $L=10^{-3}$")
    ax[0].axvline(48, color=OI["green"], ls="-.", lw=1.4, label=r"Shortest admissible $\tau_g=48\,$ns")
    ax[0].scatter([48], [9.772e-4], color=OI["green"], s=60, zorder=5, edgecolor="white", lw=1.0)
    ortho_callout(ax[0], "48 ns\n(9.77e-4)", xy=(48, 9.772e-4), xytext=(55.5, 3.6e-3),
                  color=OI["green"], mode="vh", fontsize=9.0)
    ortho_callout(ax[0], "40 ns unsafe\n(1.41e-3)", xy=(40, 1.407e-3), xytext=(22.0, 5.2e-4),
                  color=OI["vermilion"], mode="vh", fontsize=8.8, bold=False)
    ax[0].set_yscale("log")
    ax[0].set_xlabel(r"DRAG gate duration $\tau_g$ (ns)")
    ax[0].set_ylabel(r"Worst-input peak leakage $\Lambda_1^{\mathrm{peak}}$")
    ax[0].set_title("(a) Transient peak leakage", loc="left")

    style_axes(ax[1])
    ax[1].axvline(48, color=OI["green"], ls="-.", lw=1.4)
    ax[1].axhline(0.99, color=OI["vermilion"], ls=":", lw=1.5)
    ax[1].scatter([48, 48], [0.999300, 0.998600], color=OI["green"], s=48, zorder=5, edgecolor="white", lw=0.9)
    ax[1].text(49.5, 0.99935, "0.9993", fontsize=9.0, color=OI["blue"])
    ax[1].text(49.5, 0.99863, "0.9986", fontsize=9.0, color=OI["vermilion"])
    ax[1].text(10, 0.99792, r"Fidelity floor $F_e \geq 0.99$ (satisfied on full grid)", fontsize=8.8, color=OI["slate"])
    ax[1].set_ylim(0.9978, 1.00008)
    ax[1].set_xlabel(r"DRAG gate duration $\tau_g$ (ns)")
    ax[1].set_ylabel(r"Entanglement fidelity $F_e$")
    ax[1].set_title("(b) Executed gate quality", loc="left")

    handles, labels = ax[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.52, 0.98),
               ncol=2, frameon=True)

    export_figure(
        fig, HERE, "fig2",
        overleaf_pdf=PAPER_DIR / "overleaf_package" / "fig2.pdf",
        source_csvs=[HERE / "plot_data.csv"],
        preset="springer_snjnl",
        notes="DRAG pulse duration sweep for peak leakage and entanglement fidelity.",
    )


if __name__ == "__main__":
    main()

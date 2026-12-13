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
    # Exact sn-jnl width (5.086 in) + 10.4pt ticks so log-exponent superscripts >= 7.1pt printed!
    apply_style("springer_snjnl", base_font=10.6, title_font=10.8, tick_font=10.4, legend_font=9.5)
    df = pd.read_csv(HERE / "plot_data.csv")
    styles = {
        "LB-DAT": (OI["blue"], "o", "-", 2.0, "LB-DAT (48 ns safe)"),
        "Bayes-k1": (OI["vermilion"], "s", "-", 1.8, r"Bayes ($k=1$)"),
        "RPE-Kalman": (OI["green"], "^", "-.", 1.7, "RPE-Kalman"),
        "Fixed-kmax": (OI["purple"], "D", ":", 1.7, r"Fixed $k_{\max}$"),
        "LB-DAT-unsafe-design": (OI["gold"], "v", "--", 1.7, "LB-DAT (40 ns unsafe)"),
    }

    fig, ax = plt.subplots(figsize=(5.12, 3.65), constrained_layout=True)
    style_axes(ax)

    for name, (col, mk, ls, lw, lbl) in styles.items():
        q = df[df["policy"] == name].sort_values("D")
        if q.empty:
            continue
        ax.plot(q["D"], q["mean_coherent_infidelity"], color=col, marker=mk,
                ls=ls, lw=lw, ms=5.0, label=lbl)

    dcrit = df[df["policy"] == "D_crit_mean"].sort_values("mean_coherent_infidelity")
    for eps, ls in [(1e-5, ":"), (1e-4, "--"), (1e-3, "-.")]:
        ax.axhline(eps, color=OI["grey"], ls=ls, lw=1.2, alpha=0.8)

    ax.scatter(dcrit["D"], dcrit["mean_coherent_infidelity"], color=OI["black"],
               marker="*", s=85, zorder=6, label=r"Analytic $D_{\mathrm{crit}}^{\mathrm{avg}}$")
    add_clean_lateral_callout(
        ax, xy=(2.052, 1e-5), xytext=(20.0, 2.8e-6),
        text=r"$D_{\mathrm{crit}}^{\mathrm{avg}}=2.05$",
        color=OI["black"], side="right", ha="center", shrinkB=5.5, fontsize=9.8, bold=False,
    )
    add_clean_lateral_callout(
        ax, xy=(201.1, 1e-4), xytext=(1500.0, 2.8e-5),
        text=r"$D_{\mathrm{crit}}^{\mathrm{avg}}=201$",
        color=OI["black"], side="right", ha="center", shrinkB=5.5, fontsize=9.8, bold=False,
    )
    add_clean_lateral_callout(
        ax, xy=(22272.5, 1e-3), xytext=(1800.0, 3.0e-4),
        text=r"$D_{\mathrm{crit}}^{\mathrm{avg}}=2.23\times 10^4$",
        color=OI["black"], side="left", ha="center", shrinkB=5.5, fontsize=9.8, bold=False,
    )

    ax.text(22, 1.40e-5, r"$\varepsilon_{\mathrm{avg}}=10^{-5}$", fontsize=9.6, color=OI["slate"])
    ax.text(22, 1.40e-4, r"$\varepsilon_{\mathrm{avg}}=10^{-4}$", fontsize=9.6, color=OI["slate"])
    ax.text(0.014, 1.40e-3, r"$\varepsilon_{\mathrm{avg}}=10^{-3}$", fontsize=9.6, color=OI["slate"])

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(9.0e-7, 4.8e-2)
    ax.set_xlim(7e-3, 3.8e4)
    ax.set_xlabel(r"Drift diffusion $D$ (rad$^2$/s)")
    ax.set_ylabel(r"Mean coherent infidelity $\widehat{\mathcal{I}}_{\mathrm{coh}}$")
    ax.set_title("Observed mean coherent infidelity vs. analytic thresholds", loc="left")

    place_top_legend(fig, ncol=2, fontsize=9.4, columnspacing=0.9, handlelength=1.6, handletextpad=0.35)

    export_figure(
        fig, HERE, "fig5",
        overleaf_pdf=PAPER_DIR / "overleaf_package" / "fig5.pdf",
        source_csvs=[HERE / "plot_data.csv"],
        preset="springer_snjnl",
        notes="V3 print-size calibrated (sn-jnl) mean coherent infidelity vs analytic necessary drift thresholds.",
    )


if __name__ == "__main__":
    main()

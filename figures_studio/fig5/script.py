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
    apply_style("springer_snjnl", base_font=9.8, title_font=10.3, tick_font=9.2, legend_font=8.9)
    df = pd.read_csv(HERE / "plot_data.csv")
    styles = {
        "LB-DAT": (OI["blue"], "o", "-", 2.1, "LB-DAT (48 ns safe)"),
        "Bayes-k1": (OI["vermilion"], "s", "-", 1.9, "Bayes-k1"),
        "RPE-Kalman": (OI["green"], "^", "-.", 1.8, "RPE-Kalman"),
        "Fixed-kmax": (OI["purple"], "D", ":", 1.7, "Fixed-kmax"),
        "LB-DAT-unsafe-design": (OI["gold"], "v", "--", 1.7, "LB-DAT (40 ns unsafe)"),
    }

    fig, ax = plt.subplots(figsize=(9.2, 4.05))
    fig.subplots_adjust(top=0.76, bottom=0.16, left=0.10, right=0.97)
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
    ortho_callout(ax, r"$D_{\mathrm{crit}}^{\mathrm{avg}}=2.05$",
                  xy=(2.052, 1e-5), xytext=(12.0, 4.6e-6), color=OI["black"], mode="vh", fontsize=8.9, bold=False)
    ortho_callout(ax, r"$D_{\mathrm{crit}}^{\mathrm{avg}}=201$",
                  xy=(201.1, 1e-4), xytext=(1100.0, 4.2e-5), color=OI["black"], mode="vh", fontsize=8.9, bold=False)
    ortho_callout(ax, r"$D_{\mathrm{crit}}^{\mathrm{avg}}=2.23\times 10^4$",
                  xy=(22272.5, 1e-3), xytext=(3200.0, 3.8e-4), color=OI["black"], mode="vh", fontsize=8.9, bold=False)

    ax.text(280, 1.3e-5, r"$\varepsilon_{\mathrm{avg}}=10^{-5}$", fontsize=8.8, color=OI["slate"])
    ax.text(1200, 1.3e-4, r"$\varepsilon_{\mathrm{avg}}=10^{-4}$", fontsize=8.8, color=OI["slate"])
    ax.text(0.014, 1.3e-3, r"$\varepsilon_{\mathrm{avg}}=10^{-3}$", fontsize=8.8, color=OI["slate"])

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(2e-6, 4e-2)
    ax.set_xlim(7e-3, 3.5e4)
    ax.set_xlabel(r"Drift diffusion $D$ (rad$^2$/s)")
    ax.set_ylabel(r"Mean coherent infidelity $\widehat{\mathcal{I}}_{\mathrm{coh}}$")
    ax.set_title("Observed mean coherent infidelity vs. analytic necessary drift thresholds", loc="left")

    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.52, 0.98), ncol=3, frameon=True)

    export_figure(
        fig, HERE, "fig5",
        overleaf_pdf=PAPER_DIR / "overleaf_package" / "fig5.pdf",
        source_csvs=[HERE / "plot_data.csv"],
        preset="springer_snjnl",
        notes="Mean coherent infidelity vs analytic necessary drift thresholds.",
    )


if __name__ == "__main__":
    main()

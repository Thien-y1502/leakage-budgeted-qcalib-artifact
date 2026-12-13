from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
PAPER_DIR = HERE.parents[1]
STUDIO_V2 = PAPER_DIR.parent / "_SHARED_Q1_STUDIO_V2"
sys.path.insert(0, str(STUDIO_V2))

from q1_figure_kit import OI, apply_style, export_figure, place_panel_top_legend, style_axes  # noqa: E402


def main() -> None:
    # 2x1 stacked layout at exact sn-jnl width (5.086 in) so log-exponent superscripts >= 7.1 pt printed
    apply_style("springer_snjnl", base_font=10.6, title_font=10.8, tick_font=10.4, legend_font=9.5)
    df = pd.read_csv(HERE / "plot_data.csv")

    fig, ax = plt.subplots(2, 1, figsize=(5.08, 5.15), constrained_layout=True)

    style_axes(ax[0])
    for name, lbl, col, mk, ls in [
        ("LB-DAT", "LB-DAT", OI["blue"], "o", "-"),
        ("Bayes-k1", r"Bayes ($k=1$)", OI["vermilion"], "s", "--"),
    ]:
        q = df[(df["panel"] == "a") & (df["policy"] == name)].sort_values("ell")
        ax[0].plot(q["ell"], q["mse"], color=col, marker=mk, ls=ls, ms=5.0, lw=2.0, label=lbl)

    ell_int = 1.0 - np.sqrt(1.0 - 0.001)
    ell_lad = 1.0 - (1.0 - 0.001) ** (1.0 / 5.0)
    ax[0].axvline(ell_lad, color=OI["green"], ls=":", lw=1.6, label=r"Ladder ($2.0\times 10^{-4}$)")
    ax[0].axvline(ell_int, color=OI["purple"], ls="-.", lw=1.6, label=r"Integer ($5.0\times 10^{-4}$)")
    ax[0].set_xscale("log")
    ax[0].set_yscale("log")
    ax[0].set_xlabel(r"Per-application leakage $\ell$")
    ax[0].set_ylabel(r"Compute-time MSE (rad$^2$)")
    ax[0].set_title("(a) Accumulated-leakage channel", loc="left")
    place_panel_top_legend(ax[0], ncol=2, fontsize=9.4, pad=5.0, title_above=True)

    style_axes(ax[1])
    qb = df[df["panel"] == "b"].drop_duplicates(subset=["L"]).sort_values("L")
    ax[1].plot(qb["L"], qb["LB-DAT_mse"], color=OI["blue"], marker="o", ls="-", ms=5.5, lw=2.1, label="LB-DAT")
    ax[1].plot(qb["L"], qb["P_star"], color=OI["black"], marker="s", ls="--", ms=5.0, lw=2.0, label=r"Converse floor $P_\star$")

    for _, row in qb.iterrows():
        l_val = row["L"]
        ns = int(row["design_ns"])
        y_mse = row["LB-DAT_mse"]
        offset = (-12, 10) if ns not in (24, 48) else ((-28, 9) if ns == 24 else (0, 11))
        ax[1].annotate(f"{ns} ns", xy=(l_val, y_mse), xytext=offset,
                       textcoords="offset points", fontsize=9.8, color=OI["blue"])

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
    place_panel_top_legend(ax[1], ncol=2, fontsize=9.4, pad=5.0, title_above=True)

    export_figure(
        fig, HERE, "fig4",
        overleaf_pdf=PAPER_DIR / "overleaf_package" / "fig4.pdf",
        source_csvs=[HERE / "plot_data.csv"],
        preset="springer_snjnl",
        notes="V3 print-size calibrated (sn-jnl 2x1) accumulated-leakage ladder cutoff and transient peak-budget trade-off.",
    )


if __name__ == "__main__":
    main()

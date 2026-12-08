from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
PAPER_DIR = HERE.parents[1]
STUDIO_V2 = PAPER_DIR.parent / "_SHARED_Q1_STUDIO_V2"
sys.path.insert(0, str(STUDIO_V2))

from q1_figure_kit import OI, apply_style, export_figure, style_axes  # noqa: E402


def main() -> None:
    apply_style("springer_snjnl", base_font=9.8, title_font=10.3, tick_font=9.2, legend_font=8.8)
    df = pd.read_csv(HERE / "plot_data.csv")

    fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.95))
    fig.subplots_adjust(wspace=0.28, bottom=0.16, top=0.88, left=0.09, right=0.98)

    style_axes(ax[0])
    for name, col, mk, ls in [("LB-DAT", OI["blue"], "o", "-"), ("Bayes-k1", OI["vermilion"], "s", "--")]:
        q = df[(df["panel"] == "a") & (df["policy"] == name)].sort_values("ell")
        ax[0].plot(q["ell"], q["mse"], color=col, marker=mk, ls=ls, ms=5.0, lw=2.0, label=name)

    ell_int = 1.0 - np.sqrt(1.0 - 0.001)
    ell_lad = 1.0 - (1.0 - 0.001) ** (1.0 / 5.0)
    ax[0].axvline(ell_lad, color=OI["green"], ls=":", lw=1.6, label=r"Tested-ladder cutoff ($2.00\times 10^{-4}$)")
    ax[0].axvline(ell_int, color=OI["purple"], ls="-.", lw=1.6, label=r"All-integer cutoff ($5.00\times 10^{-4}$)")
    ax[0].set_xscale("log")
    ax[0].set_yscale("log")
    ax[0].set_xlabel(r"Per-application leakage $\ell$")
    ax[0].set_ylabel(r"Compute-time MSE (rad$^2$)")
    ax[0].set_title("(a) Accumulated-leakage channel", loc="left")
    ax[0].legend(loc="upper left", frameon=True)

    style_axes(ax[1])
    qb = df[df["panel"] == "b"].drop_duplicates(subset=["L"]).sort_values("L")
    ax[1].plot(qb["L"], qb["LB-DAT_mse"], color=OI["blue"], marker="o", ls="-", ms=5.5, lw=2.1, label="LB-DAT achieved MSE")
    ax[1].plot(qb["L"], qb["P_star"], color=OI["black"], marker="s", ls="--", ms=5.0, lw=2.0, label=r"Converse floor $P_\star$")

    for _, row in qb.iterrows():
        l_val = row["L"]
        ns = int(row["design_ns"])
        y_mse = row["LB-DAT_mse"]
        offset = (-10, 11) if ns not in (24, 48) else ((-26, 10) if ns == 24 else (-4, 12))
        ax[1].annotate(f"{ns} ns", xy=(l_val, y_mse), xytext=offset,
                       textcoords="offset points", fontsize=9.0, color=OI["blue"])

    ax[1].set_xscale("log")
    ax[1].set_yscale("log")
    ax[1].set_ylim(1.8e-5, 9.5e-4)
    ax[1].set_xlabel(r"Peak leakage budget $L$")
    ax[1].set_ylabel(r"Compute-time MSE (rad$^2$)")
    ax[1].set_title("(b) Transient gate-speed channel", loc="left")
    ax[1].legend(loc="lower left", frameon=True)

    export_figure(
        fig, HERE, "fig4",
        overleaf_pdf=PAPER_DIR / "overleaf_package" / "fig4.pdf",
        source_csvs=[HERE / "plot_data.csv"],
        preset="springer_snjnl",
        notes="Accumulated-leakage ladder cutoff and transient peak-budget trade-off.",
    )


if __name__ == "__main__":
    main()

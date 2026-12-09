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
    apply_style("springer_snjnl", base_font=9.5, title_font=10.0, tick_font=9.0, legend_font=8.6)
    df = pd.read_csv(HERE / "plot_data.csv")
    palette = {
        "converse": (OI["black"], None, "--", 2.1, r"Converse floor $P_\star$"),
        "LB-DAT": (OI["blue"], "o", "-", 2.0, "LB-DAT (safe 48 ns)"),
        "Bayes-k1": (OI["vermilion"], "s", "-", 1.8, r"Bayes ($k=1$)"),
        "RPE-Kalman": (OI["green"], "^", "-.", 1.7, "RPE-Kalman"),
        "Fixed-kmax": (OI["purple"], "D", ":", 1.7, r"Fixed $k_{\max}$ (neg. ctrl.)"),
        "RPE-reestimate": (OI["grey"], "X", "-", 1.5, "RPE-reestimate"),
    }

    fig, ax = plt.subplots(1, 2, figsize=(6.35, 3.35), constrained_layout=True)

    conv = df[df["series"] == "converse"].sort_values("D")
    style_axes(ax[0])
    for name, (col, mk, ls, lw, lbl) in palette.items():
        q = df[df["series"] == name].sort_values("D")
        if q.empty:
            continue
        ax[0].plot(q["D"], q["value"], color=col, marker=mk, ls=ls, lw=lw, ms=5.0, label=lbl)

    ax[0].axvspan(100, 1.5e4, color="#F0E442", alpha=0.16, zorder=0)
    ax[0].text(1.1e3, 1.3e-4, "Ambiguity barrier\n" + r"($D \geq 100$: $k_t \to 1$)",
               fontsize=8.8, color="#554400", ha="center")
    ax[0].set_xscale("log")
    ax[0].set_yscale("log")
    ax[0].set_xlabel(r"Drift diffusion $D$ (rad$^2$/s)")
    ax[0].set_ylabel(r"Compute-time MSE (rad$^2$)")
    ax[0].set_title("(a) Tracking error vs. converse floor", loc="left")

    style_axes(ax[1])
    for name in ("LB-DAT", "Bayes-k1", "RPE-Kalman"):
        col, mk, ls, lw, _ = palette[name]
        q = df[df["series"] == name].sort_values("D").merge(
            conv[["D", "value"]].rename(columns={"value": "p_star"}), on="D"
        )
        ax[1].plot(q["D"], q["p_star"] / q["value"], color=col, marker=mk, ls=ls, lw=lw, ms=5.0)

    ax[1].axhline(1.0, color=OI["black"], ls="--", lw=1.4)
    ax[1].text(0.015, 1.13, r"Converse ceiling ($\eta = 1$)", fontsize=8.8, color=OI["black"])
    add_clean_lateral_callout(
        ax[1], xy=(0.1, 0.4362), xytext=(3.0, 0.4362),
        text=r"Peak $\eta = 0.436$" + "\n" + r"($D=0.1$)",
        color=OI["blue"], side="right", ha="center", shrinkB=5.0, fontsize=9.0,
    )
    ax[1].set_xscale("log")
    ax[1].set_yscale("log")
    ax[1].set_ylim(5e-3, 1.9)
    ax[1].set_xlabel(r"Drift diffusion $D$ (rad$^2$/s)")
    ax[1].set_ylabel(r"Converse efficiency $\eta = P_\star / \mathrm{MSE}$")
    ax[1].set_title(r"(b) Efficiency relative to $P_\star$", loc="left")

    place_top_legend(fig, ncol=3, fontsize=8.6)

    export_figure(
        fig, HERE, "fig3",
        overleaf_pdf=PAPER_DIR / "overleaf_package" / "fig3.pdf",
        source_csvs=[HERE / "plot_data.csv"],
        preset="springer_snjnl",
        notes="Compute-time MSE regimes, converse floor P_star, and efficiency eta.",
    )


if __name__ == "__main__":
    main()

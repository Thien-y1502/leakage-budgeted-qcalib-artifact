from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
PAPER_DIR = HERE.parents[1]
STUDIO_V2 = PAPER_DIR.parent / "_SHARED_Q1_STUDIO_V2"
sys.path.insert(0, str(STUDIO_V2))

from q1_figure_kit import OI, apply_style, export_figure, style_axes  # noqa: E402


def main() -> None:
    apply_style("springer_snjnl", base_font=9.8, title_font=10.3, tick_font=9.0, legend_font=8.9)
    df = pd.read_csv(HERE / "plot_data.csv")
    order = ["LB-DAT", "Bayes-k1", "RPE-Kalman", "PPO-mlp", "PPO-mlp_small", "PPO-vqc"]
    short = ["LB-DAT", "Bayes-k1", "RPE-K", "PPO-MLP", "PPO-Small", "PPO-VQC"]
    style = {
        "LB-DAT": (OI["blue"], "o"),
        "Bayes-k1": (OI["vermilion"], "o"),
        "RPE-Kalman": (OI["green"], "o"),
        "PPO-mlp": (OI["purple"], "D"),
        "PPO-mlp_small": (OI["gold"], "D"),
        "PPO-vqc": (OI["sky"], "D"),
    }

    fig, ax = plt.subplots(1, 2, figsize=(9.6, 4.15), sharey=True)
    fig.subplots_adjust(wspace=0.14, top=0.77, bottom=0.20, left=0.09, right=0.98)

    for j, (env, title) in enumerate([
        ("gauss", r"(a) Stationary OU drift ($D=1\,\mathrm{rad}^2/\mathrm{s}$)"),
        ("telegraph", r"(b) OU + telegraph jumps ($200\,\mathrm{s}^{-1}$, $0.05\,\mathrm{rad}$)"),
    ]):
        style_axes(ax[j], grid=None)
        ax[j].grid(True, axis="y", linestyle=":", linewidth=0.65, alpha=0.45)
        q = df[df["env"] == env].set_index("policy").reindex(order).reset_index()
        x = np.arange(len(q))
        y = q["mean_log_mse"].values
        err_lo = y - q["ci_lo"].values
        err_hi = q["ci_hi"].values - y

        ax[j].axhline(y[0], color=OI["blue"], ls="--", lw=1.2, alpha=0.65, zorder=1)
        ax[j].axvline(2.5, color=OI["grey"], ls=":", lw=1.2, zorder=1)

        for i, row in q.iterrows():
            col, mk = style[row["policy"]]
            ax[j].errorbar(
                i, row["mean_log_mse"],
                yerr=[[err_lo[i]], [err_hi[i]]],
                fmt=mk, color=col, ecolor=col, elinewidth=1.7,
                capsize=4.0, ms=6.2, markeredgecolor="white", markeredgewidth=0.7, zorder=4,
            )
            ax[j].text(i, row["ci_hi"] + 0.25, f"{row['mean_log_mse']:.2f}",
                       ha="center", va="bottom", fontsize=8.8, color=OI["black"])

        ax[j].set_xticks(x)
        ax[j].set_xticklabels(short, rotation=24, ha="right")
        ax[j].set_title(title, loc="left")
        ax[j].text(1.0, 1.55, "Test seeds\n($n=5$)", ha="center", fontsize=8.8, color=OI["slate"])
        ax[j].text(4.0, 1.55, "Training runs\n($n=5$)", ha="center", fontsize=8.8, color=OI["slate"])

    ax[0].set_ylabel(r"Mean $\log(\mathrm{MSE})$ with 95% Student-$t$ CI")
    ax[0].set_ylim(-9.8, 2.75)

    h_bayes = Line2D([0], [0], color=OI["blue"], marker="o", ls="none", ms=6.0,
                     label="Fixed/Bayesian baselines (5 test drift seeds; dashed line = LB-DAT)")
    h_ppo = Line2D([0], [0], color=OI["purple"], marker="D", ls="none", ms=6.0,
                   label="Trained PPO actors (5 training runs; constrained action mask)")
    fig.legend([h_bayes, h_ppo], [h_bayes.get_label(), h_ppo.get_label()],
               loc="upper center", bbox_to_anchor=(0.52, 0.98), ncol=1, frameon=True)

    export_figure(
        fig, HERE, "fig6",
        overleaf_pdf=PAPER_DIR / "overleaf_package" / "fig6.pdf",
        source_csvs=[HERE / "plot_data.csv"],
        preset="springer_snjnl",
        notes="Learned PPO schedulers vs Bayesian/RPE baselines under OU and telegraph drift.",
    )


if __name__ == "__main__":
    main()

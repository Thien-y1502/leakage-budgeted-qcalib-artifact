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

from q1_figure_kit import OI, apply_style, export_figure, place_top_legend, style_axes  # noqa: E402


def main() -> None:
    # Exact sn-jnl width (5.086 in -> scale ~ 0.98)
    apply_style("springer_snjnl", base_font=10.0, title_font=10.2, tick_font=9.2, legend_font=9.0)
    csv_path = HERE / "plot_data.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing required plot_data.csv: {csv_path}")
    df = pd.read_csv(csv_path)
    for col in ("env", "policy", "mean_log_mse", "ci_lo", "ci_hi"):
        if col not in df.columns or df[col].isna().any():
            raise ValueError(f"Missing or NaN column '{col}' in {csv_path}")
    order = ["LB-DAT", "Bayes-k1", "RPE-Kalman", "PPO-mlp", "PPO-mlp_small", "PPO-vqc"]
    short = ["LB-DAT", r"Bayes ($k=1$)", "RPE-K", "PPO-MLP", "PPO-Small", "PPO-VQC"]
    style = {
        "LB-DAT": (OI["blue"], "o"),
        "Bayes-k1": (OI["vermilion"], "o"),
        "RPE-Kalman": (OI["green"], "o"),
        "PPO-mlp": (OI["purple"], "D"),
        "PPO-mlp_small": (OI["gold"], "D"),
        "PPO-vqc": (OI["sky"], "D"),
    }

    fig, ax = plt.subplots(1, 2, figsize=(5.25, 3.85), sharey=True, constrained_layout=True)

    # Generous central gap around vertical divider so -5.44/-5.91 and -5.24/-3.27 never crowd divider
    x_pos = np.array([0.0, 1.0, 2.0, 3.60, 4.60, 5.60])
    divider_x = 2.80
    white_mask = dict(fc="white", alpha=1.0, ec="none", pad=1.0)

    for j, (env, title) in enumerate([
        ("gauss", r"(a) Stationary OU ($D=1\,\mathrm{rad}^2/\mathrm{s}$)"),
        ("telegraph", r"(b) OU + telegraph ($200\,\mathrm{s}^{-1}$, $0.05$)"),
    ]):
        style_axes(ax[j], grid=None)
        ax[j].grid(True, axis="y", linestyle=":", linewidth=0.65, alpha=0.45)
        q = df[df["env"] == env].set_index("policy").reindex(order).reset_index()
        if q["mean_log_mse"].isna().any():
            raise ValueError(f"Missing policy row for env '{env}'")
        y = q["mean_log_mse"].values
        err_lo = y - q["ci_lo"].values
        err_hi = q["ci_hi"].values - y

        ax[j].axhline(y[0], color=OI["blue"], ls="--", lw=1.2, alpha=0.65, zorder=1)
        ax[j].axvline(divider_x, color=OI["grey"], ls=":", lw=1.2, zorder=1)

        for i, row in q.iterrows():
            col, mk = style[row["policy"]]
            xi = x_pos[i]
            ax[j].errorbar(
                xi, row["mean_log_mse"],
                yerr=[[err_lo[i]], [err_hi[i]]],
                fmt=mk, color=col, ecolor=col, elinewidth=1.6,
                capsize=3.8, ms=5.8, markeredgecolor="white", markeredgewidth=0.7, zorder=4,
            )
            lbl_val = f"${row['mean_log_mse']:.2f}$"
            ax[j].text(xi, row["ci_hi"] + 0.28, lbl_val,
                       ha="center", va="bottom", fontsize=8.8, color=OI["black"],
                       bbox=white_mask, zorder=6)

        ax[j].set_xlim(-0.62, 6.22)
        ax[j].set_xticks(x_pos)
        ax[j].set_xticklabels(short, rotation=32, ha="right")
        ax[j].set_title(title, loc="left")
        ax[j].text(1.0, 1.55, "Test seeds\n($n=5$)", ha="center", fontsize=8.8, color=OI["slate"],
                   bbox=white_mask, zorder=5)
        ax[j].text(4.60, 1.55, "Train runs\n($n=5$)", ha="center", fontsize=8.8, color=OI["slate"],
                   bbox=white_mask, zorder=5)

    ax[0].set_ylabel(r"Mean $\log(\mathrm{MSE})$ (95% $t$-CI)")
    ax[0].set_ylim(-9.8, 2.85)

    h_bayes = Line2D([0], [0], color=OI["slate"], marker="o", ls="none", ms=5.6,
                     label="Fixed/Bayesian baselines (5 test seeds)")
    h_ppo = Line2D([0], [0], color=OI["slate"], marker="D", ls="none", ms=5.4,
                   label="Trained PPO actors (5 runs; masked)")
    h_ref = Line2D([0], [0], color=OI["blue"], ls="--", lw=1.2,
                   label="LB-DAT baseline")
    place_top_legend(fig, handles=[h_bayes, h_ppo, h_ref],
                     labels=[h_bayes.get_label(), h_ppo.get_label(), h_ref.get_label()],
                     ncol=1, fontsize=9.0, borderpad=0.35)

    export_figure(
        fig, HERE, "fig6",
        overleaf_pdf=PAPER_DIR / "overleaf_package" / "fig6.pdf",
        source_csvs=[HERE / "plot_data.csv"],
        preset="springer_snjnl",
        notes="V3 print-size calibrated (sn-jnl) learned PPO schedulers vs Bayesian/RPE baselines under OU and telegraph drift.",
    )


if __name__ == "__main__":
    main()

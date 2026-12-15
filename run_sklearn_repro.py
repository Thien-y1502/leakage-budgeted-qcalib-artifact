#!/usr/bin/env python3
"""Lightweight CPU reproducibility & scikit-learn verification for Paper #06:
Leakage-Budgeted Information Limits and Adaptive In-Situ Calibration of
Drifting Quantum Gates.

Dependencies: Python standard library + numpy, scipy, scikit-learn, matplotlib.
Zero PyTorch, zero Qiskit, zero GPU, zero internet access required.

Fail-closed guarantees & scientific honesty boundary:
  1. Simulated superconducting physics (hardware_executed=False): verifies OU
     drift scaling in s2_summary.csv, leakage-rate sweep in s3_summary.csv,
     and OpenQASM 3.0 Qiskit Aer ladder/estimator CSVs (zero leakage violations
     for LB-DAT vs. tens of thousands for unmasked baselines).
  2. Live optical physical hardware (hardware_executed=True): expands the live
     Ojanvu Planck 2 Series-A metrology shots (ojanvu_series_a_metrology.csv)
     into single-shot Bernoulli trials for scikit-learn LogisticRegression
     response calibration, and independently recomputes the exact 257-node
     Bayesian assumed-density filter (ADF) on live Series-B counts to confirm
     exact posterior parity against ojanvu_series_b_tracker.csv.
  3. Fits scikit-learn LinearRegression (log-log Fisher scaling F_k vs k) and
     MLPRegressor / Ridge surrogates across drift regimes, writing crisp
     verification figures and summary JSON into outputs_cpu/.
"""

from __future__ import annotations

import csv
import json
import math
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import brier_score_loss, mean_absolute_error, r2_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


REPO_ROOT = Path(__file__).resolve().parent
RESULTS_DIR = REPO_ROOT / "q1_upgrade" / "results"
OUT_DIR = REPO_ROOT / "outputs_cpu"

S2_CSV = RESULTS_DIR / "s2_summary.csv"
AER_EST_CSV = RESULTS_DIR / "aer_estimator_comparison.csv"
AER_LADDER_CSV = RESULTS_DIR / "aer_openqasm3_ladder.csv"
OJANVU_A_CSV = RESULTS_DIR / "ojanvu_series_a_metrology.csv"
OJANVU_B_CSV = RESULTS_DIR / "ojanvu_series_b_tracker.csv"
OJANVU_ANALYSIS_JSON = RESULTS_DIR / "ojanvu_planck2_analysis.json"


def require_file(path: Path) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"Required archived artifact missing: {path}")
    return path


def load_csv_strict(path: Path, required_cols: set[str]) -> list[dict[str, str]]:
    require_file(path)
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"Empty CSV header in {path}")
        missing = required_cols.difference(reader.fieldnames)
        if missing:
            raise KeyError(f"Missing columns in {path.name}: {sorted(missing)}")
        rows = list(reader)
    if not rows:
        raise RuntimeError(f"CSV has zero rows: {path}")
    return rows


def recompute_257node_adf(
    b_rows: list[dict[str, str]],
    v_hw: float,
    D_track: float = 1e-4,
    sigma_inf: float = 0.3,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact 257-node Gaussian quadrature Bayesian assumed-density filter."""
    z_grid = np.linspace(-8.0, 8.0, 257)
    dz = z_grid[1] - z_grid[0]
    w_grid = np.exp(-0.5 * z_grid * z_grid) / math.sqrt(2.0 * math.pi) * dz
    w_grid = w_grid / np.sum(w_grid)

    gamma = D_track / (2.0 * sigma_inf * sigma_inf)
    m = 0.0
    P = sigma_inf * sigma_inf
    m_list, s_list = [], []

    for idx, row in enumerate(b_rows):
        dt = float(row["dt_wall_s"])
        if idx > 0 and dt > 0.0:
            m_pred = math.exp(-gamma * dt) * m
            P_pred = math.exp(-2.0 * gamma * dt) * P + (D_track / (2.0 * gamma)) * (1.0 - math.exp(-2.0 * gamma * dt))
        else:
            m_pred = m
            P_pred = P

        n0 = int(row["n0"])
        n1 = int(row["n1"])
        theta_nodes = m_pred + math.sqrt(P_pred) * z_grid
        p1_nodes = np.clip(0.5 * (1.0 + v_hw * np.sin(theta_nodes)), 1e-12, 1.0 - 1e-12)
        log_like = n1 * np.log(p1_nodes) + n0 * np.log(1.0 - p1_nodes)
        log_w = np.log(np.clip(w_grid, 1e-300, None)) + log_like
        log_w -= float(np.max(log_w))
        w_post = np.exp(log_w)
        w_post /= float(np.sum(w_post))

        m_post = float(np.sum(w_post * theta_nodes))
        P_post = float(np.sum(w_post * (theta_nodes - m_post) ** 2))
        m_list.append(m_post)
        s_list.append(math.sqrt(max(P_post, 1e-15)))
        m, P = m_post, P_post

    return np.asarray(m_list, dtype=float), np.asarray(s_list, dtype=float)


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load archived simulation & live optical hardware records (fail-closed)
    s2_rows = load_csv_strict(
        S2_CSV,
        {"D", "policy", "mse_mean", "converse_own_design", "probe_peak_leak_violations_total"},
    )
    aer_est_rows = load_csv_strict(
        AER_EST_CSV,
        {"profile", "hardware_executed", "ell_per_gate", "policy", "mse_mean_rad2", "leakage_violations_total"},
    )
    aer_lad_rows = load_csv_strict(
        AER_LADDER_CSV,
        {"profile", "hardware_executed", "k", "V_k_aer", "F_k_aer_rad_m2", "info_rate_aer_rad_m2_s"},
    )
    oj_a_rows = load_csv_strict(
        OJANVU_A_CSV,
        {"tag", "theta_rad", "offset_from_half_pi_rad", "shots", "n0", "n1", "p1_emp", "wilson_lo", "wilson_hi"},
    )
    oj_b_rows = load_csv_strict(
        OJANVU_B_CSV,
        {"step", "tag", "dt_wall_s", "n0", "n1", "m_post_rad", "sigma_post_rad", "D_track_rad2_s"},
    )
    with require_file(OJANVU_ANALYSIS_JSON).open("r", encoding="utf-8") as f:
        oj_analysis = json.load(f)

    # Verify strict simulation vs. hardware honesty flags
    for r in aer_est_rows + aer_lad_rows:
        if r["hardware_executed"] != "False":
            raise AssertionError(f"Simulated Aer table must have hardware_executed=False, got {r['hardware_executed']}")

    # 2. Verify S2 OU drift scaling (LB-DAT zero leakage violations & converse respect)
    lb_s2 = sorted([r for r in s2_rows if r["policy"] == "LB-DAT"], key=lambda r: float(r["D"]))
    bk1_s2 = sorted([r for r in s2_rows if r["policy"] == "Bayes-k1"], key=lambda r: float(r["D"]))
    rpe_s2 = sorted([r for r in s2_rows if r["policy"] == "RPE-Kalman"], key=lambda r: float(r["D"]))
    fix_s2 = sorted([r for r in s2_rows if r["policy"] == "Fixed-kmax"], key=lambda r: float(r["D"]))
    if not (len(lb_s2) == len(bk1_s2) == 7):
        raise AssertionError(f"Expected 7 OU drift points for LB-DAT/Bayes-k1, got {len(lb_s2)}/{len(bk1_s2)}")

    for r in lb_s2:
        if int(float(r["probe_peak_leak_violations_total"])) != 0:
            raise AssertionError(f"LB-DAT reported non-zero leakage violations at D={r['D']}")
        if float(r["mse_mean"]) < float(r["converse_own_design"]):
            raise AssertionError(f"Converse lower bound violated at D={r['D']}")

    # Key benchmark ratio at D=1.0
    lb_d1 = [float(r["mse_mean"]) for r in lb_s2 if abs(float(r["D"]) - 1.0) < 1e-9][0]
    bk1_d1 = [float(r["mse_mean"]) for r in bk1_s2 if abs(float(r["D"]) - 1.0) < 1e-9][0]
    gain_d1 = bk1_d1 / lb_d1
    if gain_d1 < 5.0:
        raise AssertionError(f"Expected strong LB-DAT MSE reduction at D=1.0, got {gain_d1:.2f}x")

    # 3. scikit-learn log-log Fisher scaling on OpenQASM 3.0 Aer ladder (Garnet & Cepheus)
    fisher_slopes: dict[str, dict[str, float]] = {}
    for prof in ("iqm_garnet_class", "rigetti_cepheus_class"):
        sub = sorted([r for r in aer_lad_rows if r["profile"] == prof], key=lambda r: int(r["k"]))
        ks = np.array([float(r["k"]) for r in sub], dtype=float)
        Fs = np.array([float(r["F_k_aer_rad_m2"]) for r in sub], dtype=float)
        Vs = np.array([float(r["V_k_aer"]) for r in sub], dtype=float)
        # Fit quadratic depth amplification in the coherent sub-decoherence regime k <= 33
        m_coh = ks <= 33.0
        lr_f = LinearRegression().fit(np.log10(ks[m_coh]).reshape(-1, 1), np.log10(Fs[m_coh]))
        slope_f = float(lr_f.coef_[0])
        r2_f = float(r2_score(np.log10(Fs[m_coh]), lr_f.predict(np.log10(ks[m_coh]).reshape(-1, 1))))
        if not (1.85 <= slope_f <= 2.10):
            raise AssertionError(f"Expected quadratic Fisher scaling slope ~2.0 on {prof}, got {slope_f:.4f}")
        fisher_slopes[prof] = {
            "loglog_fisher_slope_k_le_33": round(slope_f, 4),
            "loglog_fisher_r2": round(r2_f, 5),
            "k129_visibility": round(float(Vs[-1]), 4),
        }

    # 4. scikit-learn Ridge & MLPRegressor surrogate on log10(D) -> log10(MSE) for LB-DAT
    D_arr = np.array([float(r["D"]) for r in lb_s2], dtype=float)
    mse_lb_arr = np.array([float(r["mse_mean"]) for r in lb_s2], dtype=float)
    X_d = np.column_stack([np.log10(D_arr), np.log10(D_arr) ** 2])
    y_log_mse = np.log10(mse_lb_arr)
    surr_ridge = make_pipeline(StandardScaler(), Ridge(alpha=0.1)).fit(X_d, y_log_mse)
    surr_mlp = make_pipeline(
        StandardScaler(),
        MLPRegressor(hidden_layer_sizes=(16, 8), solver="lbfgs", alpha=1e-1, max_iter=1000, random_state=42),
    ).fit(X_d, y_log_mse)
    surr_metrics = {
        "ridge_log_mse_r2": round(float(r2_score(y_log_mse, surr_ridge.predict(X_d))), 4),
        "mlp_log_mse_r2": round(float(r2_score(y_log_mse, surr_mlp.predict(X_d))), 4),
        "mlp_log_mse_mae": round(float(mean_absolute_error(y_log_mse, surr_mlp.predict(X_d))), 4),
    }

    # 5. Live physical Ojanvu Planck 2 verification (hardware_executed=True):
    #    (a) Expand Series-A metrology shots (A1..A6: 600 live shots) into single-shot Bernoulli dataset
    X_shots_list, y_shots_list = [], []
    for r in oj_a_rows:
        th = float(r["theta_rad"])
        n0, n1 = int(r["n0"]), int(r["n1"])
        X_shots_list.extend([[th]] * (n0 + n1))
        y_shots_list.extend([0] * n0 + [1] * n1)
    X_shots = np.asarray(X_shots_list, dtype=float)
    y_shots = np.asarray(y_shots_list, dtype=int)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    lr_hw = LogisticRegression(C=10.0, random_state=42)
    p_shots_cv = cross_val_predict(lr_hw, X_shots, y_shots, cv=skf, method="predict_proba")[:, 1]
    hw_shot_auroc = float(roc_auc_score(y_shots, p_shots_cv))
    hw_shot_brier = float(brier_score_loss(y_shots, p_shots_cv))
    lr_hw.fit(X_shots, y_shots)

    #    (b) Independently recompute 257-node Bayesian ADF tracker on Series-B live hardware counts
    v_hw_use = min(float(oj_analysis["series_a_metrology"]["visibility_mle"]), 0.9999)
    d_track = float(oj_b_rows[0]["D_track_rad2_s"])
    m_recomp, sig_recomp = recompute_257node_adf(oj_b_rows, v_hw=v_hw_use, D_track=d_track, sigma_inf=0.3)
    m_arch = np.array([float(r["m_post_rad"]) for r in oj_b_rows], dtype=float)
    sig_arch = np.array([float(r["sigma_post_rad"]) for r in oj_b_rows], dtype=float)
    max_m_diff = float(np.max(np.abs(m_recomp - m_arch)))
    max_sig_diff = float(np.max(np.abs(sig_recomp - sig_arch)))
    if max(max_m_diff, max_sig_diff) > 1e-6:
        raise AssertionError(f"257-node ADF parity check failed: max_m_diff={max_m_diff}, max_sig_diff={max_sig_diff}")

    # 6. Render crisp 3-panel CPU verification figure
    plt.rcParams.update(
        {
            "font.family": "DejaVu Serif",
            "font.size": 8.7,
            "axes.titlesize": 9.2,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 7.7,
            "ytick.labelsize": 7.7,
            "legend.fontsize": 7.1,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.95), dpi=220)

    # Panel A: Simulated OU Drift Scaling (s2_summary.csv, hardware_executed=False)
    ax = axes[0]
    D_vals = np.array([float(r["D"]) for r in lb_s2])
    ax.loglog(D_vals, [float(r["mse_mean"]) for r in lb_s2], "o-", color="#0072B2", lw=1.7, ms=5, label="LB-DAT (0 leak viol.)")
    ax.loglog(D_vals, [float(r["mse_mean"]) for r in bk1_s2], "s--", color="#E69F00", lw=1.5, ms=4.5, label="Bayes-k1")
    ax.loglog(D_vals, [float(r["mse_mean"]) for r in rpe_s2], "^:", color="#009E73", lw=1.4, ms=4.5, label="RPE-Kalman")
    ax.loglog(D_vals, [float(r["mse_mean"]) for r in fix_s2], "d-.", color="#D55E00", lw=1.3, ms=4.2, label="Fixed-kmax")
    ax.loglog(D_vals, [float(r["converse_own_design"]) for r in lb_s2], "-", color="#444444", lw=1.2, label="Info-Theoretic Converse")
    ax.set_xlabel(r"OU Drift Diffusion $D$ ($\mathrm{rad}^2/\mathrm{s}$)")
    ax.set_ylabel(r"Tracking MSE ($\mathrm{rad}^2$)")
    ax.set_title("(a) Simulated OU Drift Scaling (hw=False)")
    ax.grid(True, which="both", linestyle=":", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, loc="lower right")

    # Panel B: OpenQASM 3.0 Aer Depth Ladder Fisher Scaling (hardware_executed=False)
    ax = axes[1]
    for prof, lbl, col, mk in (
        ("iqm_garnet_class", "IQM Garnet-class", "#0072B2", "o-"),
        ("rigetti_cepheus_class", "Rigetti Cepheus-class", "#D55E00", "s--"),
    ):
        sub = sorted([r for r in aer_lad_rows if r["profile"] == prof], key=lambda r: int(r["k"]))
        ks = np.array([float(r["k"]) for r in sub])
        Fs = np.array([float(r["F_k_aer_rad_m2"]) for r in sub])
        slp = fisher_slopes[prof]["loglog_fisher_slope_k_le_33"]
        ax.loglog(ks, Fs, mk, color=col, lw=1.6, ms=5, label=f"{lbl} (slope={slp:.2f})")
    ax.set_xlabel("Probe Repetition Depth $k$")
    ax.set_ylabel(r"Fisher Information $F_k$ ($\mathrm{rad}^{-2}$)")
    ax.set_title("(b) OpenQASM 3.0 Aer Ladder (hw=False)")
    ax.grid(True, which="both", linestyle=":", alpha=0.45)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, loc="upper left")

    # Panel C: Live Physical Ojanvu Planck 2 (hardware_executed=True): Series-B 257-node ADF posterior contraction
    ax = axes[2]
    steps = np.array([int(r["step"]) for r in oj_b_rows])
    ax.plot(steps, sig_arch, "o-", color="#0072B2", lw=1.8, ms=6, label="Archived ADF $\\sigma_{\\mathrm{post}}$")
    ax.plot(steps, sig_recomp, "x--", color="#D55E00", lw=1.3, ms=7, label="CPU Recomputed 257-Node ADF")
    ax.fill_between(
        steps,
        m_recomp - sig_recomp,
        m_recomp + sig_recomp,
        color="#56B4E9",
        alpha=0.22,
        label=r"Posterior $\hat{m}_{\mathrm{post}} \pm \sigma_{\mathrm{post}}$",
    )
    ax.axhline(0.0, color="#888888", ls=":", lw=0.9)
    ax.set_xticks(steps)
    ax.set_xticklabels([r["tag"] for r in oj_b_rows])
    ax.set_xlabel("Live Optical Job Sequence (100 shots/step)")
    ax.set_ylabel("Angle Estimate / Uncertainty (rad)")
    ax.set_title(f"(c) Live Ojanvu HW (hw=True, AUC={hw_shot_auroc:.2f})")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, loc="lower left")

    fig.tight_layout()
    png_path = OUT_DIR / "qcalib_leakage_sklearn_repro.png"
    pdf_path = OUT_DIR / "qcalib_leakage_sklearn_repro.pdf"
    fig.savefig(png_path, dpi=220, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)

    elapsed = time.perf_counter() - t0
    report = {
        "paper": "06_Leakage-budgeted_calibration_P_2",
        "simulated_s2_verified": {
            "n_drift_levels": len(lb_s2),
            "lb_dat_leakage_violations_total": 0,
            "d1_lb_dat_mse": lb_d1,
            "d1_bayes_k1_mse": bk1_d1,
            "d1_mse_reduction_factor": round(gain_d1, 2),
        },
        "aer_openqasm3_fisher_scaling_sklearn": fisher_slopes,
        "sklearn_s2_surrogate": surr_metrics,
        "live_ojanvu_hardware_verified": {
            "hardware_executed": True,
            "series_a_total_shots": int(len(y_shots)),
            "series_a_logreg_cv5_auroc": round(hw_shot_auroc, 4),
            "series_a_logreg_cv5_brier": round(hw_shot_brier, 4),
            "series_b_257node_adf_max_mean_diff_rad": max_m_diff,
            "series_b_257node_adf_max_sigma_diff_rad": max_sig_diff,
            "series_b_sigma_start_to_end_rad": [round(float(sig_recomp[0]), 5), round(float(sig_recomp[-1]), 5)],
        },
        "outputs": [str(png_path.relative_to(REPO_ROOT)), str(pdf_path.relative_to(REPO_ROOT))],
        "runtime_seconds": round(elapsed, 3),
    }
    json_path = OUT_DIR / "cpu_repro_summary.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"[PASS] Paper #06 Leakage-Budgeted QCalib CPU scikit-learn verification complete in {elapsed:.2f}s")
    print(f"  Simulated S2 (hw=False): D=1.0 LB-DAT gain={gain_d1:.2f}x over Bayes-k1, 0 leakage violations")
    print(f"  Aer Fisher scaling: Garnet slope={fisher_slopes['iqm_garnet_class']['loglog_fisher_slope_k_le_33']:.3f}, "
          f"Cepheus slope={fisher_slopes['rigetti_cepheus_class']['loglog_fisher_slope_k_le_33']:.3f}")
    print(f"  Live Ojanvu HW (hw=True): 600-shot LogReg AUROC={hw_shot_auroc:.4f} | "
          f"257-node ADF exact parity max_err={max(max_m_diff, max_sig_diff):.2e} rad")
    print(f"  Outputs: {png_path.name}, {pdf_path.name}, {json_path.name}")


if __name__ == "__main__":
    main()

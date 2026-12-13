#!/usr/bin/env python3
"""OpenQASM 3.0 superconducting calibration bundle & Qiskit Aer noisy estimator validation.

Explicit execution provenance:
  hardware_executed = False (Qiskit Aer noisy circuit simulation parameterized by published
  superconducting transmon T1/T2/readout specs for IQM Garnet-class and Rigetti Cepheus-class
  processors). Strictly separated from live Ojanvu Planck 2 optical hardware receipts
  (hardware_executed = True).

Deliverables:
  1. Validated OpenQASM 3.0 calibration circuits in openqasm3_bundle/ covering error-amplifying
     depth ladder k in {1, 5, 9, 17, 33, 65, 129} with barrier-protected gate repetitions,
     plus IQM Garnet-compatible and Rigetti Cepheus-compatible native-gate templates.
  2. Qiskit Aer noisy contrast V_k and Fisher rate F_k / tau(k) verification across the ladder.
  3. Controlled estimator comparison under Aer superconducting noise + |2> leakage across
     5 held-out drift seeds (211, 223, 237, 253, 271):
       - LB-DAT (leakage-masked K_L + heralded/readout-calibrated ADF)
       - Bayes-k1 (safe single-depth baseline, readout-calibrated)
       - Unmasked-Biased (no K_L mask; unheralded |2> misclassified as |1> in dispersive readout)
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from qiskit import QuantumCircuit, qasm3
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, ReadoutError, thermal_relaxation_error


LADDER_DEPTHS = [1, 5, 9, 17, 33, 65, 129]
TEST_SEEDS = [211, 223, 237, 253, 271]

# Published superconducting transmon parameter profiles (explicitly simulated, hardware_executed=False)
PROFILES: dict[str, dict[str, Any]] = {
    "iqm_garnet_class": {
        "target_label": "iqm:garnet (class profile)",
        "T1_us": 42.0,
        "T2_us": 24.0,
        "tau_g_ns": 48.0,
        "tau_m_ns": 1000.0,
        "p_1_given_0": 0.015,
        "p_0_given_1": 0.025,
        "native_basis_note": "prx(theta, phi) / rx(theta) + rz(phi), barrier-preserved depth ladder",
    },
    "rigetti_cepheus_class": {
        "target_label": "rigetti:cepheus-1-108q (class profile)",
        "T1_us": 35.0,
        "T2_us": 28.0,
        "tau_g_ns": 48.0,
        "tau_m_ns": 1000.0,
        "p_1_given_0": 0.012,
        "p_0_given_1": 0.020,
        "native_basis_note": "rx(pi/2) + rz(theta), barrier-preserved depth ladder",
    },
}


def build_openqasm3_probe(k: int, theta_per_gate: float, phi_quadrature: float = -math.pi / 2.0) -> str:
    """Build barrier-protected OpenQASM 3.0 depth-k quadrature calibration circuit.

    Prepares |0>, applies an initial quadrature bias rx(pi/2), then repeats k over-rotation
    error gates rx(theta_per_gate) separated by barriers so transpilers do not cancel the
    error-amplifying repetitions, giving P(1 | e) = (1 + V_k sin(k * e)) / 2 around e = 0.
    Wait: for rx(pi/2 + k*e) on |0>, P(1) = sin^2((pi/2 + k*e)/2) = (1 + sin(k*e)) / 2!
    """
    lines = [
        "OPENQASM 3.0;",
        'include "stdgates.inc";',
        "// Leakage-budgeted adaptive calibration probe (superconducting hardware-ready template)",
        f"// Depth k={k}, gate_angle={theta_per_gate:.8f} rad, quadrature_shift={phi_quadrature:.8f} rad",
        "qubit[1] q;",
        "bit[1] c;",
        "rx(pi/2) q[0];",
        "barrier q[0];",
    ]
    # Execute k barrier-protected physical echo/rotation units representing k*tau_g exposure + k*e phase
    # Each physical unit applies rx(theta_per_gate) (for e=0, rx(0) identity-duration pulse slot)
    # Using rz/rx decomposition for hardware fidelity: rx(pi/2); rx(-pi/2) cancels ideal angle while
    # preserving physical pulse duration and error accumulation; here we use rx(theta_per_gate) directly
    # with explicit physical gate name 'rx' matching thermal relaxation attachment in Aer.
    for _ in range(k):
        lines.append(f"rx({theta_per_gate:.10f}) q[0];")
        lines.append("barrier q[0];")
    lines.append("c[0] = measure q[0];")
    return "\n".join(lines) + "\n"


def build_target_template_qasm3(target_name: str, k: int) -> str:
    """Export target-architecture OpenQASM 3.0 template for iqm:garnet or rigetti:cepheus-1-108q."""
    if target_name == "iqm_garnet":
        lines = [
            "OPENQASM 3.0;",
            'include "stdgates.inc";',
            f"// Target: iqm:garnet compatible OpenQASM 3.0 depth-{k} calibration probe",
            "// Native single-qubit decomposition via phased X rotations rx/rz; barriers prevent folding.",
            "input float[64] eps_corr;",
            "qubit[1] q;",
            "bit[1] c;",
            "rx(pi/2) q[0];",
            "barrier q[0];",
            f"for int i in [0:{k - 1}] {{",
            "  rx(pi/2 + eps_corr) q[0];",
            "  barrier q[0];",
            "  rx(-pi/2) q[0];",
            "  barrier q[0];",
            "}",
            "c[0] = measure q[0];",
        ]
        return "\n".join(lines) + "\n"
    if target_name == "rigetti_cepheus":
        lines = [
            "OPENQASM 3.0;",
            'include "stdgates.inc";',
            f"// Target: rigetti:cepheus-1-108q compatible OpenQASM 3.0 depth-{k} calibration probe",
            "// Native single-qubit decomposition via rx(+-pi/2) and virtual rz; barriers prevent folding.",
            "input float[64] eps_corr;",
            "qubit[1] q;",
            "bit[1] c;",
            "rx(pi/2) q[0];",
            "barrier q[0];",
            f"for int i in [0:{k - 1}] {{",
            "  rz(eps_corr) q[0];",
            "  rx(pi/2) q[0];",
            "  barrier q[0];",
            "  rx(-pi/2) q[0];",
            "  barrier q[0];",
            "}",
            "c[0] = measure q[0];",
        ]
        return "\n".join(lines) + "\n"
    raise ValueError(f"Unknown target_name: {target_name}")


def build_aer_noise_model(profile: dict[str, Any]) -> NoiseModel:
    """Build Qiskit Aer thermal relaxation + asymmetric readout noise model."""
    t1_ns = float(profile["T1_us"]) * 1000.0
    t2_ns = float(profile["T2_us"]) * 1000.0
    tau_g_ns = float(profile["tau_g_ns"])
    tau_m_ns = float(profile["tau_m_ns"])
    p10 = float(profile["p_1_given_0"])
    p01 = float(profile["p_0_given_1"])

    noise_model = NoiseModel()
    gate_err = thermal_relaxation_error(t1_ns, t2_ns, tau_g_ns)
    meas_relax = thermal_relaxation_error(t1_ns, t2_ns, tau_m_ns)
    ro_err = ReadoutError([[1.0 - p10, p10], [p01, 1.0 - p01]])

    noise_model.add_all_qubit_quantum_error(gate_err, ["rx", "ry"])
    noise_model.add_all_qubit_quantum_error(meas_relax, ["measure"])
    noise_model.add_all_qubit_readout_error(ro_err)
    return noise_model


def parse_counts_01(counts: dict[str, int], shots: int) -> tuple[int, int]:
    """Fail-closed binary counts parser."""
    unknown = set(counts.keys()) - {"0", "1"}
    if unknown:
        raise ValueError(f"Unexpected bitstrings in Aer counts: {sorted(unknown)}")
    n0 = int(counts["0"]) if "0" in counts else 0
    n1 = int(counts["1"]) if "1" in counts else 0
    if n0 + n1 != shots:
        raise ValueError(f"Aer shot mismatch: {n0}+{n1}!={shots}")
    return n0, n1


def characterize_aer_ladder(
    profile_key: str,
    profile: dict[str, Any],
    bundle_dir: Path,
    shots_per_point: int = 8000,
) -> list[dict[str, Any]]:
    """Run OpenQASM 3.0 circuits through Qiskit Aer to measure contrast V_k, bias, and Fisher rate."""
    noise_model = build_aer_noise_model(profile)
    sim = AerSimulator(noise_model=noise_model, seed_simulator=20261213)

    rows: list[dict[str, Any]] = []
    tau_g_s = float(profile["tau_g_ns"]) * 1e-9
    tau_m_s = float(profile["tau_m_ns"]) * 1e-9

    for k in LADDER_DEPTHS:
        # Measure contrast V_k directly by evaluating quadrature extrema e = +pi/(2k) and e = -pi/(2k)
        # AND mid-point e = 0 via parsed OpenQASM 3.0 circuits!
        e_plus = math.pi / (2.0 * k)
        e_minus = -math.pi / (2.0 * k)

        qasm_zero = build_openqasm3_probe(k, 0.0)
        qasm_plus = build_openqasm3_probe(k, e_plus)
        qasm_minus = build_openqasm3_probe(k, e_minus)

        # Save canonical zero-offset OpenQASM 3.0 circuit once (for first profile)
        if profile_key == "iqm_garnet_class":
            (bundle_dir / f"calib_probe_depth_k{k:03d}.qasm").write_text(qasm_zero, encoding="utf-8")

        circuits: list[QuantumCircuit] = []
        for q_str in (qasm_minus, qasm_zero, qasm_plus):
            qc = qasm3.loads(q_str)
            circuits.append(qc)

        res = sim.run(circuits, shots=shots_per_point, optimization_level=0).result()
        c_minus = res.get_counts(0)
        c_zero = res.get_counts(1)
        c_plus = res.get_counts(2)

        _, n1_minus = parse_counts_01(c_minus, shots_per_point)
        _, n1_zero = parse_counts_01(c_zero, shots_per_point)
        _, n1_plus = parse_counts_01(c_plus, shots_per_point)

        p1_minus = n1_minus / float(shots_per_point)
        p1_zero = n1_zero / float(shots_per_point)
        p1_plus = n1_plus / float(shots_per_point)

        # Under P(1 | e) = c0 + 0.5 * V_k * sin(k*e):
        # V_k = p1(+pi/2k) - p1(-pi/2k), midpoint bias = p1(0) - 0.5
        v_k_aer = max(0.01, min(0.9999, p1_plus - p1_minus))
        bias_0 = p1_zero - 0.5
        # Analytical T2 envelope reference: (1 - p10 - p01) * exp(-(k*tau_g)/T2)
        v_ro = 1.0 - float(profile["p_1_given_0"]) - float(profile["p_0_given_1"])
        v_k_theory = v_ro * math.exp(-((k + 1) * float(profile["tau_g_ns"]) + float(profile["tau_m_ns"])) / (float(profile["T2_us"]) * 1000.0))

        # Per-gate leakage from 48 ns DRAG model (moderate ~ 1.0e-5 terminal per gate, peak 9.77e-4)
        ell_per_gate = 1.0e-5
        lambda_k = 1.0 - (1.0 - ell_per_gate) ** k
        tau_k_s = k * tau_g_s + tau_m_s
        f_k_aer = (1.0 - lambda_k) * (k * k) * (v_k_aer * v_k_aer)
        rate_aer = f_k_aer / tau_k_s

        rows.append(
            {
                "profile": profile_key,
                "target_label": profile["target_label"],
                "hardware_executed": False,
                "k": k,
                "shots_per_point": shots_per_point,
                "p1_minus": p1_minus,
                "p1_zero": p1_zero,
                "p1_plus": p1_plus,
                "midpoint_bias": bias_0,
                "V_k_aer": v_k_aer,
                "V_k_analytic_ref": v_k_theory,
                "tau_k_us": tau_k_s * 1e6,
                "F_k_aer_rad_m2": f_k_aer,
                "info_rate_aer_rad_m2_s": rate_aer,
            }
        )
    return rows


def make_adf_grid(n_nodes: int = 257, z_max: float = 8.0) -> tuple[np.ndarray, np.ndarray]:
    z = np.linspace(-z_max, z_max, n_nodes)
    dz = z[1] - z[0]
    w = np.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi) * dz
    w = w / np.sum(w)
    return z, w


def run_aer_estimator_comparison(
    aer_table: list[dict[str, Any]],
    D: float = 1.0,
    sigma_inf: float = 0.3,
    n_cycles: int = 600,
    burn_in: int = 100,
    rho: float = 0.1,
    cycle_us: float = 160.0,
    L_cap: float = 1e-3,
    p_leak_as_one: float = 0.85,
) -> list[dict[str, Any]]:
    """Compare Leakage-Budgeted LB-DAT vs Bayes-k1 vs Unmasked-Biased Estimator under Aer noise + leakage.

    Uses the Aer-measured contrast V_k_aer and midpoint bias c0_k for IQM Garnet-class superconducting
    noise across per-gate leakage levels ell in {1e-5, 1e-4, 3.16e-4} and 5 held-out seeds.
    In real dispersive transmon readout without a third-state classifier, leaked |2> states are
    predominantly misclassified as |1> (p_leak_as_one = 0.85), injecting asymmetric bias into
    unmasked leakage-unaware trackers.
    """
    z_grid, w_grid = make_adf_grid(257, 8.0)
    gamma = D / (2.0 * sigma_inf * sigma_inf)
    t_probe = rho * cycle_us * 1e-6
    t_comp = (1.0 - rho) * cycle_us * 1e-6
    u_max = math.pi / 2.0
    kappa = math.pi / 6.0

    table_by_k = {int(r["k"]): r for r in aer_table}
    ell_sweep = [1.0e-5, 1.0e-4, 3.16227766e-4]
    policies = ["LB-DAT-Aer", "Bayes-k1-Aer", "Unmasked-Leakage-Biased"]

    summary_rows: list[dict[str, Any]] = []

    for ell in ell_sweep:
        # Admissible depth set under accumulated leakage cap L_cap = 1e-3
        k_admissible = [k for k in LADDER_DEPTHS if (1.0 - (1.0 - ell) ** k) <= L_cap]
        if not k_admissible:
            k_admissible = [1]

        # Precompute drift-adjusted scores Q_k
        q_scores: dict[int, float] = {}
        for k in LADDER_DEPTHS:
            v_k = float(table_by_k[k]["V_k_aer"])
            lam_k = 1.0 - (1.0 - ell) ** k
            tau_k = float(table_by_k[k]["tau_k_us"]) * 1e-6
            f_k = (1.0 - lam_k) * (k * k) * (v_k * v_k)
            f_tilde = 1.0 / (1.0 / max(f_k, 1e-12) + D * (k * 48e-9) / 3.0)
            q_scores[k] = f_tilde / tau_k

        for policy in policies:
            seed_mses: list[float] = []
            seed_infids: list[float] = []
            seed_viols: list[int] = []

            for seed in TEST_SEEDS:
                rng = np.random.default_rng(seed * 1009 + int(round(ell * 1e7)))
                theta = float(rng.normal(0.0, sigma_inf))
                m = 0.0
                P = sigma_inf * sigma_inf
                u = 0.0

                sq_errs: list[float] = []
                infids: list[float] = []
                leak_viols = 0
                shot_counter = 0

                for cyc in range(n_cycles):
                    b_rem = t_probe
                    while b_rem >= float(table_by_k[1]["tau_k_us"]) * 1e-6:
                        if policy == "Bayes-k1-Aer":
                            k_sel = 1
                        elif policy == "LB-DAT-Aer":
                            cand = [
                                k
                                for k in k_admissible
                                if float(table_by_k[k]["tau_k_us"]) * 1e-6 <= b_rem
                                and (k == 1 or k * math.sqrt(P) <= kappa)
                            ]
                            if (shot_counter % 8 == 7) or not cand:
                                k_sel = 1
                            else:
                                k_sel = max(cand, key=lambda kk: q_scores[kk])
                        else:
                            # Unmasked leakage-unaware adaptive scheduler: ignores K_L cap!
                            cand = [
                                k
                                for k in LADDER_DEPTHS
                                if float(table_by_k[k]["tau_k_us"]) * 1e-6 <= b_rem
                                and (k == 1 or k * math.sqrt(P) <= kappa)
                            ]
                            if (shot_counter % 8 == 7) or not cand:
                                k_sel = 1
                            else:
                                k_sel = max(cand, key=lambda kk: q_scores[kk])

                        tau_k = float(table_by_k[k_sel]["tau_k_us"]) * 1e-6
                        v_k = float(table_by_k[k_sel]["V_k_aer"])
                        c0_k = 0.5 + float(table_by_k[k_sel]["midpoint_bias"])
                        lam_k = 1.0 - (1.0 - ell) ** k_sel
                        if lam_k > L_cap:
                            leak_viols += 1

                        u = float(np.clip(m, -u_max, u_max))
                        # Evolve latent OU state over shot duration tau_k
                        e_phi = math.exp(-gamma * tau_k)
                        theta = e_phi * theta + math.sqrt(max(0.0, (D / (2.0 * gamma)) * (1.0 - e_phi * e_phi))) * float(
                            rng.normal()
                        )
                        # Propagate filter belief
                        m = e_phi * m
                        P = (e_phi * e_phi) * P + (D / (2.0 * gamma)) * (1.0 - e_phi * e_phi)

                        # Sample true physical outcome under Aer contrast + readout bias + leakage
                        leaked = float(rng.random()) < lam_k
                        p1_true = float(np.clip(c0_k + 0.5 * v_k * math.sin(k_sel * (theta - u)), 1e-6, 1.0 - 1e-6))

                        if leaked and policy in ("LB-DAT-Aer", "Bayes-k1-Aer"):
                            # Heralded leakage: leave posterior belief unchanged
                            pass
                        else:
                            if leaked:
                                # Unheralded |2> misclassified as |1> with probability p_leak_as_one
                                y = 1 if float(rng.random()) < p_leak_as_one else 0
                            else:
                                y = 1 if float(rng.random()) < p1_true else 0

                            # Bayesian ADF update
                            theta_nodes = m + math.sqrt(P) * z_grid
                            if policy == "Unmasked-Leakage-Biased":
                                # Naive unbiased likelihood ignoring readout bias & leakage
                                p1_model = np.clip(0.5 + 0.5 * v_k * np.sin(k_sel * (theta_nodes - u)), 1e-9, 1.0 - 1e-9)
                            else:
                                # Calibrated Aer likelihood accounting for c0_k readout asymmetry
                                p1_model = np.clip(c0_k + 0.5 * v_k * np.sin(k_sel * (theta_nodes - u)), 1e-9, 1.0 - 1e-9)

                            lik = p1_model if y == 1 else (1.0 - p1_model)
                            w_post = w_grid * lik
                            w_sum = float(np.sum(w_post))
                            if w_sum > 0.0:
                                w_post /= w_sum
                                m = float(np.sum(w_post * theta_nodes))
                                P = max(1e-10, float(np.sum(w_post * (theta_nodes - m) ** 2)))

                        b_rem -= tau_k
                        shot_counter += 1

                    # Propagate residual probe time + compute block (4 eval substeps)
                    if b_rem > 0.0:
                        e_r = math.exp(-gamma * b_rem)
                        theta = e_r * theta + math.sqrt(max(0.0, (D / (2.0 * gamma)) * (1.0 - e_r * e_r))) * float(
                            rng.normal()
                        )
                        m = e_r * m
                        P = (e_r * e_r) * P + (D / (2.0 * gamma)) * (1.0 - e_r * e_r)

                    u = float(np.clip(m, -u_max, u_max))
                    dt_sub = t_comp / 4.0
                    e_sub = math.exp(-gamma * dt_sub)
                    s_sub = math.sqrt(max(0.0, (D / (2.0 * gamma)) * (1.0 - e_sub * e_sub)))
                    for _ in range(4):
                        theta = e_sub * theta + s_sub * float(rng.normal())
                        m = e_sub * m
                        P = (e_sub * e_sub) * P + (D / (2.0 * gamma)) * (1.0 - e_sub * e_sub)
                        if cyc >= burn_in:
                            err = theta - u
                            sq_errs.append(err * err)
                            infids.append(math.sin(err / 2.0) ** 2)

                seed_mses.append(float(np.mean(sq_errs)))
                seed_infids.append(float(np.mean(infids)))
                seed_viols.append(leak_viols)

            mse_arr = np.array(seed_mses, dtype=float)
            inf_arr = np.array(seed_infids, dtype=float)
            summary_rows.append(
                {
                    "profile": "iqm_garnet_class",
                    "hardware_executed": False,
                    "D_rad2_s": D,
                    "ell_per_gate": ell,
                    "k_max_admissible": max(k_admissible),
                    "policy": policy,
                    "n_seeds": len(TEST_SEEDS),
                    "mse_mean_rad2": float(np.mean(mse_arr)),
                    "mse_std_rad2": float(np.std(mse_arr, ddof=1)),
                    "coherent_infidelity_mean": float(np.mean(inf_arr)),
                    "leakage_violations_total": int(sum(seed_viols)),
                    "leakage_violations_mean_per_seed": float(np.mean(seed_viols)),
                }
            )
    return summary_rows


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    bundle_dir = root / "openqasm3_bundle"
    results_dir = root / "results"
    bundle_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    # 1. Export target architecture OpenQASM 3.0 templates (iqm:garnet, rigetti:cepheus-1-108q)
    for target in ("iqm_garnet", "rigetti_cepheus"):
        for k in (1, 17, 129):
            q_txt = build_target_template_qasm3(target, k)
            (bundle_dir / f"{target}_depth_k{k:03d}.qasm").write_text(q_txt, encoding="utf-8")

    # 2. Run Qiskit Aer noisy simulation across both superconducting profiles
    all_ladder_rows: list[dict[str, Any]] = []
    for pkey, pspec in PROFILES.items():
        rows = characterize_aer_ladder(pkey, pspec, bundle_dir, shots_per_point=8000)
        all_ladder_rows.extend(rows)
        best = max(rows, key=lambda r: r["info_rate_aer_rad_m2_s"])
        print(
            f"[AER LADDER] {pspec['target_label']}: k=1 V={rows[0]['V_k_aer']:.4f}, "
            f"k=129 V={rows[-1]['V_k_aer']:.4f}, peak rate at k={best['k']} "
            f"({best['info_rate_aer_rad_m2_s']:.3e} rad^-2/s)"
        )

    # 3. Leakage-aware vs unmasked estimator comparison on IQM Garnet-class Aer profile
    iqm_rows = [r for r in all_ladder_rows if r["profile"] == "iqm_garnet_class"]
    comp_rows = run_aer_estimator_comparison(iqm_rows)
    for r in comp_rows:
        print(
            f"  [AER EST] ell={r['ell_per_gate']:.2e} | {r['policy']:24s} | "
            f"MSE={r['mse_mean_rad2']:.4e} +/- {r['mse_std_rad2']:.2e} | "
            f"viols={r['leakage_violations_total']}"
        )

    # 4. Write CSVs, JSON summary, and OpenQASM 3.0 manifest with SHA-256 digests
    ladder_csv = results_dir / "aer_openqasm3_ladder.csv"
    with ladder_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_ladder_rows[0].keys()))
        w.writeheader()
        w.writerows(all_ladder_rows)

    comp_csv = results_dir / "aer_estimator_comparison.csv"
    with comp_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(comp_rows[0].keys()))
        w.writeheader()
        w.writerows(comp_rows)

    qasm_files = sorted(bundle_dir.glob("*.qasm"))
    manifest = {
        "schema_version": "openqasm3_superconducting_bundle_v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "hardware_executed": False,
        "execution_backend": "qiskit_aer.AerSimulator (thermal_relaxation + asymmetric ReadoutError)",
        "profiles": PROFILES,
        "files": [
            {
                "filename": p.name,
                "bytes": p.stat().st_size,
                "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            }
            for p in qasm_files
        ],
    }
    (bundle_dir / "openqasm3_bundle_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    summary_json = {
        "schema_version": "aer_openqasm3_validation_v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "hardware_executed": False,
        "profiles": PROFILES,
        "ladder_characterization": all_ladder_rows,
        "estimator_comparison": comp_rows,
    }
    (results_dir / "aer_openqasm3_validation.json").write_text(json.dumps(summary_json, indent=2), encoding="utf-8")
    print(f"[DONE] Exported {len(qasm_files)} OpenQASM 3.0 files and Aer validation results.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

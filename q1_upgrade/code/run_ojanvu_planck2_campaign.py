#!/usr/bin/env python3
"""Live physical 1-qubit calibration and longitudinal stability campaign on Ojanvu Planck 2.

Executes exactly 14 hardware jobs x 100 shots = 1,400 shots total (hard-capped at <= 1,400)
on Ojanvu Planck 2 (device qpu_254f9eac3455, target_device="alpha"):
  - Series A (6 jobs x 100 shots = 600 shots): Single-qubit Ry(theta) angle-calibration
    sweep across theta in {pi/2 - 0.15, pi/2 - 0.05, pi/2, pi/2 + 0.05, pi/2 + 0.15, pi}
    measuring finite-shot Fisher sensitivity, calibration error, and visibility V_hw.
  - Series B (8 jobs x 100 shots = 800 shots): Interleaved longitudinal probes alternating
    quadrature-sensitive Ry(pi/2) checks and identity-echo (X; X) checks across sequential
    wall-clock timestamps, feeding the 257-node Gaussian assumed-density tracker directly
    with real hardware measurement counts.

Scientific honesty boundary:
  Ojanvu Planck 2 is a room-temperature optical quantum-classical hybrid processor
  (hardware_executed=True), NOT a 3-level superconducting transmon with |2> leakage.
  This campaign validates 1-qubit physical calibration sensitivity, finite-shot Fisher
  scaling, readout/echo stability, and live Bayesian in-situ drift tracking on real
  hardware, kept strictly separate from simulated 3-level transmon DRAG leakage models.

Security & privacy hygiene:
  Reads OJANVU_API_KEY from environment only; never prints, logs, or writes the key or
  account PII (email or user identifiers) into output receipts.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import requests
from scipy import optimize, stats


API_BASE = "https://api.ojanvu.com/v1"
TARGET_DEVICE = "alpha"
HARD_SHOT_CAP = 1400
SHOTS_PER_JOB = 100
POLL_INTERVAL_SEC = 1.0
POLL_TIMEOUT_SEC = 180.0


def build_qasm2_ry(theta: float) -> str:
    """Build standard OpenQASM 2.0 1-qubit Ry(theta) calibration circuit."""
    return (
        "OPENQASM 2.0;\n"
        'include "qelib1.inc";\n'
        "qreg q[1];\n"
        "creg c[1];\n"
        f"ry({theta:.10f}) q[0];\n"
        "measure q[0] -> c[0];\n"
    )


def build_qasm2_xx_echo() -> str:
    """Build standard OpenQASM 2.0 1-qubit identity-echo (X; X) stability circuit."""
    return (
        "OPENQASM 2.0;\n"
        'include "qelib1.inc";\n'
        "qreg q[1];\n"
        "creg c[1];\n"
        "x q[0];\n"
        "x q[0];\n"
        "measure q[0] -> c[0];\n"
    )


def build_campaign_plan() -> list[dict[str, Any]]:
    """Construct exact 14-job x 100-shot = 1,400-shot campaign specification."""
    half_pi = math.pi / 2.0
    series_a_specs = [
        ("A1", half_pi - 0.15, -0.15, "ry(pi/2 - 0.15)"),
        ("A2", half_pi - 0.05, -0.05, "ry(pi/2 - 0.05)"),
        ("A3", half_pi, 0.00, "ry(pi/2)"),
        ("A4", half_pi + 0.05, 0.05, "ry(pi/2 + 0.05)"),
        ("A5", half_pi + 0.15, 0.15, "ry(pi/2 + 0.15)"),
        ("A6", math.pi, half_pi, "ry(pi)"),
    ]
    plan: list[dict[str, Any]] = []
    for tag, theta, offset, label in series_a_specs:
        plan.append(
            {
                "series": "A",
                "tag": tag,
                "name": f"lbdat-p06-{tag.lower()}-angle-calib",
                "probe_type": "ry_angle",
                "label": label,
                "theta_rad": theta,
                "offset_from_half_pi_rad": offset,
                "ideal_p1": math.sin(theta / 2.0) ** 2,
                "shots": SHOTS_PER_JOB,
                "circuit": build_qasm2_ry(theta),
            }
        )

    for idx in range(1, 9):
        tag = f"B{idx}"
        if idx % 2 == 1:
            plan.append(
                {
                    "series": "B",
                    "tag": tag,
                    "name": f"lbdat-p06-{tag.lower()}-quadrature",
                    "probe_type": "ry_quadrature",
                    "label": "ry(pi/2)",
                    "theta_rad": half_pi,
                    "offset_from_half_pi_rad": 0.0,
                    "ideal_p1": 0.5,
                    "shots": SHOTS_PER_JOB,
                    "circuit": build_qasm2_ry(half_pi),
                }
            )
        else:
            plan.append(
                {
                    "series": "B",
                    "tag": tag,
                    "name": f"lbdat-p06-{tag.lower()}-xx-echo",
                    "probe_type": "xx_echo",
                    "label": "x; x",
                    "theta_rad": 0.0,
                    "offset_from_half_pi_rad": None,
                    "ideal_p1": 0.0,
                    "shots": SHOTS_PER_JOB,
                    "circuit": build_qasm2_xx_echo(),
                }
            )

    total_shots = sum(int(item["shots"]) for item in plan)
    if len(plan) != 14 or total_shots != 1400 or total_shots > HARD_SHOT_CAP:
        raise ValueError(
            f"Campaign plan violates hard shot cap: jobs={len(plan)}, shots={total_shots}, cap={HARD_SHOT_CAP}"
        )
    return plan


def validate_qasm2_locally(plan: list[dict[str, Any]]) -> None:
    """Validate every OpenQASM 2.0 circuit locally via Qiskit before any API submission."""
    from qiskit import qasm2

    for item in plan:
        qc = qasm2.loads(item["circuit"])
        if qc.num_qubits != 1 or qc.num_clbits != 1:
            raise ValueError(f"Unexpected register shape in {item['tag']}: {qc.num_qubits}q/{qc.num_clbits}c")


def parse_binary_counts(counts: dict[str, Any], expected_shots: int) -> tuple[int, int]:
    """Fail-closed parser for 1-qubit binary measurement counts."""
    if not isinstance(counts, dict) or not counts:
        raise ValueError(f"Empty or malformed counts dictionary: {counts!r}")
    allowed = {"0", "1"}
    unknown = set(counts.keys()) - allowed
    if unknown:
        raise ValueError(f"Unexpected bitstrings in 1-qubit counts: {sorted(unknown)}")
    n0 = int(counts["0"]) if "0" in counts else 0
    n1 = int(counts["1"]) if "1" in counts else 0
    if n0 + n1 != expected_shots:
        raise ValueError(f"Shot total mismatch: n0={n0}, n1={n1}, expected={expected_shots}")
    return n0, n1


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score 95% confidence interval for binomial proportion k/n."""
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)
    return max(0.0, center - half), min(1.0, center + half)


def parse_iso_utc(ts: str) -> float:
    """Convert ISO-8601 UTC string to POSIX seconds."""
    if not ts:
        raise ValueError("Missing ISO UTC timestamp in Ojanvu receipt")
    return datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp()


def submit_and_poll_job(
    session: requests.Session,
    headers: dict[str, str],
    circuit: str,
    shots: int,
    name: str,
) -> dict[str, Any]:
    """Submit one circuit job to Ojanvu Planck 2 and poll until terminal state."""
    payload = {
        "circuit": circuit,
        "shots": shots,
        "name": name,
        "target_device": TARGET_DEVICE,
    }
    resp = session.post(f"{API_BASE}/jobs", headers=headers, json=payload, timeout=30)
    if resp.status_code not in (200, 201, 202):
        raise RuntimeError(f"Job submit failed ({resp.status_code}) for {name}: {resp.text[:400]}")
    sub_data = resp.json()
    job_id = sub_data["job_id"] if "job_id" in sub_data else sub_data["id"]
    if not isinstance(job_id, str) or not job_id.startswith("oj_job_"):
        raise RuntimeError(f"Unexpected job_id format from Ojanvu API: {job_id!r}")

    deadline = time.monotonic() + POLL_TIMEOUT_SEC
    last_data: dict[str, Any] = sub_data
    while time.monotonic() < deadline:
        poll = session.get(f"{API_BASE}/jobs/{job_id}", headers=headers, timeout=30)
        if poll.status_code != 200:
            raise RuntimeError(f"Poll failed ({poll.status_code}) for {job_id}: {poll.text[:400]}")
        last_data = poll.json()
        status = str(last_data["status"]).upper()
        if status == "COMPLETED":
            return last_data
        if status == "FAILED":
            raise RuntimeError(f"Ojanvu job {job_id} ({name}) FAILED: {json.dumps(last_data)[:400]}")
        time.sleep(POLL_INTERVAL_SEC)
    raise TimeoutError(f"Ojanvu job {job_id} ({name}) timed out after {POLL_TIMEOUT_SEC}s")


def sanitize_receipt(raw_job: dict[str, Any], spec: dict[str, Any]) -> dict[str, Any]:
    """Build PII-free, API-key-free verifiable receipt with SHA-256 digest."""
    n0, n1 = parse_binary_counts(raw_job["counts"], int(spec["shots"]))
    receipt_core = {
        "series": spec["series"],
        "tag": spec["tag"],
        "name": spec["name"],
        "probe_type": spec["probe_type"],
        "label": spec["label"],
        "theta_rad": spec["theta_rad"],
        "offset_from_half_pi_rad": spec["offset_from_half_pi_rad"],
        "ideal_p1": spec["ideal_p1"],
        "job_id": raw_job["job_id"],
        "status": raw_job["status"],
        "hardware_executed": True,
        "quantum_processor": raw_job["quantum_processor"],
        "device_id": raw_job["device_id"],
        "target_device": raw_job["target_device"],
        "device_name": raw_job["device_name"],
        "shots": int(raw_job["shots"]),
        "qubits": int(raw_job["qubits"]),
        "counts": {"0": n0, "1": n1},
        "p0_emp": n0 / float(raw_job["shots"]),
        "p1_emp": n1 / float(raw_job["shots"]),
        "execution_time_s": float(raw_job["execution_time"]),
        "created_at": raw_job["created_at"],
        "leased_at": raw_job["leased_at"],
        "completed_at": raw_job["completed_at"],
        "circuit_qasm2": raw_job["circuit"],
    }
    canonical = json.dumps(receipt_core, sort_keys=True, separators=(",", ":")).encode("utf-8")
    receipt_core["receipt_sha256"] = hashlib.sha256(canonical).hexdigest()
    return receipt_core


def make_adf_grid(n_nodes: int = 257, z_max: float = 8.0) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric 257-node standardized Gaussian quadrature grid matching manuscript Algorithm 1."""
    z = np.linspace(-z_max, z_max, n_nodes)
    dz = z[1] - z[0]
    w = np.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi) * dz
    w = w / np.sum(w)
    return z, w


def run_adf_tracker_on_hardware(
    quadrature_receipts: list[dict[str, Any]],
    v_hw: float,
    D_track: float,
    sigma_inf: float = 0.3,
) -> list[dict[str, Any]]:
    """Run the exact 257-node Bayesian assumed-density filter (Eqs. 24-27) on live hardware batches."""
    z_grid, w_grid = make_adf_grid(257, 8.0)
    gamma = D_track / (2.0 * sigma_inf * sigma_inf) if D_track > 0.0 else 0.0

    m = 0.0
    P = sigma_inf * sigma_inf
    t0 = parse_iso_utc(quadrature_receipts[0]["completed_at"])
    prev_t = t0
    cum_shots = 0
    cum_n1 = 0
    trace: list[dict[str, Any]] = []

    for step_idx, rec in enumerate(quadrature_receipts):
        t_now = parse_iso_utc(rec["completed_at"])
        dt = max(0.0, t_now - prev_t)
        if step_idx > 0 and dt > 0.0:
            if gamma > 0.0:
                m_pred = math.exp(-gamma * dt) * m
                P_pred = math.exp(-2.0 * gamma * dt) * P + (D_track / (2.0 * gamma)) * (
                    1.0 - math.exp(-2.0 * gamma * dt)
                )
            else:
                m_pred = m
                P_pred = P + D_track * dt
        else:
            m_pred = m
            P_pred = P

        n0 = int(rec["counts"]["0"])
        n1 = int(rec["counts"]["1"])
        shots = n0 + n1
        cum_shots += shots
        cum_n1 += n1

        theta_nodes = m_pred + math.sqrt(P_pred) * z_grid
        # Single-quadrature likelihood at k=1, phi=-pi/2: P(1|e) = (1 + V * sin(e))/2
        p1_nodes = np.clip(0.5 * (1.0 + v_hw * np.sin(theta_nodes)), 1e-12, 1.0 - 1e-12)
        log_like = n1 * np.log(p1_nodes) + n0 * np.log(1.0 - p1_nodes)
        log_w = np.log(np.clip(w_grid, 1e-300, None)) + log_like
        log_w -= float(np.max(log_w))
        w_post = np.exp(log_w)
        w_post /= float(np.sum(w_post))

        m_post = float(np.sum(w_post * theta_nodes))
        P_post = float(np.sum(w_post * (theta_nodes - m_post) ** 2))
        sigma_post = math.sqrt(max(P_post, 1e-15))

        # Single-batch MLE angle estimate (clipped inside [-1, 1] / v_hw)
        p1_emp = n1 / float(shots)
        sin_arg = float(np.clip((2.0 * p1_emp - 1.0) / v_hw, -1.0, 1.0))
        theta_mle_batch = math.asin(sin_arg)
        cr_se_batch = math.sqrt(max(1e-12, (1.0 - (v_hw * math.sin(theta_mle_batch)) ** 2)) / (shots * v_hw * v_hw))
        cr_se_cum = 1.0 / math.sqrt(cum_shots * v_hw * v_hw)

        trace.append(
            {
                "step": step_idx + 1,
                "tag": rec["tag"],
                "job_id": rec["job_id"],
                "completed_at": rec["completed_at"],
                "elapsed_wall_s": t_now - t0,
                "dt_wall_s": dt,
                "shots": shots,
                "cum_shots": cum_shots,
                "n0": n0,
                "n1": n1,
                "p1_emp": p1_emp,
                "theta_mle_batch_rad": theta_mle_batch,
                "cr_se_batch_rad": cr_se_batch,
                "cr_se_cum_rad": cr_se_cum,
                "D_track_rad2_s": D_track,
                "m_pred_rad": m_pred,
                "sigma_pred_rad": math.sqrt(P_pred),
                "m_post_rad": m_post,
                "P_post_rad2": P_post,
                "sigma_post_rad": sigma_post,
                "coherent_infidelity_post": math.sin(m_post / 2.0) ** 2,
            }
        )
        m, P = m_post, P_post
        prev_t = t_now

    return trace


def analyze_campaign(receipts: list[dict[str, Any]], device_snapshot: dict[str, Any]) -> dict[str, Any]:
    """Compute rigorous statistical metrology and Bayesian tracker analysis on live hardware receipts."""
    series_a = [r for r in receipts if r["series"] == "A"]
    series_b = [r for r in receipts if r["series"] == "B"]
    b_quad = [r for r in series_b if r["probe_type"] == "ry_quadrature"]
    b_echo = [r for r in series_b if r["probe_type"] == "xx_echo"]

    # 1. Series A visibility & static offset fit via exact Binomial MLE
    thetas_a = np.array([r["theta_rad"] for r in series_a], dtype=float)
    n1_a = np.array([r["counts"]["1"] for r in series_a], dtype=float)
    n0_a = np.array([r["counts"]["0"] for r in series_a], dtype=float)
    n_a = n1_a + n0_a

    def neg_log_lik(params: np.ndarray) -> float:
        vis, delta = params
        p1 = np.clip(0.5 * (1.0 - vis * np.cos(thetas_a + delta)), 1e-12, 1.0 - 1e-12)
        return -float(np.sum(n1_a * np.log(p1) + n0_a * np.log(1.0 - p1)))

    res_mle = optimize.minimize(
        neg_log_lik,
        x0=np.array([0.99, 0.0]),
        bounds=[(0.5, 1.0), (-0.5, 0.5)],
        method="L-BFGS-B",
    )
    if not res_mle.success:
        raise RuntimeError(f"Series A MLE fit failed: {res_mle.message}")
    v_hw_mle = float(res_mle.x[0])
    delta_hw_mle = float(res_mle.x[1])

    # Also evaluate exact goodness-of-fit vs ideal P(1) = sin^2(theta/2)
    series_a_rows: list[dict[str, Any]] = []
    chi2_ideal = 0.0
    for r in series_a:
        n = int(r["shots"])
        n1 = int(r["counts"]["1"])
        p1_emp = n1 / float(n)
        ci_lo, ci_hi = wilson_ci(n1, n)
        theta = float(r["theta_rad"])
        p1_ideal = float(r["ideal_p1"])
        p1_fit = 0.5 * (1.0 - v_hw_mle * math.cos(theta + delta_hw_mle))

        # Local Fisher information per shot for Ry(theta): I(theta) = V^2 sin^2(theta) / (1 - V^2 cos^2(theta))
        v_eval = min(v_hw_mle, 0.9999)
        denom_fi = max(1e-9, 1.0 - (v_eval * math.cos(theta)) ** 2)
        fisher_per_shot = (v_eval * v_eval * (math.sin(theta) ** 2)) / denom_fi
        cr_se = (1.0 / math.sqrt(n * fisher_per_shot)) if fisher_per_shot > 1e-9 else None

        # Angle inversion for the 5 quadrature-region points (theta < pi)
        if abs(theta - math.pi) > 1e-6:
            cos_arg = float(np.clip((1.0 - 2.0 * p1_emp) / v_eval, -1.0, 1.0))
            theta_hat = math.acos(cos_arg)
            angle_err = theta_hat - theta
        else:
            theta_hat = None
            angle_err = None

        if 0.0 < p1_ideal < 1.0:
            chi2_ideal += ((n1 - n * p1_ideal) ** 2) / (n * p1_ideal * (1.0 - p1_ideal))

        series_a_rows.append(
            {
                "tag": r["tag"],
                "job_id": r["job_id"],
                "label": r["label"],
                "theta_rad": theta,
                "offset_from_half_pi_rad": r["offset_from_half_pi_rad"],
                "shots": n,
                "n0": int(r["counts"]["0"]),
                "n1": n1,
                "p1_emp": p1_emp,
                "wilson_lo": ci_lo,
                "wilson_hi": ci_hi,
                "p1_ideal": p1_ideal,
                "p1_mle_fit": p1_fit,
                "fisher_per_shot_rad_m2": fisher_per_shot,
                "cr_se_rad": cr_se,
                "theta_hat_rad": theta_hat,
                "angle_err_rad": angle_err,
                "execution_time_s": r["execution_time_s"],
                "completed_at": r["completed_at"],
            }
        )

    quad_errs_a = [abs(row["angle_err_rad"]) for row in series_a_rows if row["angle_err_rad"] is not None]
    quad_cr_a = [row["cr_se_rad"] for row in series_a_rows if row["cr_se_rad"] is not None]
    rmse_a = math.sqrt(float(np.mean([e * e for e in quad_errs_a])))
    mean_cr_a = float(np.mean(quad_cr_a))
    # Chi-square p-value for the 5 interior points (df=5)
    p_chi2_ideal_a = float(1.0 - stats.chi2.cdf(chi2_ideal, df=5))

    # 2. Series B echo checks (x; x -> ideal |0>) & ry(pi) visibility check
    echo_n0_total = sum(int(r["counts"]["0"]) for r in b_echo)
    echo_shots_total = sum(int(r["shots"]) for r in b_echo)
    echo_fidelity = echo_n0_total / float(echo_shots_total)
    echo_ci_lo, echo_ci_hi = wilson_ci(echo_n0_total, echo_shots_total)

    ry_pi_rec = [r for r in series_a if r["tag"] == "A6"][0]
    ry_pi_p1 = int(ry_pi_rec["counts"]["1"]) / float(ry_pi_rec["shots"])
    ry_pi_ci_lo, ry_pi_ci_hi = wilson_ci(int(ry_pi_rec["counts"]["1"]), int(ry_pi_rec["shots"]))

    # Readout / SPAM bias summary: P(1 | X;X) vs 1 - P(1 | Ry(pi))
    p_err_0 = 1.0 - echo_fidelity
    p_err_1 = 1.0 - ry_pi_p1
    readout_bias = p_err_1 - p_err_0

    # 3. Longitudinal quadrature sequence (A3 + B1, B3, B5, B7 = 5 sequential ry(pi/2) probes, 500 shots)
    # Also analyze Series B-only quadrature (4 probes, 400 shots)
    all_nom_quad = [r for r in receipts if r["label"] == "ry(pi/2)"]
    p1_quad_b = np.array([r["p1_emp"] for r in b_quad], dtype=float)
    p1_quad_all = np.array([r["p1_emp"] for r in all_nom_quad], dtype=float)
    var_p1_b = float(np.var(p1_quad_b, ddof=1))
    var_p1_all = float(np.var(p1_quad_all, ddof=1))
    shot_noise_var = 0.25 / SHOTS_PER_JOB  # 0.0025 at N=100

    # Exact binomial dispersion test around p=0.5 for the 4 Series-B and 5 combined quadrature jobs
    chi2_disp_b = float(np.sum((np.array([r["counts"]["1"] for r in b_quad]) - 50.0) ** 2 / 25.0))
    p_disp_b = float(1.0 - stats.chi2.cdf(chi2_disp_b, df=len(b_quad)))
    chi2_disp_all = float(np.sum((np.array([r["counts"]["1"] for r in all_nom_quad]) - 50.0) ** 2 / 25.0))
    p_disp_all = float(1.0 - stats.chi2.cdf(chi2_disp_all, df=len(all_nom_quad)))

    # Method-of-moments excess drift variance estimate (clipped at 0 if shot-noise-dominated)
    # Since P(1) ~ 0.5 + 0.5 * V * e, Var(P_hat) = 0.25/N + 0.25 * V^2 * Var(e)
    excess_var_p1_all = max(0.0, var_p1_all - shot_noise_var)
    est_drift_var_rad2 = excess_var_p1_all / max(1e-6, 0.25 * v_hw_mle * v_hw_mle)
    wall_span_all_s = parse_iso_utc(all_nom_quad[-1]["completed_at"]) - parse_iso_utc(all_nom_quad[0]["completed_at"])
    wall_span_campaign_s = parse_iso_utc(receipts[-1]["completed_at"]) - parse_iso_utc(receipts[0]["completed_at"])

    # Run our exact 257-node Bayesian ADF tracker on all 5 sequential ry(pi/2) hardware probes
    # under low-drift optical model (D = 1e-4 rad^2/s) AND moderate superconducting prior (D = 1e-2 rad^2/s)
    v_tracker = min(max(v_hw_mle, 0.90), 0.9999)
    tracker_low_drift = run_adf_tracker_on_hardware(all_nom_quad, v_hw=v_tracker, D_track=1e-4)
    tracker_sc_prior = run_adf_tracker_on_hardware(all_nom_quad, v_hw=v_tracker, D_track=1e-2)
    tracker_b_only = run_adf_tracker_on_hardware(b_quad, v_hw=v_tracker, D_track=1e-4)

    return {
        "campaign_metadata": {
            "platform": "Ojanvu Planck 2",
            "hardware_executed": True,
            "device_id": device_snapshot["id"],
            "device_name": device_snapshot["name"],
            "device_model": device_snapshot["device_model"],
            "optical_status": device_snapshot["optical_status"],
            "is_physically_present": device_snapshot["is_physically_present"],
            "total_jobs": len(receipts),
            "total_shots": sum(int(r["shots"]) for r in receipts),
            "hard_shot_cap": HARD_SHOT_CAP,
            "shot_cap_respected": sum(int(r["shots"]) for r in receipts) <= HARD_SHOT_CAP,
            "campaign_start_utc": receipts[0]["created_at"],
            "campaign_end_utc": receipts[-1]["completed_at"],
            "campaign_wall_span_s": wall_span_campaign_s,
            "mean_execution_time_s": float(np.mean([r["execution_time_s"] for r in receipts])),
            "scientific_honesty_boundary": (
                "Ojanvu Planck 2 is a room-temperature optical quantum-classical hybrid processor "
                "(99.98% 1Q pyGSTi CPTP benchmark; classical-optical hybrid regime |S| <= 2.0), "
                "not a 3-level superconducting transmon with |2> leakage. These receipts validate "
                "physical 1-qubit angle-calibration Fisher sensitivity, echo/readout stability, "
                "and live Bayesian in-situ drift tracking on physical hardware, strictly separated "
                "from simulated 3-level transmon DRAG leakage models."
            ),
        },
        "series_a_metrology": {
            "n_jobs": len(series_a),
            "total_shots": sum(int(r["shots"]) for r in series_a),
            "visibility_mle": v_hw_mle,
            "static_angle_offset_mle_rad": delta_hw_mle,
            "rmse_angle_err_rad_5pts": rmse_a,
            "mean_cramer_rao_se_rad_5pts": mean_cr_a,
            "rmse_to_cr_ratio": rmse_a / mean_cr_a,
            "chi2_vs_ideal_5pts": chi2_ideal,
            "p_value_chi2_vs_ideal": p_chi2_ideal_a,
            "ry_pi_p1": ry_pi_p1,
            "ry_pi_wilson_95ci": [ry_pi_ci_lo, ry_pi_ci_hi],
            "points": series_a_rows,
        },
        "series_b_longitudinal": {
            "n_jobs": len(series_b),
            "total_shots": sum(int(r["shots"]) for r in series_b),
            "n_quadrature_jobs_series_b": len(b_quad),
            "n_quadrature_jobs_combined_with_A3": len(all_nom_quad),
            "n_echo_jobs": len(b_echo),
            "echo_survival_fidelity_400shots": echo_fidelity,
            "echo_survival_wilson_95ci": [echo_ci_lo, echo_ci_hi],
            "spam_err_0_from_xx": p_err_0,
            "spam_err_1_from_ry_pi": p_err_1,
            "readout_bias_p1err_minus_p0err": readout_bias,
            "quadrature_p1_mean_series_b": float(np.mean(p1_quad_b)),
            "quadrature_p1_mean_combined_500shots": float(np.mean(p1_quad_all)),
            "quadrature_p1_var_series_b": var_p1_b,
            "quadrature_p1_var_combined": var_p1_all,
            "binomial_shot_noise_var_N100": shot_noise_var,
            "chi2_dispersion_series_b": chi2_disp_b,
            "p_value_dispersion_series_b": p_disp_b,
            "chi2_dispersion_combined_5jobs": chi2_disp_all,
            "p_value_dispersion_combined_5jobs": p_disp_all,
            "estimated_excess_drift_var_rad2": est_drift_var_rad2,
            "quadrature_wall_span_s": wall_span_all_s,
            "tracker_low_drift_D1e-4": tracker_low_drift,
            "tracker_sc_prior_D1e-2": tracker_sc_prior,
            "tracker_series_b_only_D1e-4": tracker_b_only,
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Execute live 14-job (1,400-shot) Ojanvu Planck 2 hardware campaign.")
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "results",
        help="Output directory for receipts JSON and CSV tables.",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate QASM circuits and shot cap locally without submitting API jobs.",
    )
    args = ap.parse_args()

    plan = build_campaign_plan()
    validate_qasm2_locally(plan)
    total_planned = sum(int(item["shots"]) for item in plan)
    print(f"[PREFLIGHT] Validated {len(plan)} OpenQASM 2.0 circuits locally; total shots = {total_planned} (cap {HARD_SHOT_CAP}).")

    if args.dry_run:
        print("[DRY-RUN] Exiting before any live hardware submission.")
        return 0

    api_key = os.environ.get("OJANVU_API_KEY")
    if not api_key:
        print("ERROR: OJANVU_API_KEY is not set in environment.", file=sys.stderr)
        return 2

    headers = {
        "Authorization": f"Bearer {api_key}",
        "X-API-Key": api_key,
        "Content-Type": "application/json",
    }

    session = requests.Session()
    dev_resp = session.get(f"{API_BASE}/devices", headers=headers, timeout=20)
    if dev_resp.status_code != 200:
        raise RuntimeError(f"Failed to query Ojanvu /devices ({dev_resp.status_code}): {dev_resp.text[:300]}")
    devices = dev_resp.json()["devices"]
    alpha_list = [d for d in devices if d["name"] == TARGET_DEVICE]
    if not alpha_list:
        raise RuntimeError(f"Target device '{TARGET_DEVICE}' not found in /devices")
    dev_snap = alpha_list[0]
    if str(dev_snap["status"]).upper() != "ONLINE":
        raise RuntimeError(f"Target device '{TARGET_DEVICE}' is not ONLINE: {dev_snap['status']}")
    print(
        f"[DEVICE] {dev_snap['device_model']} ({dev_snap['id']}, name={dev_snap['name']}) "
        f"status={dev_snap['status']} optical_status={dev_snap['optical_status']}"
    )

    receipts: list[dict[str, Any]] = []
    submitted_shots = 0

    for item in plan:
        shots = int(item["shots"])
        if submitted_shots + shots > HARD_SHOT_CAP:
            raise RuntimeError(f"Hard shot cap exceeded: {submitted_shots} + {shots} > {HARD_SHOT_CAP}")
        raw_job = submit_and_poll_job(
            session=session,
            headers=headers,
            circuit=item["circuit"],
            shots=shots,
            name=item["name"],
        )
        submitted_shots += shots
        rec = sanitize_receipt(raw_job, item)
        receipts.append(rec)
        print(
            f"  [{rec['tag']}] {rec['job_id']} | {rec['label']:15s} | "
            f"counts=0:{rec['counts']['0']:3d}, 1:{rec['counts']['1']:3d} | "
            f"p1={rec['p1_emp']:.2f} (ideal {rec['ideal_p1']:.3f}) | "
            f"t={rec['execution_time_s']:.3f}s | cum_shots={submitted_shots}/{HARD_SHOT_CAP}"
        )

    analysis = analyze_campaign(receipts, dev_snap)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    receipts_payload = {
        "schema_version": "ojanvu_planck2_calib_v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "metadata": analysis["campaign_metadata"],
        "receipts": receipts,
    }
    receipts_json = args.out_dir / "ojanvu_planck2_receipts.json"
    receipts_json.write_text(json.dumps(receipts_payload, indent=2), encoding="utf-8")

    analysis_json = args.out_dir / "ojanvu_planck2_analysis.json"
    analysis_json.write_text(json.dumps(analysis, indent=2), encoding="utf-8")

    # Export clean CSVs for plotting and reproducibility
    a_csv = args.out_dir / "ojanvu_series_a_metrology.csv"
    a_fields = [
        "tag", "job_id", "label", "theta_rad", "offset_from_half_pi_rad", "shots",
        "n0", "n1", "p1_emp", "wilson_lo", "wilson_hi", "p1_ideal", "p1_mle_fit",
        "fisher_per_shot_rad_m2", "cr_se_rad", "theta_hat_rad", "angle_err_rad",
        "execution_time_s", "completed_at",
    ]
    with a_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=a_fields)
        w.writeheader()
        w.writerows(analysis["series_a_metrology"]["points"])

    b_csv = args.out_dir / "ojanvu_series_b_tracker.csv"
    b_rows = analysis["series_b_longitudinal"]["tracker_low_drift_D1e-4"]
    with b_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(b_rows[0].keys()))
        w.writeheader()
        w.writerows(b_rows)

    b_sc_csv = args.out_dir / "ojanvu_series_b_tracker_sc_prior.csv"
    b_sc_rows = analysis["series_b_longitudinal"]["tracker_sc_prior_D1e-2"]
    with b_sc_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(b_sc_rows[0].keys()))
        w.writeheader()
        w.writerows(b_sc_rows)

    echo_csv = args.out_dir / "ojanvu_series_b_echo.csv"
    echo_recs = [r for r in receipts if r["probe_type"] == "xx_echo"]
    t_start = parse_iso_utc(receipts[0]["completed_at"])
    with echo_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["tag", "job_id", "elapsed_wall_s", "shots", "n0", "n1", "survival_p0", "execution_time_s", "completed_at"],
        )
        w.writeheader()
        for r in echo_recs:
            w.writerow(
                {
                    "tag": r["tag"],
                    "job_id": r["job_id"],
                    "elapsed_wall_s": parse_iso_utc(r["completed_at"]) - t_start,
                    "shots": r["shots"],
                    "n0": r["counts"]["0"],
                    "n1": r["counts"]["1"],
                    "survival_p0": r["p0_emp"],
                    "execution_time_s": r["execution_time_s"],
                    "completed_at": r["completed_at"],
                }
            )

    print(f"[DONE] Saved receipts ({len(receipts)} jobs, {submitted_shots} shots) to {receipts_json}")
    print(
        f"[SUMMARY] V_hw_MLE={analysis['series_a_metrology']['visibility_mle']:.4f}, "
        f"delta_hw={analysis['series_a_metrology']['static_angle_offset_mle_rad']:+.4f} rad, "
        f"RMSE_5pts={analysis['series_a_metrology']['rmse_angle_err_rad_5pts']:.4f} rad "
        f"(CR_SE={analysis['series_a_metrology']['mean_cramer_rao_se_rad_5pts']:.4f} rad), "
        f"Echo_F={analysis['series_b_longitudinal']['echo_survival_fidelity_400shots']:.4f}, "
        f"Ry(pi)_p1={analysis['series_a_metrology']['ry_pi_p1']:.4f}, "
        f"disp_p={analysis['series_b_longitudinal']['p_value_dispersion_combined_5jobs']:.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

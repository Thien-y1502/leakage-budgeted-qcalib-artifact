# Leakage-Budgeted Information Limits and Adaptive In-Situ Calibration of Drifting Quantum Gates

**Public Reproducibility Code, Live Optical Hardware Receipts, OpenQASM 3.0 Benchmarks, and Publication Vector Figures**

Reproducibility artifact for leakage-budgeted quantum gate calibration under Ornstein--Uhlenbeck (OU) and telegraph drift, covering three-level DRAG transmon physics sweeps, Bayesian depth-adaptive tracking (LB-DAT), constrained PPO controls, live single-qubit optical hardware measurements on Ojanvu Planck 2, and portable OpenQASM 3.0 Qiskit Aer superconducting benchmarks.

## Quick CPU Start (scikit-learn / NumPy / SciPy — No PyTorch Required)

Verify the archived OU drift scaling (`s2_summary.csv`), OpenQASM 3.0 Aer Fisher depth ladders (`LinearRegression`), drift-regime surrogates (`Ridge`, `MLPRegressor`), live 600-shot Ojanvu Planck 2 response calibration (`LogisticRegression`), and exact 257-node Bayesian assumed-density filter parity on CPU without Qiskit or PyTorch, writing plots into `outputs_cpu/`:

```bash
pip install -r requirements_cpu.txt
python run_sklearn_repro.py
```

## Repository Structure

- `q1_upgrade/` — Upgraded hardware-and-simulation artifact for the revised manuscript:
  - `q1_upgrade/code/` — Live Ojanvu Planck 2 campaign runner (`run_ojanvu_planck2_campaign.py`), OpenQASM 3.0 + Qiskit Aer superconducting validation runner (`run_openqasm3_aer_bundle.py`), and unified vector figure builder (`generate_all_figures.py`).
  - `q1_upgrade/results/` — Verifiable live hardware receipts (`ojanvu_planck2_receipts.json`, 14 jobs × 100 shots = 1,400 shots, `hardware_executed = true`), statistical analysis (`ojanvu_planck2_analysis.json`), Qiskit Aer validation tables (`hardware_executed = false`), and preserved three-level transmon simulation tables.
  - `q1_upgrade/openqasm3_bundle/` — 13 barrier-protected OpenQASM 3.0 calibration probes (`k = 1..129`) plus native-gate templates for IQM Garnet (`iqm:garnet`) and Rigetti Cepheus (`rigetti:cepheus-1-108q`) with SHA-256 manifest.
  - `q1_upgrade/figures/` — All 7 publication-grade Type-42 vector PDF figures (`fig1.pdf` through `fig7.pdf`) and `figures_manifest.json`.
  - `q1_upgrade/SHA256SUMS.txt` — Complete SHA-256 integrity manifest for all files in `q1_upgrade/`.
- `reproducibility/` — Preserved baseline three-level transmon simulation CSV/JSON records.
- `figures_studio/` — Earlier standalone figure sources and metadata.
- `requirements.txt` — Python dependencies required to reproduce simulations, OpenQASM 3.0 Aer benchmarks, and figures.
- `SHA256SUMS.txt` — Root cryptographic integrity manifest.
- `CITATION.cff` & `.zenodo.json` — Structured citation and archival metadata.

## Scientific Honesty Boundary

- **Live Physical Hardware (`hardware_executed = true`):** `q1_upgrade/results/ojanvu_planck2_receipts.json` records 14 live jobs (`1,400` shots exact, `oj_job_*` identifiers) executed on Ojanvu Planck 2 (`qpu_254f9eac3455`, unit `alpha`), a room-temperature optical quantum-classical hybrid processor (`99.98%` single-qubit pyGSTi CPTP benchmark; $|S| \le 2.0$). These receipts validate physical single-qubit Fisher calibration sensitivity, echo survival (`400/400`), readout symmetry, and live 257-node Bayesian posterior tracking; Ojanvu Planck 2 does **not** possess a weakly anharmonic superconducting $|2\rangle$ leakage level.
- **Simulated Superconducting Physics (`hardware_executed = false`):** Three-level DRAG pulse sweeps, long-horizon OU/telegraph tracking, PPO runs, and OpenQASM 3.0 Qiskit Aer Garnet-class / Cepheus-class noise benchmarks are strictly separated simulation experiments.

## Quick Reproduction

```bash
pip install -r requirements.txt
python q1_upgrade/code/run_openqasm3_aer_bundle.py
python q1_upgrade/code/generate_all_figures.py
```

Running `q1_upgrade/code/run_ojanvu_planck2_campaign.py --dry-run` validates all 14 OpenQASM 2.0 circuits locally without requiring an API key; live hardware execution requires `OJANVU_API_KEY` in the environment.

## License

Released under the [MIT License](LICENSE).

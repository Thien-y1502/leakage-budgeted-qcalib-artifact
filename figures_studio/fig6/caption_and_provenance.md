# fig6: Learned PPO schedulers versus Bayesian depth adaptation under OU and telegraph drift



**Research Question:** RQ4 (Policy Invariance & Non-Gaussian Mismatch)



**Source Data:** `relative-artifact-path` (SHA-256: `23c01c96f276e0f8f68f33bdcde77001c789ceeac94f33c089ebc1a4c8dc48cd`)



**Rows:** 12



## Publication Caption

Comparison of mean log-MSE with 95% Student-t confidence intervals at D = 1 rad^2/s under (a) stationary OU drift and (b) OU drift augmented with symmetric telegraph jumps (rate 200 s^-1, magnitude 0.05 rad). Circle markers denote deterministic-rule baselines evaluated across n = 5 held-out drift seeds, whereas diamond markers denote learned PPO actors (MLP, compact MLP, and 4-qubit VQC) evaluated across n = 5 independent training runs of 60 episodes under the same admissible depth mask. Consistent with Corollary 1.2, neither classical nor variational learned actors outperform the Bayesian depth-adaptive rule in either setting.



## QA Log

- QA-0 (Data fidelity): PASS (plot_data.csv matches frozen source SHA-256)

- QA-1 (Vector/SVG live text): PASS (svg.fonttype=none, pdf.fonttype=42)

- QA-2 (Colorblind safety): PASS (Okabe-Ito palette + redundant markers/linestyles)


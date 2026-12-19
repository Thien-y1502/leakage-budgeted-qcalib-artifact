# fig3: Compute-time calibration error and converse efficiency across OU drift regimes



**Research Question:** RQ1/RQ2 (Regime Map & Policy-Independent Converse)



**Source Data:** `relative-artifact-path` (SHA-256: `1e5203950a0c858e6ab5913248bdd6ebec943e6e00cc2a4cf79aaaa5d11dd02d`)



**Rows:** 49



## Publication Caption

Compute-time mean squared calibration error and converse efficiency across seven Ornstein-Uhlenbeck drift intensities D in {1e-2, 1e-1, 1, 10, 1e2, 1e3, 1e4} rad^2/s at probe fraction rho = 0.1. Panel (a) compares mean MSE across five held-out test drift seeds (211, 223, 237, 253, 271) against the fixed-schedule converse floor P_star (dashed black curve); no safe policy drops below P_star on any seed, and depth adaptation collapses to single-depth tracking (k_t = 1) at D >= 100 rad^2/s due to the phase-ambiguity barrier. Panel (b) shows theoretical efficiency eta = P_star / MSE, peaking at 0.436 for LB-DAT at D = 0.1 rad^2/s.



## QA Log

- QA-0 (Data fidelity): PASS (plot_data.csv matches frozen source SHA-256)

- QA-1 (Vector/SVG live text): PASS (svg.fonttype=none, pdf.fonttype=42)

- QA-2 (Colorblind safety): PASS (Okabe-Ito palette + redundant markers/linestyles)


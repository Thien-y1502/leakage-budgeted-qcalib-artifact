# fig1: Transmon physical leakage constraint and classical-record adaptive calibration loop



**Research Question:** RQ0 (Conceptual Architecture & Converse Boundary)



**Source Data:** relative-artifact-path (SHA-256: 76c80a39aeb3d4115fd59ff0e78153408a3ebfd4f4b02292bee903d09dcbe69e)



**Rows:** 14



## Publication Caption

Transmon physical leakage constraint and classical-record adaptive calibration loop. Panel (a) shows the driven three-level transmon model with anharmonicity alpha/(2*pi) = -0.22 GHz, Gaussian DRAG quadratures Omega_x and Omega_y, transient peak-leakage constraint sup_t P_2(t) <= L = 1e-3 (selecting the shortest admissible 48 ns gate while rejecting 40 ns), and the induced probe family. Panel (b) separates the quantum probe/compute subsystem from classical inference across the classical-record information boundary H_t: the controller observes only discrete outcomes Y_t in {0, 1, perp}, updates the 257-node Gaussian belief (m_t, P_t), enforces the leakage-budget mask K_L and phase-ambiguity guard k_t * sigma_t <= pi/6, and applies bounded feedback u_t = clip(m_t), obeying the policy-independent converse floor E_C(pi) >= P_star (Theorem 2 and Corollary 3).



## QA Log

- QA-0 (Data fidelity): PASS (plot_data.csv matches frozen source SHA-256)

- QA-1 (Vector/SVG live text): PASS (svg.fonttype=none, pdf.fonttype=42)

- QA-2 (Colorblind safety): PASS (Okabe-Ito palette + redundant markers/linestyles)


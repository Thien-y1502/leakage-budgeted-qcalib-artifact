# fig5: Observed mean coherent infidelity versus analytic necessary drift thresholds



**Research Question:** RQ3 (Mean-Infidelity Safety Threshold)



**Source Data:** `relative-artifact-path` (SHA-256: `e0aea279bcecfaf2411901f9c442723372c4a50372db526dde3f189ece9659aa`)



**Rows:** 45



## Publication Caption

Mean coherent over-rotation infidelity averaged over compute blocks across seven OU drift intensities (five held-out drift seeds per policy) compared against reference budgets eps_avg in {1e-5, 1e-4, 1e-3}. Black stars mark the Corollary 2.1 analytic necessary drift thresholds D_crit^avg = 2.05, 201, and 2.23e4 rad^2/s, beyond which no measurable classical-record policy can satisfy the corresponding mean-infidelity budget. The unsafe 40 ns design lowers infidelity only by violating the probe peak-leakage constraint.



## QA Log

- QA-0 (Data fidelity): PASS (plot_data.csv matches frozen source SHA-256)

- QA-1 (Vector/SVG live text): PASS (svg.fonttype=none, pdf.fonttype=42)

- QA-2 (Colorblind safety): PASS (Okabe-Ito palette + redundant markers/linestyles)


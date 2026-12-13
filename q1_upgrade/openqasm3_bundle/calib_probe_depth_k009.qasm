OPENQASM 3.0;
include "stdgates.inc";
// Leakage-budgeted adaptive calibration probe (superconducting hardware-ready template)
// Depth k=9, gate_angle=0.00000000 rad, quadrature_shift=-1.57079633 rad
qubit[1] q;
bit[1] c;
rx(pi/2) q[0];
barrier q[0];
rx(0.0000000000) q[0];
barrier q[0];
rx(0.0000000000) q[0];
barrier q[0];
rx(0.0000000000) q[0];
barrier q[0];
rx(0.0000000000) q[0];
barrier q[0];
rx(0.0000000000) q[0];
barrier q[0];
rx(0.0000000000) q[0];
barrier q[0];
rx(0.0000000000) q[0];
barrier q[0];
rx(0.0000000000) q[0];
barrier q[0];
rx(0.0000000000) q[0];
barrier q[0];
c[0] = measure q[0];

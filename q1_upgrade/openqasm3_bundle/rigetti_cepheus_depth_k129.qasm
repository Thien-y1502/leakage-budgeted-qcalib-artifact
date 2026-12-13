OPENQASM 3.0;
include "stdgates.inc";
// Target: rigetti:cepheus-1-108q compatible OpenQASM 3.0 depth-129 calibration probe
// Native single-qubit decomposition via rx(+-pi/2) and virtual rz; barriers prevent folding.
input float[64] eps_corr;
qubit[1] q;
bit[1] c;
rx(pi/2) q[0];
barrier q[0];
for int i in [0:128] {
  rz(eps_corr) q[0];
  rx(pi/2) q[0];
  barrier q[0];
  rx(-pi/2) q[0];
  barrier q[0];
}
c[0] = measure q[0];

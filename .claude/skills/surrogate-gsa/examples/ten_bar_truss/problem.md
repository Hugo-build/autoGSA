# Case II — ten-bar planar truss

Rank the uncertain structural parameters that drive the tip displacement of the classic
ten-bar truss (two 9.14 m bays, 9.14 m high, pinned at nodes 5 and 6), using an
active-learning Kriging surrogate instead of brute-force Monte Carlo on the FE solver.

Model: linear-elastic direct-stiffness solution of K(u) x = F(u) for every sample.
Quantity of interest: downward vertical displacement of node 2 (free tip), in mm.

Inputs (independent): grouped member areas A_h (members 1–4), A_v (5–6), A_d (7–10), each
U[0.01548384, 0.02322576] m² (30 in² ± 20 %); E lognormal, mean 68.9 GPa, CoV 0.05;
downward loads P4 (node 4) and P2 (node 2), each lognormal, mean 444.8 kN, CoV 0.10.

Settings (paper Table 4, Case II): GPR, Matérn 5/2 ARD, d = 6, acquisition α_II
(variance + impact, times distance to the training set), n_init = 16, N_max = 75,
pool 7000, Sobol checkpoint every 6 samples, held-out test set 1000.

Reference: direct Monte Carlo Sobol indices from the FE model (cheap enough to run at scale).

Note on the paper: Table 3 text mentions one load magnitude at both right-hand nodes, while
Table 4 (d = 6) and Figure 9 (inputs P4, P2) use two independent loads. This project follows
d = 6 with independent loads at nodes 2 and 4. The paper does not state which displacement
or stress was the output, so numbers are not expected to match its Figure 9 exactly.

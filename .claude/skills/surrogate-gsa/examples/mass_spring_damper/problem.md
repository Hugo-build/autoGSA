# Case III — mass–spring–damper dynamic system

Identify which uncertain mass, stiffness, damping and excitation parameters drive the peak
dynamic response of a single-degree-of-freedom oscillator (a minimal floating-vessel model):

m x'' + c x' + k x = F0 sin(ω t), starting from rest, integrated with RK4 over 0–20 s.

Each evaluation solves an ODE and post-processes a time series into a scalar quantity of
interest: Y_max = max |x(t)| (paper Eq. 28), including the start-up transient.

Inputs (independent): m lognormal mean 1.00 kg CoV 0.05; k lognormal mean 100 N/m CoV 0.10;
c U[0.8, 1.6] N s/m; F0 lognormal mean 10 N CoV 0.10; ω U[8, 12] rad/s, which crosses the
nominal natural frequency of 10 rad/s, so the response is strongly peaked (near resonance).

Settings (paper Table 4, Case III): GPR on log y with ŷ = exp(μ_log), Matérn 5/2 ARD, d = 5,
acquisition α_III = σ_log [1 + 0.75 z⁺] emphasising high-amplitude regions, n_init = 14,
N_max = 150, pool 9000, Sobol checkpoint every 5 samples, held-out test set 2000.

Reference: direct Monte Carlo Sobol indices on the ODE model (vectorised RK4).

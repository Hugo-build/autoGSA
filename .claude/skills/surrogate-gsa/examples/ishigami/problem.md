# Case I — Ishigami function

Benchmark the active-learning surrogate GSA workflow on the Ishigami function,
y = sin x1 + a sin² x2 + b x3⁴ sin x1 with independent x_i ~ U(−π, π), a = 7, b = 0.1.

Purpose: a controlled test in which errors from surrogate construction can be separated
from errors in the sensitivity estimator, because the Sobol indices are known in closed form.

Settings (paper Table 4, Case I): GPR (Kriging), Matérn 5/2 ARD kernel on unit-hypercube inputs,
standardised y, acquisition α_I = σ(x) (maximum posterior uncertainty), n_init = 10,
N_max = 150, candidate pool 6000, Sobol checkpoint every 5 samples, held-out test set 2000.

Deliverable: surrogate S1 and ST with bootstrap intervals, learning curves (R², MAE, RMSE),
comparison with the analytical indices, and an interpretation in notes.json.

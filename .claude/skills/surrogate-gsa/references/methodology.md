# Methodology

## 1. Surrogate: Gaussian-process regression (Kriging)

Training data: inputs U = [u⁽¹⁾ … u⁽ⁿ⁾]ᵀ ∈ ℝⁿˣᵈ and outputs y = f + ε, ε ~ N(0, σ_n² I).
Prior: f ~ N(μ, K), K_ij = k(u⁽ⁱ⁾, u⁽ʲ⁾). Hyperparameters θ = {σ_f², ℓ₁…ℓ_d} maximise

    log L(θ) = −½ yᵀ(K + σ_n² I)⁻¹ y − ½ log|K + σ_n² I| − n/2 log 2π      (L-BFGS-B, n_restarts random starts)

Posterior at x*:  E[f*] = μ + k*ᵀ(K + σ_n² I)⁻¹ y,   Var[f*] = k** − k*ᵀ(K + σ_n² I)⁻¹ k*.

Engine choices (`autogsa/surrogate.py`):
- Input scaling (Eq. 30): x̃ = (x − x_L)/(x_U − x_L). Bounds are the uniform limits, or the
  0.1 % / 99.9 % quantiles for lognormal and normal inputs (no clipping).
- Kernel (Eq. 31): σ_f² · Matérn ν = 5/2 with ARD length-scales + a fixed white-noise nugget
  (default 1e-6). Length-scale bounds are set in `surrogate.length_scale_bounds`. Raise the upper
  bound (e.g. 1000) when some inputs may be inactive, so the GP can switch them off.
- Outputs are standardised (`normalize_y`). With `output_transform: "log"` the GP is fit to log y
  and the prediction is ŷ = exp(μ_log). Use this for strictly positive, multiplicative or peaked
  responses (amplitudes, resonance, fatigue damage, concentrations).
- Each refit warm-starts from the previous optimum plus `n_restarts` random restarts (seeded).

## 2. Active learning (pool-based sequential design)

1. Initial design: `n_init` Latin-hypercube points mapped through the inverse CDFs.
2. Candidate pool P: `pool_size` random draws from the input distribution. Chosen points are removed.
3. Repeat until `budget` training points: fit the GP, score P, evaluate the model at arg max α, add it.

| `acquisition` | Formula | Use when |
|---|---|---|
| `max_variance` (Eq. 32) | α = σ(x) | general purpose; strongly nonlinear analytical functions |
| `variance_distance` (Eq. 33) | α = [σ² + 2\|μ − μ̄\|σ] · min‖x̃ − x̃'‖ | smooth structural models; rewards uncertainty, impact and space-filling |
| `log_amplitude` (Eq. 34–35) | α = σ_log [1 + β·max(0, (μ_log − μ̄_log)/s_log)] | positive peaked responses; focuses on high-amplitude (e.g. near-resonance) regions; needs `output_transform: "log"` |

Monitoring (none of these use the training budget):
- Held-out test set of `test_size` direct model evaluations → R², MAE and RMSE after every addition.
- Every `sobol_checkpoint_every` samples, S1/ST of the surrogate are recomputed with
  `checkpoint_base_samples` base samples (fixed design, so the changes reflect the surrogate, not
  resampling). The convergence indicator is the max |Δ| over all S1 and ST between checkpoints.

Budget guidance (from the case studies): n_init ≈ 3d–5d; budget ≈ 25d–50d for strongly
nonlinear or interacting models, ≈ 10d–15d for smooth near-additive ones. Pool size 5000–10000.
Test set 1000–2000 if the model is cheap; otherwise use fewer points, or leave-one-out (future work).

## 3. Sobol indices

Variance decomposition: V(Y) = Σ V_i + Σ V_ij + … ;  S_i = V_i / V(Y);  S_Ti = all terms containing i.

Pick-freeze estimator (`autogsa/sobol.py`), with A, B ∈ ℝᴺˣᵈ from one scrambled Sobol QMC
sequence of dimension 2d, and AB_i = A with column i taken from B:

    V   = population variance of [f(A), f(B)],  μ = their mean
    S1_i = mean((f(B) − μ)(f(AB_i) − f(A))) / V                  (Saltelli 2010)
    ST_i = mean((f(A) − f(AB_i))²) / (2V)                        (Jansen 1999)

Cost: N(d + 2) evaluations. On the surrogate this costs nothing, so use N = 16384.
CIs: paired-row percentile bootstrap (the same rows of A, B and AB_i in each resample; μ and V
recomputed). Interaction share 1 − ΣS1, with a bootstrap CI.

Back-ends (`sobol.estimator`):
- `builtin` (default): the formulas above on one scrambled Sobol QMC sequence, percentile bootstrap.
- `salib`: `SALib.sample.sobol.sample` (unit hypercube, mapped through the inverse CDFs) +
  `SALib.analyze.sobol.analyze(calc_second_order=False)`. Same estimators; intervals are SALib's
  estimate ± bootstrap half-width; no interval for the interaction share.
`run_gsa.py` always runs the other back-end on the surrogate as a cross-check (no model cost).
For second-order indices S_ij, use SALib directly with `calc_second_order=True` on `sur.predict`.

Interpretation:
- ST ≈ 0 ⇒ the input can be fixed (factor fixing). High ST ⇒ it matters (factor prioritisation).
- ST − S1 large ⇒ the input acts mainly through interactions.
- The bootstrap CI covers sampling error only. The surrogate's approximation error is measured
  by the reference comparison and held-out R².

## 4. Validation hierarchy

1. Model checks (`model_checks()` in model.py): the simulator wrapper is right (known values, physics).
2. Surrogate accuracy: held-out R², MAE, RMSE ≥ `min_test_r2`.
3. Sensitivity accuracy: max |index error| ≤ `index_absolute_tolerance`, and the ST ranking agrees
   (pairs with reference |ΔST| ≤ `tie_tolerance` are treated as ties).
4. Stability: small checkpoint changes over the final checkpoints.
5. Unit tests (`render_report.py --tests`).

Status: Validated (all pass, reference present) · Completed (no reference) · Needs review (any
check failed) · Awaiting interpretation (no notes for this run) · Failed (run crashed; no results shown).

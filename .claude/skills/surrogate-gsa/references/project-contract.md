# Project contract

A project is a directory containing:

```
project.json   configuration (required)
model.py       simulator wrapper (required)
problem.md     task statement quoted in the report (recommended)
notes.json     agent-written interpretation for one run_id (required for "Validated")
reference.json cached Monte Carlo reference (auto-generated when reference.type = monte_carlo)
tests/         optional project-specific unittest files (picked up by render_report --tests)
```

## project.json

| Key | Meaning |
|---|---|
| `name` | folder name under `runs/` (snake_case) |
| `title`, `case`, `model_label` | report headings |
| `response` | `{sym, label, unit}` of the scalar quantity of interest |
| `seed` | non-negative integer. All randomness (LHS, pool, test set, QMC, bootstrap) derives from it |
| `model` | `{module: "model.py", function: "evaluate"}` |
| `inputs[]` | `{sym, name, unit, distribution, params}`. Distributions: `uniform {low, high}`, `lognormal {mean, cov}` (arithmetic mean and CoV), `normal {mean, std}`. Inputs are independent |
| `surrogate` | `{type: "gpr", output_transform: "none"\|"log", nugget, n_restarts, length_scale_bounds}` |
| `active_learning` | `{acquisition, acquisition_params, n_init, budget, pool_size, sobol_checkpoint_every, test_size}` |
| `sobol` | `{estimator: "builtin"\|"salib", base_samples, checkpoint_base_samples, bootstrap_resamples, confidence_level}`. Powers of 2 for base samples. The non-selected estimator runs as a cross-check |
| `reference` | `{type: "analytical", indices: [{sym, s1, st}], source}` or `{type: "monte_carlo", base_samples, seed, bootstrap_resamples, file}` or `{type: "none"}` |
| `validation` | `{index_absolute_tolerance, tie_tolerance, min_test_r2}` |

## model.py

```python
def evaluate(X: np.ndarray) -> np.ndarray:   # X (n, d), columns in input order, physical units
    ...                                       # returns (n,) finite floats
def model_checks() -> list[dict]:             # optional: [{"name", "passed": bool, "detail"}]
```

For an external tool (FE package, CFD, an API), loop over the rows of X inside `evaluate`. Write
the inputs, call the tool (subprocess or HTTP), parse the quantity of interest, and raise on
failure. Do not return NaN.

## notes.json

`{run_id, overview, assumptions[], implementation[], analysis[], warnings[], next_actions[]}`.
`run_id` must equal the run being rendered; otherwise the interpretation is withheld.

## results.json (written by run_gsa.py, schema `surrogate-gsa/1`)

- `status`: `completed` or `failed` (failed runs contain only `error` and `traceback`)
- `method`, `seed`, `seeds`
- `surrogate`: settings, `final_metrics {r2, mae, rmse}`, `hyperparameters`, `optimizer_warnings`,
  `history[] {n_train, r2, mae, rmse}`, `acquisitions[]`, `training_data {X, y}`
- `sobol[] {sym, s1, s1lo, s1hi, st, stlo, sthi}`, `sobol_settings` (incl. `estimator`),
  `estimator_crosscheck {estimator, rows[], max_absolute_difference}`, `interaction_share {estimate, lo, hi}`
- `sobol_checkpoints[] {n_train, r2, s1[], st[], max_index_change}`, `convergence[]` (summary)
- `reference` (rows, source, evaluation count) or null
- `model_evaluations {active_learning_training, held_out_test, reference_this_run, reference_total}`
- `validation {model_checks[], model_checks_passed, max_absolute_error, tolerance_passed,
  st_rank_agreement, s1_rank_conflicts, per_input[], reference_checks_passed, surrogate_accuracy_passed}`

## Outputs

`runs/<name>/<run id>/{results.json, report.json, report.html}` (immutable per run), plus copies in
`runs/<name>/latest/`.

---
name: surrogate-gsa
description: Run active-learning surrogate-based global sensitivity analysis (Gaussian-process / Kriging surrogate + Sobol indices) for any simulator, and produce a validated checkpoint report (results.json, report.json, report.html). Use when the user wants to rank which uncertain inputs drive a model output, set up a new GSA project, run Sobol / variance-based sensitivity, build a GPR surrogate with sequential (active-learning) sampling, or update a GSA report. Ships three worked case studies (Ishigami function, ten-bar truss FE model, mass–spring–damper ODE) to copy from.
---

# Active-learning surrogate GSA

Human-AI-in-the-loop workflow (Ma, Li & Xing 2026, *J. Phys.: Conf. Ser.* 3355 012007).
The human sets the task and approves settings. You wrap the simulator, run the
surrogate GSA, check the numbers, write the interpretation and render the report.

```
simulator (model.py) ──► LHS initial design ──► GPR fit ──► acquisition over candidate pool ──► add sample ─┐
        ▲                                         ▲                                                          │
        └──────────── one model evaluation per acquisition ◄─────────────────────────────────────────────────┘
held-out test set ──► R², MAE, RMSE per step        Sobol S1/ST of surrogate every k samples ──► stability
final: Sobol on surrogate (16k QMC base samples, bootstrap CI) ──► compare to reference ──► notes ──► report
```

## Files

| Path (relative to this skill) | Purpose |
|---|---|
| `scripts/run_gsa.py` | Runs one study, writes `runs/<project>/<run id>/results.json` |
| `scripts/render_report.py` | Builds `report.json` + `report.html` from results + notes (`--tests` runs unit tests) |
| `scripts/autogsa/` | Engine: `distributions.py`, `surrogate.py` (GPR + acquisitions), `sobol.py`, `project.py` |
| `examples/{ishigami,ten_bar_truss,mass_spring_damper}/` | Three complete worked projects, paper Cases I–III |
| `examples/raft_volturnus/` | RAFT tower-base bending and fatigue handoff, with reports, samples and fitted models |
| [OpenFAST active Kriging example](examples/openfast_volturnus_ak/README.md) | VolturnUS-S peak bending, batch refinement, saved GPR and solver-free validation. Start here for the completed long-record study. |
| [OpenFAST project](../../../projects/openfast_volturnus/problem.md) | Time-domain VolturnUS-S bending with mcFAST, TurbSim and JONSWAP. Start with the dry run and short smoke test. Ask before the sensitivity batch. |
| `templates/project/` | Copy this to start a new project |
| `references/methodology.md` | Equations, estimators, and when to pick each setting |
| `references/case-studies.md` | What each example teaches, its settings and verified results |
| `references/project-contract.md` | `project.json`, `model.py`, `notes.json` and `results.json` fields |
| `tests/test_engine.py` | Unit tests for the engine and the example models |

For an existing case, start with the [saved-run index](references/case-studies.md#saved-runs).
Open the matching `results.json` and report, check the validation status and assumptions, and reuse
available samples or models before rerunning the simulator. The case-local copies preserve the run
used in the worked example. Write new computations under `runs/`.

Environment: managed by **uv** from `pyproject.toml` / `uv.lock` at the repo root
(Python ≥ 3.10, `numpy`, `scipy`, `scikit-learn`, `SALib`). Run `uv sync` once, then prefix every
command with `uv run`. Add a dependency with `uv add <pkg>`, never with pip.

## Workflow for a new project

1. **Understand the problem.** Ask the human for the simulator (a function, script, executable or
   API), the scalar quantity of interest, each uncertain input with its distribution and units,
   and how many model evaluations they can afford. Do not invent distributions. If one is
   missing, ask, or propose one and label it an assumption.
2. **Find the closest example** in `references/case-studies.md`:
   - smooth, cheap, analytical → Ishigami pattern (`max_variance`)
   - structural or FE, smooth and near-additive, mixed distributions → truss pattern (`variance_distance`)
   - dynamic or time-series, positive and peaked (resonance, extremes) → mass–spring–damper pattern
     (`log_amplitude` with `output_transform: "log"`)
3. **Create the project.** Put it in `projects/<name>/` at the repo root (or wherever the human
   asks). Copy `templates/project/` there and fill in:
   - `model.py`: `evaluate(X) -> y`, vectorised, columns in input order and in physical units.
     Add `model_checks()` with known-value or physics checks (equilibrium, closed form,
     scaling laws). These checks validate the model, not the surrogate.
   - `project.json`: inputs, surrogate, active-learning budget, Sobol settings (including
     `estimator`: `"builtin"` or `"salib"`; the other one is always run as a cross-check), reference and
     acceptance tolerances. Start from the matching example's numbers. Contract:
     `references/project-contract.md`.
   - `problem.md`: the task statement, assumptions and settings rationale, which the report quotes.
4. **Choose a reference** (`reference.type`):
   - `analytical`: closed-form indices are known.
   - `monte_carlo`: the model is cheap enough for N·(d+2) direct runs. The result is cached in
     `<project>/reference.json`. Tell the human how many runs that is before an expensive model.
   - `none`: the model is expensive. The report then relies on held-out accuracy, checkpoint
     stability and model checks, and the status becomes "Completed (no reference)".
5. **Run** (from the repo root):
   ```bash
   uv run .claude/skills/surrogate-gsa/scripts/run_gsa.py --project projects/<name>
   ```
6. **Check before interpreting.** Open `results.json` and check:
   - `validation.model_checks_passed`
   - `surrogate.final_metrics.r2` against `min_test_r2`, and the shape of the learning curve
     in `surrogate.history`
   - the last few `sobol_checkpoints[].max_index_change` values (stable when consistently ≲ 0.01–0.02)
   - `estimator_crosscheck.max_absolute_difference` (builtin vs SALib on the surrogate; should be ≲ 0.01)
   - against the reference, if any: `max_absolute_error`, `st_rank_agreement`, `s1_rank_conflicts`
   - `surrogate.hyperparameters.length_scales_scaled_units`: a very large length-scale marks an
     input the surrogate considers inactive
   If accuracy or stability is poor, change one thing at a time (a larger budget, a different
   acquisition, a log transform for positive peaked outputs) and rerun. Each run is a new,
   immutable run directory, so never edit results by hand.
7. **Write `projects/<name>/notes.json`** for that exact `run_id`. Use only numbers from
   `results.json`, and cover: the ranking by ST with intervals, S1 vs ST and the interaction share
   1 − ΣS1, the learning curve, checkpoint stability, the reference comparison, and the
   limitations. Follow the example notes for tone and depth.
8. **Render and report:**
   ```bash
   uv run .claude/skills/surrogate-gsa/scripts/render_report.py --run runs/<name>/<run id> --tests
   ```
   Give the human the path to `report.html` and a short summary: the ranking, the accuracy,
   any warnings, and the status.

## Rules

- **Never fabricate.** Every number in notes and reports must come from `results.json`.
  Failed runs show no scientific results. Notes whose `run_id` does not match the run are
  withheld by the renderer.
- **Bootstrap CIs cover only Monte Carlo error on the surrogate, not surrogate error.** Say so
  whenever you compare with a reference.
- **Do not clip** indices to [0, 1]. Small negative values are estimation noise; call them that.
- **Aggregate interaction share = 1 − ΣS1.** Never call Σ(ST − S1) the interaction share,
  because it double-counts interactions.
- **Do not claim convergence from a budget alone.** Base the claim on checkpoint stability and
  held-out accuracy.
- A ranking holds only for the stated input distributions and the chosen quantity of interest.
  State both.
- When an input is tied with another (|ΔST| ≤ `tie_tolerance`), do not claim an order between them.
- Ask the human before a model run that is expensive (licensed solver, cluster job, many minutes)
  or before changing the input distributions.

## Reproducing the three case studies

```bash
for c in ishigami ten_bar_truss mass_spring_damper; do
  uv run .claude/skills/surrogate-gsa/scripts/run_gsa.py --project .claude/skills/surrogate-gsa/examples/$c
done
```
The runs are seeded: Ishigami and the mass–spring–damper reproduce bit-for-bit; the truss agrees
to ~1e-7 (floating-point noise in the GP optimiser on a near-exact fit).
Total time is about 1 minute on a laptop.

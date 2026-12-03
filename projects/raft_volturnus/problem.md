# RAFT tower-base sensitivity case

This reference case uses the IEA 15 MW turbine and VolturnUS-S floating platform with a flexible tower and strip-theory hydrodynamics. The checked-in RAFT reference deck is preserved verbatim. Its version, digest and input bindings are in `variables.json`.

The adapter stages row zero as an operating case with aligned wind and waves, IEC IIB normal turbulence, a JONSWAP wave spectrum, zero yaw misalignment and zero current. It replaces mean hub-height wind speed, significant wave height and peak period in that order. The source row has zero wind speed. Use positive wind speeds in the operating envelope when calling the adapter.

The default bending QoI is the magnitude of the more extreme fore-aft moment in RAFT's signed mean ± 3σ envelope. The adapter also returns both signed endpoints. This envelope has no specified duration or exceedance probability.

The fatigue QoI is a short-term, stationary Gaussian Dirlik damage-equivalent moment range at one reference cycle per second. Set the Wöhler exponent for the detail being studied. The DEL characterizes the load spectrum in one sea state. Lifetime fatigue requires a stress conversion at the selected detail, an S–N curve and occurrence weights across operating and parked sea states.

## Run a smoke check

From the autoGSA root, install OpenRAFT and FLife into a separate virtual environment. The smoke check used the pinned RAFT source revision in the registry and FLife 3.0.1. The example exponent of 4 is solely for checking execution.

```bash
uv venv --python 3.12 /workspace/scratch/raft-case-venv
uv pip install --python /workspace/scratch/raft-case-venv/bin/python \
  'OpenRAFT @ git+https://github.com/NLRWindSystems/RAFT.git@a1e6a0a95326edaca713e031d9d06a5fd057d8fa' \
  'FLife==3.0.1'
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  /workspace/scratch/raft-case-venv/bin/python projects/raft_volturnus/model.py \
  --fatigue-exponent 4 --sample 10 6 12 --sample 12 6 12 \
  --sample 10 7 12 --sample 10 6 13
```

## Configure the sensitivity analysis

The `bending/` and `fatigue/` projects define the exploratory Sobol study. The user supplied the ranges, and the project files assume independent uniform sampling. The fatigue project uses the illustrative exponent of 4. The registry leaves the site-specific joint law and structural fatigue parameter open.

To reproduce the study, point `raft_python` at the separate RAFT virtual environment used above. Run from the autoGSA root.

```bash
raft_python=/workspace/scratch/raft-case-venv/bin/python
export PYTHONPATH="$("$raft_python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
skill_dir=.claude/skills/surrogate-gsa
uv run --locked python "$skill_dir/scripts/run_gsa.py" --project projects/raft_volturnus/bending
uv run --locked python "$skill_dir/scripts/run_gsa.py" --project projects/raft_volturnus/fatigue
```

Write notes for each new run ID and use the skill's report renderer with `--run` set to that run directory.

## Refine both surrogates

The refinement script reuses the original training data and evaluates both outputs together at 32 additional full-domain Latin-hypercube points and 16 points around rated wind speed (9.5–12.5 m/s). It reconstructs and reevaluates the original holdout separately. The target distribution remains the independent uniform distribution from the exploratory study.

```bash
uv run --locked python projects/raft_volturnus/refine.py runs/raft_volturnus_refinement/<new-run-id>
```

The run stores the RAFT samples, holdout comparisons, fitted models and a consolidated `report.html`. Once all RAFT evaluations are saved, append `--fit-only` to reuse them. To regenerate only the HTML from saved results, run `render_refinement.py` with the refinement run directory as its argument. To load a model produced by this script, run Python with `.claude/skills/surrogate-gsa/scripts` on `PYTHONPATH`, load the trusted local `.joblib` file with `joblib.load`, and pass a two-dimensional array ordered as wind speed, wave height and peak period to `predict`.

## Refine the bending envelope by component

`improve_bending.py` uses the signed RAFT extrema saved by the shared refinement. It interpolates the signed mean by wind speed, fits the log dynamic standard deviation with a radial basis surrogate, and combines the predictions as `abs(mean) + 3*std`. It benchmarks the previous direct Kriging model and the component fits on fresh RAFT conditions, then saves the extended model and its report. Append `--fit-only` when the output directory already contains the new simulator evaluations.

```bash
uv run --locked python projects/raft_volturnus/improve_bending.py runs/raft_volturnus_refinement/bending-components
```

To load the resulting `bending_components.joblib`, include `projects/raft_volturnus` on `PYTHONPATH` and pass input columns in the order wind speed, wave height, peak period. Use the trained model within the original input bounds.

To publish the saved benchmark through the surrogate GSA skill, run `report_bending.py` with the benchmark directory and a new run directory under `runs/raft_volturnus_bending/`. It prepares the run's results and interpretation. Pass that run directory to `render_report.py --run` with `--tests` to refresh the bending report.

## Site-specific interpretation

Use a joint metocean sample or distribution for the target operating regime. Establish which wind speeds and sea states are in scope and whether the intended bending channel is fore-aft or a resultant. Joint wind and wave inputs typically need a dependence-aware method, such as Shapley effects. The existing autoGSA Sobol workflow can be used with an explicitly independent input design. Fit and validate a separate surrogate for each scalar QoI.

Before drawing engineering conclusions, verify frequency-grid convergence of both outputs and compare representative cases against time-domain OpenFAST results, including rainflow-counted tower-base moment ranges for the DEL.

# The three case studies (paper Cases I–III)

All three runs use the same engine and differ only in `project.json` and `model.py`.
These are the verified results of the committed configurations (deterministic seeds).
Treat them as worked examples of a correct, honest workflow.

| | Case I Ishigami | Case II Ten-bar truss | Case III Mass–spring–damper |
|---|---|---|---|
| Role | analytical, strongly nonlinear, pure x1–x3 interaction | structural FE solve, smooth, near-additive | dynamic ODE, resonance peak, strong interactions |
| d | 3 | 6 | 5 |
| Output | y | tip displacement δ₂ [mm] | Y_max = max\|x(t)\| [m] |
| Surrogate | GPR, y direct | GPR, y direct | GPR on log y |
| Acquisition | `max_variance` | `variance_distance` | `log_amplitude` (β = 0.75) |
| n_init / budget | 10 / 150 | 16 / 75 | 14 / 150 |
| Pool / test / checkpoint | 6000 / 2000 / 5 | 7000 / 1000 / 6 | 9000 / 2000 / 5 |
| Reference | closed form | direct MC, N = 65536 (524288 FE solves) | direct MC, N = 16384 (114688 ODE solves) |
| Final test R² | 0.932 | 0.99998 | 0.976 |
| Max \|index error\| (tol.) | 0.071 (0.10) | 0.0011 (0.05) | 0.036 (0.10) |
| ST ranking | x1 > x2 > x3 ✓ | P2 > A_h > E > A_d > P4 > A_v ✓ | ω > k > c > m > F0 ✓ |
| 1 − ΣS1 | 0.258 (exact 0.244) | 0.005 | 0.489 |
| Builtin vs SALib (surrogate) | 0.0010 | 0.0002 | 0.0078 |
| Run time | ~15 s | ~6 s | ~41 s (incl. reference) |

## Saved runs

These case-local copies preserve results, reports, and available model artifacts for the next agent. Use `results.json` for the run ID and numerical evidence, and `report.json` for the configuration and interpretation when that report file is available.

| Case | Start here | Original run location |
|---|---|---|
| Ishigami | [Report](../examples/ishigami/reference-run/report.html) · [Results](../examples/ishigami/reference-run/results.json) | `runs/ishigami/latest/` |
| Ten-bar truss | [Report](../examples/ten_bar_truss/reference-run/report.html) · [Results](../examples/ten_bar_truss/reference-run/results.json) | `runs/ten_bar_truss/latest/` |
| Mass–spring–damper | [Report](../examples/mass_spring_damper/reference-run/report.html) · [Results](../examples/mass_spring_damper/reference-run/results.json) | `runs/mass_spring_damper/latest/` |
| IEA 15 MW / VolturnUS-S | [RAFT case handoff](../examples/raft_volturnus/README.md) | `runs/raft_volturnus_*/` |
| OpenFAST / VolturnUS-S | [Worked example](../examples/openfast_volturnus_ak/README.md) · [Report](../examples/openfast_volturnus_ak/reference-run/report.html) · [Results](../examples/openfast_volturnus_ak/reference-run/results.json) | `runs/openfast_volturnus_ak/` |

The first three examples have analytical or direct-simulator Sobol references. The VolturnUS-S archive instead contains prior surrogate estimates and their held-out prediction checks. Its estimates apply to the documented operating conditions and input laws.

## What each case teaches

**Ishigami (examples/ishigami).** Closed-form reference, so surrogate error can be separated
from estimator error. The learning curve is non-monotone: R² stays below 0.45 until about 95
samples, then jumps once the ARD length-scales settle. Don't stop early because R² looks flat.
The surrogate gets the ranking and the x3 interaction right but shifts first-order variance from
x2 to x1. This is surrogate bias that the bootstrap CI does not cover. It matches the paper
(R² 0.930; S1 0.35/0.37/0.02).

**Ten-bar truss (examples/ten_bar_truss).** A physics model with mixed lognormal and uniform
inputs. Near-additive and smooth, so 16 LHS points already give R² 0.996, and checkpoint changes
drop below 0.001 by about 50 samples. The budget could be cut. An inactive input (A_v) shows up
three ways: ST ≈ 0, a huge ARD length-scale (572 vs ~20), and GP optimiser warnings at the bound.
The model checks show how to validate an FE wrapper: equilibrium residual, work = strain energy,
linearity in load, and 1/E scaling.
The paper does not specify the output or the load layout fully (its Table 3 and Figure 9 differ),
so this implementation states its own choice and does not match the paper's Figure 9 numerically.

**Mass–spring–damper (examples/mass_spring_damper).** Each evaluation integrates an ODE and
reduces a time series to a scalar. The positive, peaked response calls for a log-space GP
and an acquisition that emphasises high amplitude. The interaction share is large (0.49): k and m
have S1 ≈ 0 but ST 0.40 and 0.11, because they act through the detuning ω − √(k/m). The RK4
integrator is checked against the closed-form forced response. The quantity of interest depends on
modelling choices (20 s window, start from rest, transient included); state these in the report.

## OpenFAST time-domain companion

Start with the [completed active Kriging example](../examples/openfast_volturnus_ak/README.md). The final fit reached R² 0.9532 on the same 20 holdouts after 42 training cases. Its saved report supports prediction and verification without a simulator. Use the archived checkpoints to separate the effect of changing wind-speed scaling and smoothing from the effect of adding simulations. Sobol convergence remains unconfirmed.

Use the [mcFAST CLI project](../../../../projects/openfast_volturnus/problem.md) for the IEA 15 MW UMaineSemi deck. It combines the RAFT environmental inputs with the mass–spring–damper approach to positive peaks. The adapter generates fixed-seed TurbSim wind and JONSWAP waves. Check grid coverage for the moving rotor and tower. Check the solver warnings and startup window before interpreting the absolute TwrBsMyt maximum. The example includes a smoke test and a proposed study. For long records, see the [active Kriging project](../../../../projects/openfast_volturnus/ak_gsa/problem.md). Check runs/openfast_volturnus_ak before launching any new cases.

## Mapping a new problem to a case

| Your model looks like… | Start from | Adjust |
|---|---|---|
| cheap closed-form or test function | Ishigami | budget ~40d |
| static FE / structural / steady-state solver, outputs smooth in inputs | truss | budget ~12d; `length_scale_bounds` up to 1000 |
| time-domain simulation, extremes, amplitudes, positive and heavy-tailed outputs | mass–spring–damper | log transform; budget ~30d |
| expensive (minutes per run) | [OpenFAST batch refinement](../examples/openfast_volturnus_ak/README.md) | `reference.type: "none"`, smaller test set, ask the human about the budget |

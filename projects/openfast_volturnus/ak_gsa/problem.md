# Active Kriging sensitivity of time-domain tower-base bending

For the IEA 15 MW turbine on VolturnUS-S, estimate how uncertainty in target hub-height speed U, significant wave height Hs and peak period Tp contributes to the variance of peak absolute fore-aft tower-base bending. Compute the maximum absolute TwrBsMyt over 200–4,000 s in N·m. Each run includes startup and uses a 0.025 s OpenFAST step.

Use the RAFT exploratory independent uniform laws for U (4–25 m/s), Hs (4–10 m) and Tp (7–16 s). They do not describe site occurrence. Check combinations for physical plausibility, especially high steep waves. The time-domain peak and RAFT statistical envelope have different definitions.

Use the [mcFAST setup](../problem.md) and the corrected sweep settings. TurbSim generates IEC Kaimal NTM category B with IEC/identity/identity spatial coherence on 25 × 25 points across 320 × 296 m at 0.05 s. Use fixed wind seed 101 and fixed JONSWAP seed -561580799 with RANLUX, γ = 3.3 and a 4,000 s wave record. Results are conditional on those seeds, grid and time window. Check sensitivity to these choices. Earlier fixed-wave sweep cases were excluded from training and validation.

The skill fits log peak moment using a Matérn Kriging model. It starts with 12 Latin hypercube points and selects 14 more in sequence using predictive uncertainty weighted toward large log amplitudes. The 20 independent holdouts measure prediction accuracy throughout and never enter the fit. Assess held-out errors, Sobol checkpoint changes, estimator agreement and solver warnings before interpreting rankings. No direct Sobol reference is available. Bootstrap intervals cover only Monte Carlo error on the fitted surrogate.

Inspect cases/*/*/warnings.json and openfast/console.log. Earlier operating points raised Mach number, large deflection, induction, controller and mooring output warnings. Normal termination alone cannot establish physical accuracy.

## Operation

From the autoGSA root, run `uv run --locked python projects/openfast_volturnus/ak_gsa/launch.py` to check paths and designs. Add `--run` only to start a new approved campaign. The runner uses up to ten workers in each initial and holdout batch. Adaptive steps run serially. Each campaign writes to runs/openfast_volturnus_ak under a unique run ID. Monitor the initial, holdout and adaptive subdirectories of cases. The initial render with tests is provisional. After checking the numerical evidence, write run-specific notes and rerender following the skill.

## Continuing the archived campaign

The continuation uses the original cases from `20261216T065227Z-a8c1c70f` and requires the local case archive. The original sampling laws, physical outputs and holdout membership stay fixed. Log wind scaling gives the surrogate more resolution near cut-in. A larger fixed nugget smooths the fit to the peak response. These choices were compared by repeated shuffled cross-validation on the training design. The holdout has been evaluated repeatedly and is not a fresh independent confirmation.

Run from the repository root with `uv run python projects/openfast_volturnus/ak_gsa/assess.py --refit` to replay the original design with the updated fit. To reassess a completed extension without simulating, replace `--refit` with the archived batch run directory. These commands create a new run and publish its report to latest. Use assess.py for this custom fit because the generic runner uses linear wind scaling.

`uv run python projects/openfast_volturnus/ak_gsa/extend.py` previews the next batch from latest without solving. Use `--parent RUN_ID` to specify a completed checkpoint, `--size` for the batch size and `--batches` for the number of rounds. Only the first round can be previewed because subsequent rounds use the preceding results. The design greedily reduces integrated posterior variance over a fresh pool drawn from the original input laws. It approximates physical-scale variance using the derivative of the exponential at the posterior mean and conditions covariance on each pending observation. The batch is selected before any of its responses are available. Intermediate learning-curve points replay these selections in order. Adding `--run` launches the requested expensive simulations from the selected checkpoint and requires approval. Do not launch it again to check progress. Inspect cases/batch under the active run.

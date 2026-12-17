# VolturnUS-S short-term tower-base fatigue

Estimate the fore-aft damage-equivalent moment range (DEL) from the signed TwrBsMyt history of the [OpenFAST peak study](../openfast_volturnus/ak_gsa/problem.md). Retain its fixed wind and wave seeds, grid, operating assumptions and independent uniform input laws. The design was acquired for peak bending. The fatigue study reuses its simulations and split.

Use the [RAFT case](../raft_volturnus/problem.md) assumptions of illustrative Wöhler exponent m = 4 and reference frequency f = 1 Hz. Count unbinned rainflow ranges on the signed moment from 200 to 4,000 s. Include residual half cycles. Compute DEL = (Σ nᵢ ΔMᵢᵐ / (f T))^(1/m) in N·m, where T is the elapsed analysis window. No mean stress correction is applied. See the [rainflow reference and test sequence](https://www.mathworks.com/help/signal/ref/rainflow.html). A lifetime assessment would require stress conversion for the selected detail, a suitable S–N curve and exposure weights including parked conditions.

## Reproduce

From the repository root run `uv run python projects/openfast_volturnus_fatigue/study.py`. This reads samples.json and uses the skill engine for Sobol estimation and reporting. It selects input and response transformations and smoothing by repeated training-only cross-validation. The saved run configuration records the winning settings. Learning-curve points retrospectively refit that specification on prefixes of the archived design. No additional simulations are launched.

To independently regenerate the input data, with the original raw archives and sibling mcFAST installation, run `uv run --project ../mcFAST --no-sync python projects/openfast_volturnus_fatigue/extract.py > /tmp/fatigue-samples.json` and compare with samples.json. Each case is checked for normal termination, units, time coverage, wind variation and agreement with the archived absolute peak.

For prediction import `load_gpr` from `projects.openfast_volturnus_fatigue.load_gpr` and call `load_gpr().predict(X)` on rows ordered as U (m/s), Hs (m), Tp (s). Pass a saved report.json path to load_gpr to pin a checkpoint.

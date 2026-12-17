# OpenFAST active Kriging for VolturnUS-S tower-base bending

[Final report](reference-run/report.html) · [Results](reference-run/results.json) · [Fitted model data](reference-run/report.json) · [Final settings](reference-run/project.json) · [Interpretation](reference-run/notes.json)

The final Kriging model achieved **R² 0.9532** on the original 20 holdouts. Wind speed had the largest total effect on peak bending, followed by peak wave period and significant wave height. These estimates apply to the fixed wind and wave seeds and the exploratory input laws below.

## What the simulator measures

The [long-record project](../../../../../projects/openfast_volturnus/ak_gsa/problem.md) uses mcFAST to run the IEA 15 MW turbine on the VolturnUS-S platform. The response is the maximum absolute fore-aft tower-base moment (TwrBsMyt) over 200–4,000 s in N·m. The simulation includes startup. The analysis excludes the initial transient window. The [simulator adapter](../../../../../projects/openfast_volturnus/model.py) combines TurbSim IEC Kaimal NTM category B wind with JONSWAP waves. Keep the short smoke test, fixed-wave sweep and RAFT estimates separate from this training set.

The inputs are independent uniforms. The ranges describe an exploratory design and carry no site occurrence weights.

| Input in model order | Range | First order S1 | Total effect ST | 95% interval for ST |
|---|---|---:|---:|---:|
| U, target hub-height wind speed | 4–25 m/s | 0.471 | 0.477 | 0.464–0.492 |
| Hs, significant wave height | 4–10 m | 0.174 | 0.205 | 0.197–0.213 |
| Tp, peak wave period | 7–16 s | 0.322 | 0.351 | 0.340–0.363 |

The interaction share (1 − ΣS1) is 0.033. The built-in and SALib estimates differ by at most 0.0011. Both use the same fitted response surface. There is no direct OpenFAST Sobol reference. Bootstrap intervals cover Monte Carlo error on the surrogate only and exclude surrogate error and seed variability.

## How the model improved

| Saved checkpoint | Training cases | Holdout R² | RMSE (MN·m) |
|---|---:|---:|---:|
| [Original log-peak Kriging](history/20261216T065227Z-a8c1c70f/results.json) | 26 | 0.8616 | 39.11 |
| [Same data, log wind speed and increased smoothing](history/20261217T030059Z-603ccd00/results.json) | 26 | 0.9030 | 32.75 |
| [First batch extension](history/20261217T025859Z-21309c76/results.json) | 34 | 0.9437 | 24.96 |
| [Final batch extension](reference-run/results.json) | 42 | 0.9532 | 22.75 |

The original design began with 12 Latin hypercube cases and used log-amplitude acquisition up to 26. The refit retained a Matérn 5/2 kernel with separate length scales and used a fixed nugget of 0.03. Each subsequent batch selected eight points by greedy integrated variance reduction. The GP was updated between batches. Intermediate scores in the final report replay prefixes of the saved design with the updated settings. Use the original checkpoint above for the historical baseline.

Final MAE was 17.07 MN·m. The same holdouts were reused across checkpoints, so a fresh validation sample would help assess generalization. The recent maximum Sobol changes were 0.0156, 0.0217 and 0.0082. Sustained convergence remains unconfirmed. Review Mach number, induction, deflection, small-angle, controller and output-specifier warnings before design use.

## Reuse without OpenFAST

From the repository root, run the verification and prediction commands below. The prediction example uses a saved training row as an input demonstration.

```bash
example=.claude/skills/surrogate-gsa/examples/openfast_volturnus_ak
uv run python "$example/verify.py"
PYTHONPATH="$example" uv run python - <<'PY'
import json
from load_gpr import DEFAULT_REPORT, load_gpr

model = load_gpr()
rows = json.loads(DEFAULT_REPORT.read_text())["results"]["surrogate"]["training_data"]["X"]
print(model.predict(rows[:1]))  # N·m, input columns U, Hs, Tp
PY
```

The [loader](load_gpr.py) defaults to the frozen report in this example. It reconstructs the posterior from the training rows and saved kernel parameters with optimization disabled. It handles log wind speed, unit scaling, normalized log response and back-transformation. For standalone predictions keep the loader and reference-run/report.json together in this layout. The [verification script](verify.py) also uses the skill engine, [held-out peaks](reference-run/holdout.json), configuration and results to check split membership, prediction errors and Sobol point estimates. Keep holdouts out of training.

## Continue from the project

The snapshot preserves run `20261217T043533Z-17d080c9`. Its generated files retain the original paths. The [initial project configuration](../../../../../projects/openfast_volturnus/ak_gsa/project.json) describes the original campaign. The final configuration records custom preprocessing and batch acquisition handled by [extend.py](../../../../../projects/openfast_volturnus/ak_gsa/extend.py) and [assess.py](../../../../../projects/openfast_volturnus/ak_gsa/assess.py). Use those scripts for continuation. The generic runner cannot replay this custom acquisition.

For new simulations, check the [mcFAST setup](../../../../../projects/openfast_volturnus/problem.md), the full local case archive and the intended parent run first. The example omits raw solver outputs, wind fields and logs. Preview the design without `--run`, obtain approval for expensive cases, and write new outputs under `runs/openfast_volturnus_ak/`. Keep this snapshot unchanged.

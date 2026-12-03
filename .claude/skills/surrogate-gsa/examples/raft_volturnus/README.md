# IEA 15 MW / VolturnUS-S case handoff

Read the [case setup and reproduction commands](../../../../../projects/raft_volturnus/problem.md) and [variable registry](../../../../../projects/raft_volturnus/variables.json) before reusing the results. The RAFT case uses a flexible tower and reports the absolute fore-aft bending envelope and short-term Dirlik fatigue DEL. Both studies assume independent uniform wind speed, significant wave height, and peak period. The fatigue study uses an illustrative Wöhler exponent of 4.

## Which result to use

| Quantity | Preferred evidence | Validation |
|---|---|---|
| Peak bending moment | [Skill report](reference-runs/raft_volturnus_bending/20261203-bending-components/report.html), [results](reference-runs/raft_volturnus_bending/20261203-bending-components/results.json), [fitted model](reference-runs/raft_volturnus_refinement/20261203-bending-components/bending_components.joblib) | Component model compared against the prior direct model on the same fresh RAFT cases. The holdout accuracy target was met. Sobol checkpoint stability remains unconfirmed. |
| Short-term fatigue DEL | [Refinement report](reference-runs/raft_volturnus_refinement/20261203-add-samples/report.html), [results](reference-runs/raft_volturnus_refinement/20261203-add-samples/results.json), [fitted model](reference-runs/raft_volturnus_refinement/20261203-add-samples/fatigue.joblib) | Refined 74-case Kriging model met the holdout accuracy target. |
| Prior bending and fatigue baselines | [Bending](reference-runs/raft_volturnus_bending/exploratory-20261203/report.html) · [Fatigue](reference-runs/raft_volturnus_fatigue/exploratory-20261203/report.html) | Both initial 26-case surrogates missed the holdout accuracy target. Use these for comparison and the original training data. |

No direct RAFT Sobol reference is available. Use the saved sensitivity estimates within the input laws and model assumptions in the reports.

## Continue the study

- Reuse [the shared refinement samples](reference-runs/raft_volturnus_refinement/20261203-add-samples/samples.json) and [the new bending training and holdout samples](reference-runs/raft_volturnus_refinement/20261203-bending-components/samples.json). Keep the holdout groups out of training.
- Use the repository's locked Python environment to load the trusted local model artifacts with `joblib.load`. Add `projects/raft_volturnus` to `PYTHONPATH` for the bending component model and `.claude/skills/surrogate-gsa/scripts` for the Kriging models. Pass a two-dimensional array with columns ordered as wind speed (m/s), wave height (m), and peak period (s). Loads are in N·m.
- The paths under `reference-runs/` mirror the original paths under `runs/`. Copied JSON retains the original run provenance. Follow the links above when a generated path in the original metadata is absent from the current checkout. Write new outputs under `runs/`.

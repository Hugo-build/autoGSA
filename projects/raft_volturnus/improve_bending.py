"""Improve the bending surrogate and benchmark it on fresh RAFT cases."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from scipy.stats import qmc

from bending_components import BendingComponents
from refine import CASE, REFERENCE_RUNS, ROOT, Project, collect, finite_json, metrics, sample, sobol
from render_refinement import table


BASELINE_RUN = Path("raft_volturnus_refinement/20261203-add-samples")
BASELINE = ROOT / "runs" / BASELINE_RUN
if not (BASELINE / "results.json").is_file():
    BASELINE = REFERENCE_RUNS / BASELINE_RUN
PROJECT = CASE / "bending"


def design():
    project = Project(PROJECT)
    fresh_holdout = sample(project.inputs, 40, 871122, "lhs")
    unit = qmc.LatinHypercube(d=3, seed=791462).random(12)
    new_training = qmc.scale(unit, [4, 4, 7], [25, 10, 10])
    new_training[:6, 0] = [8.2, 8.8, 9.2, 10.2, 10.6, 11.2]
    return {"fresh_holdout": fresh_holdout, "short_wave_training": new_training}


def components(rows):
    X = np.asarray([row["X"] for row in rows])
    hi = np.asarray([row["outputs"]["fore_aft_max_signed_Nm"] for row in rows])
    lo = np.asarray([row["outputs"]["fore_aft_min_signed_Nm"] for row in rows])
    expected = [row["outputs"]["fore_aft_peak_absolute_3sigma_Nm"] for row in rows]
    np.testing.assert_allclose(np.maximum(np.abs(hi), np.abs(lo)), expected)
    return X, (hi + lo) / 2, (hi - lo) / 6


def benchmark(output):
    project = Project(PROJECT)
    old = json.loads((BASELINE / "samples.json").read_text())
    data = json.loads((output / "samples.json").read_text())
    for group, points in design().items():
        if not np.array_equal(points, [row["X"] for row in data[group]]) or any(
            row["outputs"] is None for row in data[group]
        ):
            raise ValueError(f"Missing or invalid RAFT cases in {group}")

    old_training = old["full_domain"] + old["rated_transition"]
    all_training = old_training + data["short_wave_training"]
    X_test, mean_test, std_test = components(data["fresh_holdout"])
    targets = np.abs(mean_test) + 3 * std_test
    baseline = joblib.load(BASELINE / "bending.joblib")
    prior = json.loads((BASELINE / "results.json").read_text())["studies"]["bending"]
    holdout = set(map(tuple, X_test))
    if holdout & set(map(tuple, prior["training_data"]["X"])):
        raise ValueError("Fresh holdout overlaps prior training data")
    if holdout & {tuple(row["X"]) for row in old["holdout"]}:
        raise ValueError("Fresh holdout overlaps the development holdout")

    bounds = ([item["params"]["low"] for item in project.config["inputs"]],
              [item["params"]["high"] for item in project.config["inputs"]])
    comparisons = [{"model": "Previous direct Kriging", "training_cases": len(prior["training_data"]["y"]),
                    **metrics(targets, baseline.predict(X_test))}]
    for label, training in (("Component model, existing cases", old_training),
                            ("Component model, extended training", all_training)):
        X, mean, std = components(training)
        if len(np.unique(X, axis=0)) != len(X) or holdout & set(map(tuple, X)):
            raise ValueError("Duplicate training inputs or overlap with the fresh holdout")
        model = BendingComponents(*bounds).fit(X, mean, std)
        comparisons.append({"model": label, "training_cases": len(X),
                            **metrics(targets, model.predict(X_test))})

    model_file = output / "bending_components.joblib"
    joblib.dump(model, model_file)
    prediction = model.predict(X_test)
    np.testing.assert_allclose(joblib.load(model_file).predict(X_test), prediction)
    mean_pred, std_pred = model.predict_components(X_test)
    cfg = project.config["sobol"]
    indices = sobol.run(model.predict, project.inputs, cfg["base_samples"], project.seed + 1,
                        bootstrap=cfg["bootstrap_resamples"], confidence=cfg["confidence_level"],
                        estimator=cfg["estimator"])
    result = {
        "comparison": comparisons,
        "holdout_cases": len(targets),
        "development_holdout_r2_for_prior_direct_model": prior["checkpoints"][-1]["r2"],
        "added_training_cases": len(data["short_wave_training"]),
        "component_metrics": {"mean": metrics(mean_test, mean_pred),
                              "std": metrics(std_test, std_pred)},
        "accuracy_target_r2": project.config["validation"]["min_test_r2"],
        "sobol": indices["rows"],
        "interaction_share": indices["interaction_share"],
        "fresh_holdout": {"X": X_test.tolist(), "actual_Nm": targets.tolist(),
                          "predicted_Nm": prediction.tolist()},
        "model_file": model_file.name,
    }
    (output / "results.json").write_text(
        json.dumps(finite_json(result), indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )
    render(output, result)


def render(output, result):
    scores = table(
        ("Model", "Training cases", "Holdout R²", "MAE (MN·m)", "RMSE (MN·m)"),
        ((row["model"], str(row["training_cases"]), f"{row['r2']:.3f}",
          f"{row['mae'] / 1e6:.2f}", f"{row['rmse'] / 1e6:.2f}")
         for row in result["comparison"]),
    )
    names = {"U": "Wind speed", "Hs": "Significant wave height", "Tp": "Peak wave period"}
    effects = table(
        ("Input", "First order (S1)", "Total (ST)", "ST bootstrap interval"),
        ((names[row["sym"]], f"{row['s1']:.3f}", f"{row['st']:.3f}",
          f"{row['stlo']:.3f} to {row['sthi']:.3f}")
         for row in sorted(result["sobol"], key=lambda row: -row["st"])),
    )
    target = result["accuracy_target_r2"]
    passed = result["comparison"][-1]["r2"] >= target
    status = "met" if passed else "fell short of"
    content = f"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>VolturnUS-S bending surrogate validation</title>
<style>
body {{max-width: 52rem; margin: 2rem auto; padding: 0 1rem; font: 1rem/1.6 system-ui; color: #172736;}}
table {{border-collapse: collapse; width: 100%;}} th, td {{padding: .5rem; text-align: left; border-bottom: 1px solid #ccd8df;}}
th {{background: #eef4f6;}}
</style>
<main>
<h1>VolturnUS-S bending surrogate validation</h1>
<p>The extended component model {status} the R² target of {target:.2f} on
{result["holdout_cases"]} fresh RAFT cases. Every model in the table was evaluated on those same cases.</p>
{scores}
<p>The component model interpolates the signed mean moment as a function of wind speed and fits a radial basis
surrogate to the log standard deviation across wind speed, wave height and peak period.
It reconstructs the absolute envelope as |mean| + 3σ. The extended fit adds
{result["added_training_cases"]} short-period sea states, including cases near the rated transition.</p>
<h2>Sobol estimates for the extended model</h2>
{effects}
<p>Inputs are independent uniform over 4–25 m/s, 4–10 m and 7–16 s. Intervals cover Sobol sampling error
on the fitted surrogate and exclude surrogate prediction error. No direct RAFT Sobol reference was run.
Frequency-grid convergence and OpenFAST comparison remain unverified.</p>
<p><a href="results.json">Validation results</a> · <a href="samples.json">New simulator evaluations</a> ·
<a href="bending_components.joblib">Fitted bending model</a> ·
<a href="../20261203-add-samples/report.html">Previous refinement report</a></p>
</main>
</html>
"""
    (output / "report.html").write_text(content, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--fit-only", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if not args.fit_only:
        collect(args.output / "samples.json", args.workers, design())
    benchmark(args.output)
